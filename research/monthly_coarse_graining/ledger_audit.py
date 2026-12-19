"""Read-only water and carbon audit of the frozen admitted training partition."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from . import compact_score, shared_data
from .daily_fit import FIT_ARMS
from .delivery_capture import verify
from .fit_water import identity, scripts
from .memory_inputs import runtime


def stats(a):
    a = np.asarray(a)
    return dict(min=float(a.min()), max=float(a.max()), max_abs=float(np.abs(a).max()), mean=float(a.mean()))


def calc(case, z, mcr, mcs):
    """Reconstruct storage and two candidate balances using only saved values."""
    dz = np.asarray(case.site.water.dz)
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    verify(
        dz.shape == (11,) and abs(dz.sum() - 2000) < 1e-5 and abs(w.sum() - (dz.sum() - dz[0] / 2)) < 1e-8,
        ("grid", dz.shape, dz.sum(), w.sum(), dz[0]),
    )
    mc = np.asarray(z["moisture"])
    store = np.asarray(z["store"])
    initial_mc = np.asarray(case.state.fast.soil.soil.mc)
    initial_store = float(case.state.fast.soil.store)
    storage = mc @ w + store
    initial = float(initial_mc @ w + initial_store)
    delta = np.diff(np.r_[initial, storage])
    rain = np.asarray(case.days.air.precip_rain)
    wet, bare, transp = (np.asarray(z[k]) for k in ("wet", "bare", "transpir"))
    supply = np.asarray(z["humrel"])
    np.testing.assert_allclose(
        float(case.state.fast.humrel), np.asarray(case.state.fast.soil.soil.us).sum(), atol=1e-12, rtol=1e-12
    )
    runoff, drain = (np.asarray(z[k]) for k in ("ledger.runoff", "ledger.drainage"))
    gated = np.where(supply > 1e-8, transp, 0.0)
    naive = delta - (rain - wet - bare - transp).sum(axis=1) + runoff + drain
    gated_balance = delta - (rain - wet - bare - gated).sum(axis=1) + runoff + drain
    residual_bound = 48 * (np.abs(z["ledger.soil"]) + np.abs(z["ledger.canopy"]))
    end_supply = np.asarray(z["us"]).sum(axis=-1)
    end_humrel = np.asarray(z["next_humrel"])
    np.testing.assert_allclose(end_supply, end_humrel, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(supply[1:, 0], end_humrel[:-1])
    no_supply = end_supply <= 1e-8
    soil = mc @ w
    residual = float(mcr * w.sum())
    zero_gpp = np.asarray(z["obs"])[:, 0] == 0
    day_gate = (supply > 1e-8) & (np.asarray(case.days.air.swdown) > 1e-8)
    active = np.asarray(z["active"], dtype=bool)
    year_first = np.arange(len(delta)) % 365 == 0
    verify(np.isfinite(naive).all() and len(delta) == 2190, "trajectory")
    return dict(
        weights_mm=w.tolist(),
        weight_total_mm=float(w.sum()),
        initial_storage_mm=initial,
        storage=stats(storage),
        soil=stats(soil),
        canopy=stats(store),
        moisture=stats(mc),
        mcr=float(mcr),
        mcs=float(mcs),
        residual_soil_mm=residual,
        saturation_soil_mm=float(mcs * w.sum()),
        nodes_below_mcr=int((mc < mcr - 1e-12).sum()),
        nodes_above_mcs=int((mc > mcs + 1e-12).sum()),
        max_mcr_undershoot=float(max(0, mcr - mc.min())),
        max_mcs_excess=float(max(0, mc.max() - mcs)),
        zero_supply_end_days=int(no_supply.sum()),
        zero_supply_end_soil_mm=stats(soil[no_supply]) if no_supply.any() else None,
        zero_supply_above_residual_days=int((no_supply & (soil > residual + 1e-8)).sum()),
        zero_gpp_days=int(zero_gpp.sum()),
        zero_gpp_with_daylight_supply=int((zero_gpp & day_gate.any(axis=1)).sum()),
        zero_gpp_with_active_steps=int((zero_gpp & active.any(axis=1)).sum()),
        zero_gpp_all_supply_off=int((zero_gpp & ~(supply > 1e-8).any(axis=1)).sum()),
        negative_steps={
            k: int((a < 0).sum()) for k, a in (("rain", rain), ("wet", wet), ("bare", bare), ("transpir", transp))
        },
        zero_supply_demand_steps=int(((supply <= 1e-8) & (transp != 0)).sum()),
        naive=stats(naive),
        gated=stats(gated_balance),
        residual_excess_over_halfhour_bound_mm=float(np.maximum(np.abs(gated_balance) - residual_bound, 0).max()),
        naive_year_first=stats(naive[year_first]),
        gated_year_first=stats(gated_balance[year_first]),
        naive_other=stats(naive[~year_first]),
        gated_other=stats(gated_balance[~year_first]),
        active_with_zero_supply_steps=int((active & (supply <= 1e-8)).sum()),
        teacher_soil_ledger_max=float(np.max(np.abs(z["ledger.soil"]))),
        teacher_canopy_ledger_max=float(np.max(np.abs(z["ledger.canopy"]))),
        transp_total_mm=float(transp.sum()),
        gated_transp_total_mm=float(gated.sum()),
    ), dict(
        obs=np.asarray(z["obs"]),
        transp=transp.sum(axis=1),
        gated=gated.sum(axis=1),
        storage=storage,
        moisture=mc,
        supply=end_supply,
    )


def differences(base, other):
    result = {k: stats(other[k] - base[k]) for k in base}
    for i, name in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        delta = other["obs"][:, i] - base["obs"][:, i]
        result[name] = dict(**stats(delta), total_delta=float(delta.sum()), end_delta=float(delta[-1]))
    result["transp"]["total_delta"] = float((other["transp"] - base["transp"]).sum())
    return result


def run(args):
    t, c = time.perf_counter(), time.process_time()
    proc, ident = runtime(args)
    from jax_orchidee.sechiba.hydrol import USDA_MCR, USDA_MCS

    record = identity(args)
    roster = shared_data.roster(args.panel, "train")
    rows = [r for r in roster["rows"] if r["status"] == "admitted"]
    verify(len(rows) == 29, "expected frozen 29 admitted training sites")
    sources = scripts(
        (
            "shared_data",
            "daily_fit",
            "daily_labels",
            "compact_model",
            "compact_prepare",
            "compact_water",
            "water_ledger",
            "flux_replay",
            "ledger_audit",
        )
    )
    physical_sources = {}
    for path in (
        args.root / "fortran_source/ORCHIDEE/src_sechiba/hydrol.f90",
        args.root / "fortran_source/ORCHIDEE/src_sechiba/enerbil.f90",
        Path(__file__).resolve().parents[2] / "jax_orchidee/sechiba/hydrol.py",
    ):
        with path.open("rb") as stream:
            physical_sources[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        **record,
        runtime=ident,
        selection=roster["selection"],
        roster=roster["rows"],
        source=sources,
        physical_sources=physical_sources,
        sites={},
    )
    for row in rows[: args.limit] if args.limit else rows:
        case = shared_data.load_case(args.panel, ident, record["physics"], row)
        items = {}
        base = None
        for name in FIT_ARMS:
            _, labels = shared_data.reference(args.panel, row, case, name)
            summary, arrays = calc(case, labels, USDA_MCR[1], USDA_MCS[1])
            if base is None:
                base = arrays
                control = args.panel / "labels" / row["site"] / "control"
                if control.is_dir():
                    control_meta, digest, ctrl, _ = compact_score.read(control)
                    verify(
                        control_meta["contract"]["case"] == row["case"]
                        and control_meta["contract"]["mode"] == "control",
                        "independent control",
                    )
                    gaps = {k: float(np.max(np.abs(ctrl[k].astype(float) - labels[k].astype(float)))) for k in ctrl}
                    verify(max(gaps.values()) < 1e-8, "independent control mismatch")
                    summary["independent_control"] = dict(report=digest, max_abs=gaps)
            else:
                summary["difference_from_base"] = differences(base, arrays)
            items[name] = summary
        report["sites"][row["site"]] = items
        print(
            row["site"],
            json.dumps(
                {
                    k: {
                        "naive": v["naive"]["max_abs"],
                        "gated": v["gated"]["max_abs"],
                        "zero_supply_above_residual": v["zero_supply_above_residual_days"],
                    }
                    for k, v in items.items()
                }
            ),
            flush=True,
        )
    verify(sources == scripts(tuple(sources)), "source changed during audit")
    report.update(
        wall_s=time.perf_counter() - t,
        cpu_s=time.process_time() - c,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=18)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
