"""Compare scalar under-residual inference with the source on fixed train cases."""

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol as hy

from . import compact_water, scalar_under, shared_data
from .compact_model import advance
from .compact_package import save_npz
from .compact_run import compile_checked, execute
from .delivery_capture import verify
from .fit_water import identity, scripts
from .memory_inputs import runtime


def random_profiles(dz):
    """Source correction against varied profiles and near-threshold profiles."""
    rng = np.random.default_rng(260119)
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    r = hy.USDA_MCR[1]
    profiles = np.concatenate(
        (
            rng.uniform(0.01, 0.055, (4000, 11)),
            rng.uniform(0.059, 0.41, (4000, 11)),
            rng.uniform(0.01, 0.20, (4000, 11)),
        )
    )
    threshold = w[0] * 1e-8
    # Uniform profiles place the known deficit on either side of the gate.
    offsets = np.linspace(-2e-11, 2e-11, 1001)
    near = r - (threshold + offsets) / w.sum()
    mixed = r + rng.normal(0.0, 0.004, (4096, 11))
    target = r * w.sum() - threshold + rng.uniform(-2e-12, 2e-12, len(mixed))
    mixed[:, -1] += (target - mixed @ w) / w[-1]
    verify((mixed > 0).all() and (mixed < hy.USDA_MCS[1]).all(), "mixed threshold profiles")
    profiles = np.concatenate((profiles, np.broadcast_to(near[:, None], (len(near), 11)), mixed))

    def correct(x):
        return hy.hydrol_soil_smooth_under_mcr(
            mc=x,
            mcr=jnp.asarray([r]),
            dz_mm=jnp.asarray(dz),
            zmaxh_m=2.0,
            mask_soiltile=jnp.ones(x.shape[0]),
            soil_tile_index=4,
        )

    source = jax.device_get(jax.jit(correct)(jnp.asarray(profiles)))
    before = profiles @ w
    after = np.asarray(source.mc) @ w
    ref = np.asarray(source.is_under_mcr)
    first = np.asarray(scalar_under.flag(before, dz))
    last = np.asarray(scalar_under.flag(after, dz, after=True))
    before_margin = r * w.sum() - before - threshold
    after_margin = r * w.sum() - after - threshold * w.sum() / 2000.0

    def summary(pred, margin):
        mismatch = pred != ref
        return dict(
            mismatches=int(mismatch.sum()),
            max_margin_mm=float(np.max(abs(margin[mismatch]))) if mismatch.any() else None,
            far_mismatches=int((mismatch & (abs(margin) > 1e-10)).sum()),
            examples=[
                dict(
                    index=int(i),
                    before_mm=float(before[i]),
                    after_mm=float(after[i]),
                    excess_top=float(source.excess_top[i]),
                    source=bool(ref[i]),
                    scalar=bool(pred[i]),
                )
                for i in np.flatnonzero(mismatch)[:8]
            ],
        )

    expected_drift = np.asarray(source.excess_top) * w[0] * (1.0 - w.sum() / 2000.0)
    return dict(
        count=len(profiles),
        near_count=len(near) + len(mixed),
        before=summary(first, before_margin),
        after=summary(last, after_margin),
        max_storage_drift_mm=float(np.max(abs(after - before))),
        storage_drift_formula_max_error_mm=float(np.max(abs((after - before) - expected_drift))),
        excess_relation_max_abs=float(np.max(abs(np.maximum(r * w.sum() - before, 0) - source.excess_top * w[0]))),
        source_true=int(ref.sum()),
        threshold_mm=float(threshold),
    )


def _capture(site, state, params, day, predicted_h_in):
    end, (daily, detail) = advance(site, state, params, day, trace=True)
    _, _, energy, physical, _, _, columns, _ = detail
    mc, roots = columns.soil.mc, columns.soil.roots
    initial_roots = jnp.where(day.new_year, site.initial_roots, state.fast.soil.soil.roots)
    entering_roots = jnp.concatenate((initial_roots[None], roots[:-1]))
    w = (site.water.dz + jnp.concatenate((site.water.dz[1:], jnp.zeros_like(site.water.dz[:1])))) / 2
    total = jnp.sum(mc * w[None, :], axis=1)
    inferred = scalar_under.flag(total, site.water.dz, after=True)

    def diagnostics(profile, root, under, virtual, potential):
        soil, h, growth, _, shum = compact_water.moisture_diagnostics(site.water, profile, root, under)
        litter, wilt, residual, _ = compact_water._litter(site.water, profile)
        limit = compact_water._bare_limit(
            virtual,
            jnp.zeros_like(virtual),
            jnp.zeros_like(virtual),
            potential,
            1.0 - state.plant.veget,
            litter,
            wilt,
            residual,
            under,
        )
        return h, growth, shum.shumdiag[0], limit, jnp.sum(soil.us)

    args = (mc, entering_roots, physical.virtual_budget, energy.evapot)
    h, growth, shum, limit, supply = jax.vmap(diagnostics, in_axes=(0, 0, 0, 0, 0))(
        args[0], args[1], inferred, args[2], args[3]
    )
    rh, rg, rs, rl, ru = jax.vmap(diagnostics, in_axes=(0, 0, 0, 0, 0))(
        args[0], args[1], physical.under, args[2], args[3]
    )
    source_in_h = jnp.concatenate((state.fast.humrel[None], physical.humrel[:-1]))
    candidate_in_h = jnp.concatenate((predicted_h_in[None], h[:-1]))
    uptake = jnp.where(candidate_in_h > 1e-8, energy.transpir, 0.0)
    field = dict(
        total=total,
        under=physical.under,
        inferred=inferred,
        mc_min=jnp.min(mc, axis=1),
        h=physical.humrel,
        growth=physical.growth,
        shum=physical.shumdiag,
        limit=columns.limit,
        h_candidate=h,
        growth_candidate=growth,
        shum_candidate=shum,
        limit_candidate=limit,
        supply_candidate=supply,
        h_recomputed=rh,
        growth_recomputed=rg,
        shum_recomputed=rs,
        limit_recomputed=rl,
        supply_recomputed=ru,
        h_in=source_in_h,
        h_in_candidate=candidate_in_h,
        transpir=energy.transpir,
        uptake=physical.transpiration,
        uptake_candidate=uptake,
        wet=energy.wet,
        bare=energy.bare,
        rain=day.air.precip_rain,
        gpp=daily.obs[0],
        clock=day.end_clock - 47 + jnp.arange(48),
    )
    return end, h[-1], field


def maximum(x):
    return float(np.max(np.abs(x)))


def summarize(fields, dz):
    w = (dz + np.r_[dz[1:], 0.0]) / 2
    residual, threshold = hy.USDA_MCR[1] * w.sum(), dz[1] / 2 * 1e-8 * w.sum() / 2000
    under, inferred = fields["under"], fields["inferred"]
    margin = residual - fields["total"] - threshold
    result = dict(
        steps=int(len(margin)),
        true_under=int(under.sum()),
        inferred_under=int(inferred.sum()),
        mismatches=int(np.count_nonzero(under != inferred)),
        close_1e_10=int(np.count_nonzero(abs(margin) <= 1e-10)),
        closest_margin_mm=float(np.min(abs(margin))),
        max_under_deficit_mm=float(np.max(np.maximum(residual - fields["total"], 0))),
        min_mc=float(np.min(fields["mc_min"])),
        negative_wet=int(np.count_nonzero(fields["wet"] < 0)),
        under_false_zero_supply=int(np.count_nonzero((~under) & (fields["h"] <= 1e-8))),
        supply_gate_mismatches=int(np.count_nonzero((fields["h_in"] > 1e-8) != (fields["h_in_candidate"] > 1e-8))),
    )
    for key in ("h", "growth", "shum", "limit"):
        result[key + "_candidate_max_abs"] = maximum(fields[key + "_candidate"] - fields[key])
        result[key + "_recomputed_max_abs"] = maximum(fields[key + "_recomputed"] - fields[key])
    result["uptake_candidate_max_abs"] = maximum(fields["uptake_candidate"] - fields["uptake"])
    mismatch = under != inferred
    result["mismatch_clocks"] = fields["clock"][mismatch].astype(int).tolist()
    return result


def run(args):
    started = time.perf_counter()
    proc, ident = runtime(args)
    meta = identity(args)
    roster = shared_data.roster(args.panel, "train")
    rows = {r["site"]: r for r in roster["rows"] if r["status"] == "admitted"}
    verify(
        set(args.sites) <= {"249.0-111.0", "313.0-079.0"}
        and len(set(args.sites)) == len(args.sites)
        and args.sites
        and 1 <= args.days <= 365,
        "training scope",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    names = (
        "scalar_under",
        "scalar_under_check",
        "compact_model",
        "compact_water",
        "compact_prepare",
        "water_ledger",
        "shared_data",
        "daily_labels",
    )
    source_hashes = scripts(names)
    report = dict(**meta, runtime=ident, selection=roster["selection"], source=source_hashes, sites={})
    source = None
    for code in args.sites:
        row = rows[code]
        case = shared_data.load_case(args.panel, ident, meta["physics"], row)
        _, labels = shared_data.reference(args.panel, row, case, "base")
        site, state, params, days = jax.device_put(
            (case.site, case.state, case.params, jax.tree.map(lambda x: x[: args.days], case.days))
        )
        dz = np.asarray(site.water.dz)
        verify(dz[0] == 0 and abs(dz.sum() - 2000) < 1e-5 and int(site.heat.njsc[0]) == 2, "grid or texture")
        if source is None:
            report["random"] = random_profiles(dz)
            (args.output / "random.json").write_text(
                json.dumps(report["random"], indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
            print("random", json.dumps(report["random"]), flush=True)
            source, report["build"] = compile_checked(
                _capture, site, state, params, jax.tree.map(lambda x: x[0], days), state.fast.humrel
            )
        all_fields = []
        h = state.fast.humrel
        max_label_error = 0.0
        calls = []
        for i in range(args.days):
            (state, h, out), timing = execute(source, site, state, params, jax.tree.map(lambda x: x[i], days), h)
            fields = jax.device_get(out)
            max_label_error = max(max_label_error, abs(float(fields["gpp"]) - float(labels["obs"][i, 0])))
            source_h = np.r_[labels["humrel"][i, 1:], labels["next_humrel"][i]]
            max_label_error = max(max_label_error, float(np.max(abs(fields["h"] - source_h))))
            for key, label in (
                ("h_in", "humrel"),
                ("growth", "growth"),
                ("shum", "shumdiag"),
                ("transpir", "transpir"),
                ("wet", "wet"),
                ("bare", "bare"),
            ):
                max_label_error = max(max_label_error, float(np.max(abs(fields[key] - labels[label][i]))))
            verify(int(fields["clock"][-1]) == int(labels["clock"][i]), "source clock")
            all_fields.append(fields)
            calls.append(timing)
            verify(proc.memory_info().peak_wset / 2**20 < 1433.6, "1.4 GiB budget")
        combined = {k: np.concatenate([np.atleast_1d(x[k]) for x in all_fields], axis=0) for k in all_fields[0]}
        w = (dz + np.r_[dz[1:], 0.0]) / 2
        combined["threshold_margin_mm"] = (
            hy.USDA_MCR[1] * w.sum() - combined["total"] - dz[1] / 2 * 1e-8 * w.sum() / 2000
        )
        combined["under_mismatch"] = combined["under"] != combined["inferred"]
        for k in ("h", "growth", "shum", "limit"):
            combined[k + "_error"] = combined[k + "_candidate"] - combined[k]
        combined["uptake_error"] = combined["uptake_candidate"] - combined["uptake"]
        diagnostic = summarize(combined, dz)
        verify(max_label_error < 1e-8, ("physical label mismatch", code, max_label_error))
        digest = save_npz(args.output / (code + ".npz"), combined)
        report["sites"][code] = dict(
            receipt=row,
            diagnostics=diagnostic,
            data=digest,
            max_label_error=max_label_error,
            source_wall_s=sum(t["wall_s"] for t in calls),
            source_cpu_s=sum(t["cpu_s"] for t in calls),
        )
        print(code, json.dumps(diagnostic), flush=True)
    verify(scripts(names) == source_hashes, "sources changed")
    report.update(
        days=args.days,
        wall_s=time.perf_counter() - started,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=18)
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--sites", nargs="+", default=["249.0-111.0", "313.0-079.0"])
    run(p.parse_args())
