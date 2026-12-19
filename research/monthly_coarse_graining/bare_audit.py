"""Audit label-only bare target recovery against the original warm compact column."""

import argparse
import gc
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .compact_sites import free_virtual_kib
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITE_CODES = ("021.0-111.0", "313.0-079.0")
MAX_MIB = 1.4 * 1024
MAX_CPU_S = 300.0


def source_day(site, initial, params, day):
    """Read only the narrow source inlet and flux fields on one checked day."""

    from .canopy_bridge import entering
    from .compact_model import advance

    end, (daily, detail) = advance(site, initial, params, day, trace=True)
    aero, x, e, _, _, _, water, _ = detail
    energy = site.exchange.dt * (e.qsol_sat_new - e.qair) * aero.rau * (aero.speed * aero.q_cdrag)
    return end, dict(
        clock=daily.clock,
        limit=entering(initial.fast.soil.limit, water.limit),
        vbeta1=x.vbeta1,
        vbeta2=x.vbeta2,
        vbeta3=x.vbeta3,
        vbeta4=x.vbeta4,
        energy_exchange=energy,
        qsatt=x.qsatt_surface,
        qair=day.air.qair,
        wet=e.wet,
        bare=e.bare,
        transpir=e.transpir,
        temperature=e.temp_sol,
        gpp=daily.obs[0],
        humidity=entering(initial.fast.humrel, detail[3].humrel),
    )


def report(recovered, source):
    from . import bare_target as target

    y = recovered.target
    n = y.valid.size
    mask, censored = np.asarray(y.valid), np.asarray(y.censored)
    limit = np.asarray(source["limit"])
    b4 = np.asarray(source["vbeta4"])
    bmargin = 1.0 - (source["vbeta2"] + source["vbeta3"]) - b4
    source_valid = (
        (source["vbeta1"] == 0.0)
        & (source["energy_exchange"] > 0.0)
        & (source["qsatt"] >= source["qair"])
        & (bmargin > 0.0)
        & (np.abs(b4 - limit) <= 1e-12)
    )
    err = np.abs(y.limit[mask] - limit[mask])
    positive = mask & (limit > 0.0)
    zero = mask & (limit == 0.0)
    energy_error = np.abs(recovered.energy_exchange - source["energy_exchange"])
    counts = dict(
        total=int(n),
        identified=int(mask.sum()),
        identified_fraction=float(mask.mean()),
        positive_identified=int(positive.sum()),
        zero_identified=int(zero.sum()),
        actual_positive=int((limit > 0.0).sum()),
        actual_zero=int((limit == 0.0).sum()),
        identifiable_source=int(source_valid.sum()),
        eligible=int(y.eligible.sum()),
        censored=int(censored.sum()),
        masked_nonpositive_energy=int((recovered.energy_exchange <= target.MIN_ENERGY).sum()),
        masked_saturation_or_margin=int((recovered.qsatt - source["qair"] <= target.HUMIDITY_MARGIN).sum()),
        masked_other=int((~mask & ~censored & y.eligible).sum()),
        inferred_wrong_source_branch=int((mask & ~source_valid).sum()),
        identified_wrong_zero=int(((y.limit == 0.0) != (limit == 0.0))[mask].sum()),
        censored_actual_below_bound=int((censored & (limit < y.effective_bare - target.BETA_MARGIN)).sum()),
        source_positive_below_grid=int(((limit > 0.0) & (limit < target.GRID_FLOOR)).sum()),
        limit_over_one=int((limit > 1.0).sum()),
    )
    verify(counts["identified"] > 0, "no identified bare target")
    stats = dict(
        error_max=float(err.max(initial=0)),
        error_mean=float(err.mean()),
        error_q95=float(np.quantile(err, 0.95)),
        error_q99=float(np.quantile(err, 0.99)),
        positive_error_max=float(np.abs(y.limit[positive] - limit[positive]).max(initial=0)),
        zero_error_max=float(np.abs(y.limit[zero]).max(initial=0)),
        gap_source_b4=float(np.abs(y.effective_bare[mask] - b4[mask]).max(initial=0)),
        gap_energy_max=float(energy_error.max(initial=0)),
        gap_energy_identified_max=float(energy_error[mask].max(initial=0)),
        gap_qsatt_max=float(np.abs(recovered.qsatt - source["qsatt"]).max(initial=0)),
        identified_min_energy=float(recovered.energy_exchange[mask].min()),
        identified_min_slack=float((y.available_beta - y.effective_bare)[mask].min()),
        count_error_1e_8=int((err > 1e-8).sum()),
    )
    # Report mask quality before asserting the source comparison. A failure
    # becomes evidence rather than a silently broadened target tolerance.
    passed = (
        counts["inferred_wrong_source_branch"]
        == counts["identified_wrong_zero"]
        == counts["censored_actual_below_bound"]
        == 0
        and stats["count_error_1e_8"] == 0
    )
    return dict(counts=counts, stats=stats, passed=bool(passed))


def run(args):
    verify(free_virtual_kib() > 8 * 1024**2, "free virtual memory >8 GiB")
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import bare_target, shared_data
    from . import compact_package as package
    from .compact_run import compile_checked, execute

    meta = identity(args)
    roster = shared_data.roster(args.panel, "train")
    result = dict(
        **meta,
        runtime=ident,
        selection=roster["selection"],
        diagnostic_only=True,
        source=scripts(("bare_target", "bare_audit", "canopy_bridge", "compact_model", "compact_water")),
        sites={},
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        result.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        write(args.output / "run.json", result)
        verify(result["peak_mib"] < MAX_MIB and result["cpu_s"] < MAX_CPU_S, "resource gate")

    source_exe, recover_exe = None, None
    for code in args.sites:
        verify(free_virtual_kib() > 8 * 1024**2, "free virtual memory >8 GiB at site start")
        row = next(r for r in roster["rows"] if r["site"] == code)
        verify(row["status"] == "admitted", "training site")
        case = shared_data.load_case(args.panel, ident, meta["physics"], row, count=args.days)
        params, z = shared_data.reference(args.panel, row, case, "base")
        labels = bare_target.from_labels(z)
        site, initial, params, days, labels = jax.device_put((case.site, case.state, params, case.days, labels))
        first = jax.tree.map(lambda x: x[0], days)
        summary = dict(receipt=row, case=case.origin, days=args.days, arm="base")
        result["sites"][code] = summary
        if recover_exe is None:
            recover_exe, result["recover_build"] = compile_checked(bare_target.recover, site, initial, days, labels)
        if source_exe is None:
            source_exe, result["source_build"] = compile_checked(source_day, site, initial, params, first)
        recovered, timing = execute(recover_exe, site, initial, days, labels)
        recovered = jax.device_get(recovered)
        summary["recover_timing"] = timing
        print(code, "label recovery", timing, "identified", int(recovered.target.valid.sum()), flush=True)
        state = initial
        fields, times = [], []
        for i in range(args.days):
            day = jax.tree.map(lambda x: x[i], days)
            (state, physical), timing = execute(source_exe, site, state, params, day)
            fields.append(jax.device_get(physical))
            times.append(timing)
            if i % 30 == 0:
                verify(
                    proc.memory_info().peak_wset / 2**20 < MAX_MIB and process_time() - c < MAX_CPU_S, "resource gate"
                )
        source = jax.tree.map(lambda *x: np.stack(x), *fields)
        np.testing.assert_array_equal(source["clock"], z["clock"])
        label_gaps = {}
        for name, label in (
            ("wet", "wet"),
            ("bare", "bare"),
            ("transpir", "transpir"),
            ("temperature", "temp_sol"),
            ("humidity", "humrel"),
            ("gpp", "obs"),
        ):
            truth = z[label] if name != "gpp" else z[label][:, 0]
            delta = np.abs(source[name] - truth)
            label_gaps[name] = float(delta.max(initial=0))
            np.testing.assert_allclose(source[name], truth, atol=1e-8, rtol=0.0, err_msg=name)
        summary.update(
            source_calls=dict(cpu_s=sum(x["cpu_s"] for x in times), wall_s=sum(x["wall_s"] for x in times)),
            label_control=label_gaps,
            **report(recovered, source),
        )
        summary["artifact"] = package.save_npz(
            args.output / (code + ".npz"),
            dict(
                clock=source["clock"],
                source_limit=source["limit"],
                source_beta4=source["vbeta4"],
                source_energy=source["energy_exchange"],
                recovered_energy=recovered.energy_exchange,
                qsatt=recovered.qsatt,
                **recovered.target._asdict(),
            ),
        )
        persist()
        print(code, summary["counts"], summary["stats"], "passed", summary["passed"], flush=True)
        del z, labels, fields, source, recovered, state, case, site, initial, days, params
        gc.collect()
    result["complete"] = True
    persist()
    verify(all(x["passed"] for x in result["sites"].values()), "bare identification comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=SITE_CODES, default=SITE_CODES)
    parser.add_argument("--days", type=int, choices=range(1, 366), default=365)
    parser.add_argument("--cpu", type=int, default=22)
    run(parser.parse_args())
