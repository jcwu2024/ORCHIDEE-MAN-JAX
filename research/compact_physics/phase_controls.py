"""Two bounded controls. Frozen midnight restart and matched warm CPU timings."""

import jax
import numpy as np
from jax.experimental import checkify

from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, phase_long, phase_scan, phase_window, transition


def cold(args, record):
    """Cut at a genuine icy midnight. No date shift or change of source."""
    case, start, state, days = phase_window.january(args.root, phase_window.COLD, record)
    verify(case.site == phase_window.COLD, "event")
    site, params = jax.device_put((start["site"], start["params"]))

    def integrate(col, lo, n):
        block = jax.tree.map(lambda x: x[lo : lo + n], days)
        values = (site, jax.device_put(col), params, jax.device_put(block))
        fn, build = compact_run.compile_checked(phase_scan.integrate, *values)
        result, call = compact_run.execute(fn, *values)
        record.setdefault("builds", {})[str(n)] = build
        record.setdefault("calls", {})[str(n)] = call
        end, (daily, stats, edges, _, _) = jax.device_get(result)
        return end, (pkg.flatten(daily), stats, edges)

    end, ref = integrate(state, 0, 29)
    mid, left = integrate(state, 0, 21)
    verify(
        mid.clock == 18528 and mid.frozen.max() > 0 and np.any(mid.column.fast.soil.soil.mc > mid.liquid), "thawed cut"
    )
    files = record["files"] = {}
    saved = phase_long.write_read(args.output, "midnight", pkg.flatten(mid), files)
    restored = phase_long.restore(saved, 18528)
    last, right = integrate(restored, 21, 8)
    actual = phase_long.combine([left, right])
    record["split"] = {
        k: control.delta(a, b) for k, a, b in zip(("daily", "stats", "boundaries"), ref, actual, strict=True)
    }
    record["split"]["end"] = control.delta(pkg.flatten(end), pkg.flatten(last))
    record["delta"] = control.summary(record["split"])
    record.update(
        ice=float(mid.frozen.max()),
        liquid_gap=float((mid.column.fast.soil.soil.mc - mid.liquid).max()),
        clock=int(mid.clock),
        end_ice=float(last.frozen.max()),
        audit=compact_run.audit(actual[0], state.column, last.column, 0, 1962),
    )
    # A counterfactual unit probe only: no natural icy December was available.
    # Do not change a clock, feed this into a trajectory or count it as a pair.
    fn = jax.jit(checkify.checkify(transition.annual))
    err, rebuilt = fn(site, jax.device_put(restored), days.air.pb[21, 0])
    err.throw()
    before, after = pkg.flatten(restored), pkg.flatten(jax.device_get(rebuilt))
    changed = {k for k in before if not np.array_equal(before[k], after[k])}
    verify(
        changed
        <= {
            "column.plant.firstcall_season",
            "column.fast.soil.soil.roots",
            "column.inundation",
            "column.fast.thermal.pcapa_en",
            "column.fast.thermal.stempdiag",
            "column.fast.thermal.temp_sol_beg",
        },
        "lost phase state",
    )
    np.testing.assert_array_equal(rebuilt.column.fast.soil.soil.roots, site.initial_roots)
    verify(bool(rebuilt.column.plant.firstcall_season), "season")
    record["isolated_annual_call"] = dict(natural_year_boundary=False, changed=sorted(changed))
    record["passed"] = record["delta"]["bits_different"] == 0
    print("midnight", record["ice"], record["liquid_gap"], record["delta"], flush=True)


def timed(site, state, params, days):
    col, (daily, _, _, _, _) = phase_scan.integrate(site, state, params, days)
    # The ordinary 33 daily fields and final Column. Exclude all extra diagnostics from both timings.
    return col.column, daily


def warm(args, record):
    case, start, state, _ = phase_window.january(args.root, phase_window.WARM, record)
    _, met, _, _ = inputs.load(case.paths["input"], case.site, last=1965, digest=case.pins["input"])
    block = compact_run.interval(met, 17520, 365, 365)
    record.update(last_clock=35040, days=365, through=1962)
    ref = case.records["physical"]
    old = pkg.read_npz(case.paths["physical"] / "daily.npz", ref["files"]["daily"])
    year = pkg.read_npz(case.paths["physical"] / "1962.npz", ref["files"]["1962"])
    reference = {**{k: v[365:730] for k, v in old.items()}, **year}
    samples = record["samples"] = {}
    execute, values, results = {}, {}, {}
    for name, model, init in (("legacy", compact_model.integrate, state.column), ("phase", timed, state)):
        values[name] = jax.block_until_ready(jax.device_put((start["site"], init, start["params"], block)))
        exe, build = compact_run.compile_checked(model, *values[name])
        execute[name] = exe
        (col, daily), first = compact_run.execute(exe, *values[name])
        check = compact_run.audit(pkg.flatten(daily), state.column, jax.device_get(col), 0, 1962)
        results[name] = {**pkg.flatten(daily), **pkg.flatten(dict(column=col))}
        samples[name] = dict(
            build=build, warmup=first, audit=check, vs_original=control.delta(reference, results[name]), repeats=[]
        )
    record["sequence"] = ["legacy", "phase", "phase", "legacy"] * 2
    for name in record["sequence"]:
        (col, daily), call = compact_run.execute(execute[name], *values[name])
        verify(
            control.delta(results[name], {**pkg.flatten(daily), **pkg.flatten(dict(column=col))})["bits_different"]
            == 0,
            "repeat",
        )
        samples[name]["repeats"].append(call)
    for group in samples.values():
        for name in ("wall_s", "cpu_s"):
            group["median_" + name] = float(np.median([c[name] for c in group["repeats"]]))
    record["ratio"] = samples["phase"]["median_wall_s"] / samples["legacy"]["median_wall_s"]
    record["difference"] = control.delta(results["legacy"], results["phase"])
    for group in ("daily", "state"):
        parts = [
            {k: v for k, v in results[mode].items() if k.startswith("column.") == (group == "state")}
            for mode in ("legacy", "phase")
        ]
        record[group + "_difference"] = pairs.state_score(*parts) if group == "state" else control.delta(*parts)
    record["legacy_unchanged"] = samples["legacy"]["vs_original"]["bits_different"] == 0
    print("warm", record["ratio"], record["legacy_unchanged"], record["difference"]["max_abs"], flush=True)


def run(args, record):
    (cold if args.case == "midnight" else warm)(args, record)


if __name__ == "__main__":
    experiment.execute(run, cases=("midnight", "timing"))
