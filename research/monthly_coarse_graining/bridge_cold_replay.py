"""Numerical controls for the archived comparison, separate from both forecasts.

(1) With the old 1962 state, does changing the hybrid's scan segmentation and
site packaging reproduce the old strict result?
(2) Does the compact soil flux at the last step of 1961 and 1962 compare to
the native grid diagnostic once expressed on the correct area basis?
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_audit as audit
from . import bridge_cold_native as native
from . import compact_package as pkg
from . import compact_run
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def strict_control(start, old, expected, days, weights):
    """Only this control initializes the network from C108. No mixing of trajectories."""
    import jax

    from . import rooted_model
    from .bridge_cold_model import hybrid_continue
    from .daily_run import audit as validate

    initial = pkg.rebuild(old)["column"]
    site, params = start["site"], start["params"]
    state = rooted_model.begin(weights[0], initial)
    first = state
    series = []
    for i in range(48):
        offset = 730 + 365 * i
        block = jax.tree.map(lambda x: x[offset : offset + 365], days)
        args = jax.device_put((site, state, params, block, *weights))
        if not i:
            exe, _ = compact_run.compile_checked(hybrid_continue, *args)
        (state, data), _ = compact_run.execute(exe, *args)
        verify(int(state.clock) == (i + 3) * 17520, "historical clock")
        series.append(data)
    actual = pkg.flatten(jax.tree.map(lambda *xs: np.concatenate(xs), *series))
    summary = validate(actual, first, state)
    diff = audit.fields_match(expected, actual)
    both = audit.ten(audit.suffix_ledger(expected), audit.suffix_ledger(actual))
    return dict(daily=both, fields=diff, closure=summary["closure"])


def daily_area(site, initial, params, days):
    """Expose the bare fraction *before* the daily LAI update. Dynamics are unchanged."""
    import jax

    from . import compact_model

    def day(state, weather):
        new, row = compact_model.advance(site, state, params, weather)
        return new, (row, 1.0 - state.plant.veget)

    return jax.lax.scan(day, initial, days)


def area_control(start, early, files, days, packets):
    """Match the actual flux and its projection before comparing state representations."""
    import jax

    state = pkg.rebuild(files["day1"])["column"]
    block = jax.tree.map(lambda x: x[1:730], days)
    args = jax.device_put((start["site"], state, start["params"], block))
    exe, _ = compact_run.compile_checked(daily_area, *args)
    (end, (out, bare)), _ = compact_run.execute(exe, *args)
    diff = audit.fields_match({k: v[1:730] for k, v in early.items()}, pkg.flatten(out))
    check = audit.fields_match(files["1962"], pkg.flatten(dict(column=end)))
    verify(not diff["beyond"] and not check["beyond"] and np.min(bare) > 1e-8, "zero-change area trace")
    rows = {}
    for k, j in (("1961", 363), ("1962", 728)):
        ae = float(files[k]["column.fast.soil.ae"])
        frac = float(bare[j])
        grid = float(packets[k]["column.fast.soil.ae"])
        rows[k] = dict(
            tile=ae,
            bare_fraction=frac,
            native_grid=grid,
            projected=ae * frac,
            raw_delta=ae - grid,
            projected_delta=ae * frac - grid,
        )
    return dict(years=rows, daily=diff, end=check, min_bare=float(np.min(bare)))


def run(args):
    t, c = perf_counter(), process_time()
    args.output.mkdir(exist_ok=False, parents=True)
    proc, env = runtime(args)
    weights = audit.run.frozen(args.root)
    result = identity(args)
    result.update(
        runtime=env,
        source=scripts(("bridge_cold_audit", "bridge_cold_replay", *audit.run.sources())),
        sites={},
        model=audit.run.MODEL,
    )
    for site in native.SITES:
        path, weather, start, days, proof = audit.entry(args.root, site)
        verify(weather["runtime"] == env, "control environment")
        _, old, _, learned, prior = audit.previous(args.root, site, start, weather)
        _, packets, rec = audit.control(path / "native01", weather)
        compact, files, report = audit.paired(path, site, "physical", proof, start)
        a = strict_control(start, old, learned, days, weights)
        b = area_control(start, compact, files, days, packets)
        result["sites"][site] = dict(
            inputs=proof[50],
            origin=rec["report"],
            historical=prior["report"],
            compact=report["full"]["report"],
            strict=a,
            area=b,
        )
        print(site, a["daily"], a["fields"]["different"], b["years"], flush=True)
    result.update(wall_s=perf_counter() - t, cpu_s=process_time() - c, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    run(p.parse_args())
