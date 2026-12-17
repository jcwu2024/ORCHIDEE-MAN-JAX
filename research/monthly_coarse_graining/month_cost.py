"""A 31-step CPU benchmark or 62-step layer test repeating one captured day.

Not a historical monthly forecast. The environment is a dynamic argument with
one row per day, even though those rows are identical in this stress test.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .canopy_cost import capture, daily, prepare, reuse, second_order, timed
from .paired_cost import paired, pin

OUTPUTS = ("gpp_sum", "npp_sum", "end_agb", "end_bgb")


def month_path(mode):
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    if mode not in ("full", "sun", "read", "rebuild"):
        raise ValueError(mode)

    def path(state, params, weather, anchor, frames, vcmax25):
        def step(s, inputs):
            met, env = inputs
            plant = canopy(s, vcmax25)
            if mode == "rebuild":
                gpp = reuse(plant, second_order(anchor, env))
            elif mode == "read":
                gpp = reuse(plant, env)
            else:
                gpp = daily(plant, env)
            after, b = feedback_day(s, jnp.concatenate((gpp[None], met)), params)
            return after, jnp.array([gpp, b.npp, plant[0], plant[1]])

        last, metrics = jax.lax.scan(step, state, (weather, frames))
        return jnp.concatenate((metrics[:, :2].sum(0), biomass(last))), metrics

    def slope(state, params, weather, anchor, frames, vcmax25):
        return jax.jvp(
            lambda v: path(state, params, weather, anchor, frames, v)[0], (vcmax25,), (jnp.ones_like(vcmax25),)
        )

    return path, slope


def layer_sweep(common, full, tables, vc, starts, first_gpp):
    """Vary VCMAX25 at fixed ARJV. Locate the first inclusion of the next layer."""
    import jax
    import numpy as np

    from .audit_v6 import require

    delta = np.arange(-100, 101) / 1000
    size = len(vc)
    zero = len(delta) // 2
    upper = starts[np.searchsorted(starts, float(common[3][0, 0]), side="right")]
    rows = [dict(vcmax25_change=d) for d in delta]
    for mode, inputs in (("full", full), ("read", tables)):
        path = jax.jit(jax.vmap(month_path(mode)[0]))
        results = []
        for begin in range(0, len(delta), size):
            shifts = delta[begin : begin + size]
            params = vc * (1 + np.pad(shifts, (0, size - len(shifts))))
            values, daily = path(*common, inputs, params)
            results.append((np.asarray(values), np.asarray(daily)))
        totals, days = (np.concatenate(a)[: len(rows)] for a in zip(*results, strict=True))
        require(np.isfinite(totals).all() and np.isfinite(days).all(), "sweep values")
        np.testing.assert_allclose(days[zero, 0, 0], first_gpp, atol=1e-10, rtol=0)
        np.testing.assert_allclose(days[:, :, :2].sum(axis=1), totals[:, :2], atol=1e-10, rtol=0)
        opened = days[:, :, 2] >= upper
        require((days[:, :, 2] > 0.01).all(), "active canopy")
        if mode == "full":
            reference = opened
        for i, row in enumerate(rows):
            events = np.flatnonzero(opened[i])
            row[mode + "_first_day"] = int(events[0] + 1) if events.size else None
            row[mode + "_open_days"] = len(events)
            row.update({mode + "_" + k: value for k, value in zip(OUTPUTS, totals[i], strict=True)})
            if mode == "read":
                row["mismatched_days"] = np.count_nonzero(reference[i] != opened[i])
    return rows, float(upper)


def grid_check(grid, physical, approx, widths=(1, 10, 50)):
    """Positive, strictly increasing responses for this fixed one-parameter experiment.

    For each physical target, select the grid point with the smallest absolute
    mismatch in the approximation. Check the physical response again there.
    Widths specify finite changes in grid steps, not derivatives.
    """
    import numpy as np

    grid, physical, approx = map(np.asarray, (grid, physical, approx))
    if not (grid.ndim == 1 and physical.shape == approx.shape == grid.shape):
        raise ValueError("grid and both responses must be vectors of the same length")
    if not (np.all(physical > 0) and np.all(np.diff(physical) > 0) and np.all(np.diff(grid) > 0)):
        raise ValueError("expected positive increasing reference and ordered parameter grid")
    if not all(np.isfinite(x).all() for x in (grid, physical, approx)):
        raise ValueError("non-finite grid or response")
    chosen = np.abs(physical[:, None] - approx[None, :]).argmin(axis=1)
    intervals = {}
    for n in widths:
        if not 0 < n < len(grid):
            raise ValueError("invalid interval")
        errors = 100 * np.abs((approx[n:] - approx[:-n]) / (physical[n:] - physical[:-n]) - 1)
        intervals[n] = dict(
            median_pct=float(np.median(errors)), max_pct=float(errors.max()), over_50_pct=int((errors > 50).sum())
        )
    return dict(
        max_error_pct=float(100 * np.abs(approx / physical - 1).max()),
        changed=int(np.count_nonzero(chosen != np.arange(len(grid)))),
        max_shift_pct_of_base=float(100 * np.abs(grid[chosen] - grid).max()),
        max_replay_error_pct=float(100 * np.abs(physical[chosen] / physical - 1).max()),
        intervals=intervals,
    )


def run(args):
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np

    from .audit_v6 import require, write_csv
    from .feedback import canopy, load_pair

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "backend")
    frames, sun, pair, _, sha256 = capture(args.root)
    _, w, v = load_pair(args.root, args.archive, "ordinary")
    anchor = jnp.asarray(pair)
    np.testing.assert_allclose(canopy(jnp.asarray(w.states[1]), v), anchor, rtol=0, atol=1e-10)
    full = prepare(frames)
    active = prepare(sun)
    table = jax.jit(second_order)(anchor, active)
    days = 62 if args.sweep else 31

    def replicate(data, day=False):
        def expand(x):
            shape = (args.batch, days) if day else (args.batch,)
            return np.broadcast_to(np.asarray(x), shape + np.shape(x)).copy()

        return jax.block_until_ready(jax.device_put(jax.tree.map(expand, data)))

    common = (replicate(w.states[1]), replicate(w.params), replicate(w.forcing[1, 1:], True), replicate(anchor))
    vc = replicate(v)
    result = dict(
        cpu=args.cpu,
        batch=args.batch,
        days=days,
        source=sha256,
        window=w.sources,
        jax=jax.__version__,
        numpy=np.__version__,
        vcmax25=v,
    )
    if args.sweep:
        t = perf_counter()
        rows, upper = layer_sweep(
            common, replicate(full, True), replicate(table, True), vc, np.asarray(table[0]), w.forcing[1, 0]
        )
        result.update(threshold=upper, elapsed_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
        result["checks"] = {
            key: grid_check(
                [r["vcmax25_change"] for r in rows],
                [r["full_" + key] for r in rows],
                [r["read_" + key] for r in rows],
            )
            for key in OUTPUTS
        }
        args.output.mkdir(parents=True, exist_ok=False)
        write_csv(args.output / "sweep.csv", rows)
        (args.output / "sweep.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print("threshold", upper, "mismatches", sum(row["mismatched_days"] > 0 for row in rows))
        return
    calls, meta, rows = {}, {}, []
    reference = {}
    active_batch = replicate(active, True)
    for mode, environment in (
        ("full", replicate(full, True)),
        ("sun", active_batch),
        ("read", replicate(table, True)),
        ("rebuild", active_batch),
    ):
        funcs = month_path(mode)
        data = (*common, environment, vc)
        calls[mode], meta[mode], (base, metrics) = timed(funcs[0], data)
        calls[mode + "_jvp"], meta[mode + "_jvp"], (zero, tangent) = timed(funcs[1], data)
        np.testing.assert_allclose(zero, base, rtol=0, atol=1e-10)
        require(np.isfinite(tangent).all(), mode)
        np.testing.assert_allclose(metrics[:, 0, 0], w.forcing[1, 0], rtol=0, atol=1e-10)
        # Reuse the same compiled shapes for finite steps. No retuning of the anchor.
        compare = jax.jit(jax.vmap(funcs[0]))
        slope = np.asarray(tangent[0])
        perturbations = {}
        for delta in (0.0, -0.10, -0.01, 0.01, 0.10, -1e-5, 1e-5):
            value, info = compare(*data[:-1], vc * (1 + delta))
            info = np.asarray(info[0])
            arr = np.asarray(value[0])
            perturbations[delta] = arr
            if mode in ("full", "read"):
                reference[delta] = (arr, slope, info)
            else:
                for x, y in zip((arr, slope, info), reference[delta], strict=True):
                    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
            for i, key in enumerate(OUTPUTS):
                rows.append(
                    dict(
                        mode=mode,
                        vcmax25_change=delta,
                        variable=key,
                        value=arr[i],
                        base_derivative=slope[i],
                        min_lai=info[:, 2].min(),
                        max_lai=info[:, 2].max(),
                        min_vc=info[:, 3].min(),
                        max_vc=info[:, 3].max(),
                    )
                )
        central = (perturbations[1e-5] - perturbations[-1e-5]) / (2e-5 * v)
        np.testing.assert_allclose(central, slope, rtol=1e-7, atol=1e-9)
        print(mode, base[0], tangent[0], flush=True)
    stats = paired(calls, args.repeats)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "response.csv", rows)
    result.update(
        repeats=args.repeats,
        meta=meta,
        stats=stats,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "cost.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print({k: round(v["median_ms"], 3) for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--sweep", action="store_true", help="run the 62-step parameter sweep instead of timing")
    run(parser.parse_args())
