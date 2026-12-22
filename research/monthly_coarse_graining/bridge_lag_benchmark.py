"""B17. Matched steady CPU cost and local derivatives of the three 021 forecasts."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_excess_benchmark as bench
from . import bridge_lag as lag
from . import bridge_lag_process as proc
from .compact_audit import read_json, sha
from .compact_run import PARAMS, interval, measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys((*bench.SOURCES, *proc.source_files(), "bridge_lag_benchmark")))
MODES = ("old", *proc.MODES)
SITE, N = bench.SITE, bench.N
SEEDS = proc.SEEDS


class Feedback(NamedTuple):
    head: dict
    use_canopy: object


def advance(logs, site, column, params, days, core, norm, feedback):
    # Keep the core in slot 4 of the benchmark arguments: B7c validates plant,
    # clock and inlet initialization using the shared unmodified M48 initializer.
    p = {"m48": core, "lag": feedback.head}
    final, (daily, pred, x) = lag.integrate(
        site, column, params * jnp.exp(logs), days, p, norm, feedback.use_canopy, trace=True, remat=True, signed=True
    )
    return final, daily, pred.end, pred.roots, x.gpp, x.assimilate


def forward(logs, *args):
    return bench.obs.observe(advance(logs, *args)[1].obs)


def matrix(logs, *args):
    return bench.four_jvps(forward, logs, *args)


def reverse(logs, weights, *args):
    return jax.value_and_grad(lambda x: jnp.vdot(weights, forward(x, *args)))(logs)


KERNELS = {
    "forward": (bench.forward, forward),
    "jvp": (bench.matrix, matrix),
    "vjp": (bench.reverse, reverse),
    "diagnostic": (bench.advance, advance),
}


def kernel(key, fn, feedback):
    mode, kind = key.split(".")
    verify(mode in MODES and kind in KERNELS and KERNELS[kind][0] is fn, "B17 benchmark kernel")
    if mode == "old":
        verify(feedback is None, "unexpected feedback on M48")
        return key, fn
    verify(
        isinstance(feedback, Feedback)
        and np.shape(feedback.use_canopy) == ()
        and np.asarray(feedback.use_canopy).dtype == np.bool_
        and bool(feedback.use_canopy) == (mode == "canopy"),
        "B17 feedback switch",
    )
    # Weights and the boolean mask are dynamic array arguments. Share executables.
    return "lag." + kind, KERNELS[kind][1]


class Cache(bench.grad.Cache):
    def build(self, key, fn, *args):
        tag, func = kernel(key, fn, args[-1])
        return super().build(tag, func, *args)


def process_path(root, mode, seed):
    verify(mode in MODES and seed in SEEDS, "B17 process path")
    base = root / proc.BASE
    if mode == "old":
        return base.parent / "trace/extended" / str(seed)
    return base / "process" / mode / str(seed)


def prepare(args, ident, data, seed):
    root = args.root
    base = process_path(root, "old", seed)
    original, old = proc.read.trace_receipt(base, ident, data, "extended", seed, False)
    case, folder, row, ref = bench.floor.b3_site(data, SITE, base, original)
    p, norm, ck = proc.trace.weights(root, ident, data, "extended", seed)
    verify(ck == original["checkpoint"], "B17 original M48 checkpoint")
    days = interval(case.days, int(case.state.clock), 0, N)
    inputs, checkpoints, archives, parents, values = {}, {}, {}, {}, {}
    for mode in MODES:
        path = process_path(root, mode, seed)
        if mode == "old":
            rec, digest, entry = original, old, ref
            core, scale, extra = p, norm, None
        else:
            rec, digest = proc.sealed(path, mode, seed)
            entry = read_json(path / SITE / "site.json", rec["receipts"][SITE])
            net, scale, binding = proc.weights(arg_for(args, mode, seed), ident, data)
            verify(
                rec["checkpoint"] == binding
                and all(binding["start"][k] == ck[k] for k in ("network", "report", "step", "weights")),
                "B17 weights and common starting forecast",
            )
            jax.tree.map(np.testing.assert_array_equal, norm, scale)
            core, extra = net["m48"], Feedback(net["lag"], np.bool_(mode == "canopy"))
        verify(
            rec["runtime"] == ident
            and rec["selection"] == data.evidence
            and entry["site"] == SITE
            and all(entry[k] == ref[k] for k in ("case", "reference", "report")),
            "B17 forcing, input or physics identity",
        )
        arm = entry["arms"]["base"]
        verify(arm["status"] == "ok" and arm["control"]["pass_all"], "B17 base forecast missing")
        np.testing.assert_array_equal(arm["params"], case.params)
        a = proc.read.load_forecast(path / SITE / "base.npz", arm, case)
        if mode != "old":
            end = proc.validate_terminal(a, arm["last_clock"])
            verify(end["end"] == arm["memory"]["end"] and arm["memory"]["extra_zero"], "B17 memory")
        archives[mode] = a
        parents[mode] = arm["sha"]
        inputs[mode] = digest
        checkpoints[mode] = rec["checkpoint"]
        values[mode] = jax.block_until_ready(
            jax.device_put((case.site, case.state, case.params, days, core, scale, extra))
        )
    actual, physical = proc.trace.shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(actual, case.params)
    verify(actual.shape == (4,) and (actual > 0).all() and physical["carbon.valid"].all(), "B17 physical baseline")
    sigma = bench.obs.normalize(bench.obs.observe(physical["obs"][:N]))
    weights = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    group = dict(
        seed=seed,
        case=row["case"],
        reference=row["arms"]["base"],
        params=actual.tolist(),
        inputs=inputs,
        checkpoints=checkpoints,
        forecasts=parents,
        models={m: dict(builds={}, timings={}) for m in MODES},
    )
    return case, values, archives, physical, sigma, weights, group


def arg_for(args, mode, seed):
    return argparse.Namespace(root=args.root, mode=mode, seed=seed)


def gates(record):
    """Each seed has its own original model, CPU ratios and numerical evidence."""
    rows = []
    for seed in SEEDS:
        group = record["seeds"][str(seed)]["models"]
        verify(set(group) == set(MODES), "B17 missing timed forecast")
        for mode in MODES:
            model = group[mode]
            a = model["agreement"]
            ratios = {}
            for kind in ("forward", "vjp", "jvp"):
                title = kind + "_ratio"
                num, den = (group[m]["timings"][kind]["cpu_s"]["median"] for m in (mode, "old"))
                verify(np.isfinite([num, den]).all() and min(num, den) > 0, "invalid CPU time")
                ratios[title] = num / den
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    **ratios,
                    reverse_abs=a["reverse_max_absolute"],
                    missing=a["fd_missing"],
                    failed_sides=len(model["fd_failures"]),
                    each_entry_any_step=a["each_entry_any_step"],
                    reverse_ok=a["reverse_ok"],
                    derivatives_ok=a["reverse_ok"]
                    and a["each_entry_any_step"]
                    and a["fd_missing"] == 0
                    and not model["fd_failures"],
                    time_ok=max(ratios["forward_ratio"], ratios["vjp_ratio"]) <= 1.25,
                )
            )
    return rows


def tables(folder, record):
    # B7c's unchanged independent disk reader accepts two models at a time.
    # Reuse the original measurement in both pairs. Never time the reference twice.
    combined = {}
    for mode in proc.MODES:
        subset = {
            "seeds": {k: {"models": {m: v["models"][m] for m in ("old", mode)}} for k, v in record["seeds"].items()}
        }
        for name, rows in bench.tables(folder, subset).items():
            if name in combined:
                verify(
                    [r for r in combined[name] if r["mode"] == "old"] == [r for r in rows if r["mode"] == "old"],
                    "changed reference",
                )
                combined[name].extend(r for r in rows if r["mode"] == mode)
            else:
                combined[name] = list(rows)
    verify(len(combined["TIMES"]) == 18 and len(combined["DIFFERENCES"]) == 72, "B17 full timing table")
    return dict(**combined, GATES=gates(record))


def run(args):
    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    proc.trace.batch_parents.check_runtime(args, ids)
    verify(
        sha(proc.PLAN) == proc.PLAN_SHA
        and all(os.getenv(k) == v for k, v in proc.ENV.items())
        and args.output.resolve() == (args.root / proc.BASE / "benchmark").resolve()
        and not args.output.exists(),
        "B17 timing scope",
    )
    for seed in SEEDS:
        for mode in proc.MODES:
            proc.sealed(process_path(args.root, mode, seed), mode, seed)
    data, loading = measured(proc.trace.inputs, args.root, ident)
    store = Cache(process)
    record = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=proc.PLAN_SHA,
        site=SITE,
        days=N,
        axes=PARAMS,
        coordinates="delta_log",
        steps=bench.grad.STEPS,
        repeats=bench.REPEATS,
        loading=loading,
        seeds={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for seed, order in zip(SEEDS, (MODES, MODES[::-1]), strict=True):
            pack, timing = measured(prepare, args, ident, data, seed)
            case, values, archives, physical, sigma, weights, group = pack
            record["seeds"][str(seed)] = group
            group.update(preparation=timing, order=order)
            results = bench.measure(store, group["models"], order, values, weights)
            for mode in order:
                r = group["models"][mode]
                agree, r["verification"] = measured(
                    bench.check,
                    store,
                    mode,
                    values[mode],
                    case,
                    archives[mode],
                    physical,
                    results[mode],
                    r,
                    args.output / str(seed) / mode,
                    sigma,
                    weights,
                )
                print(seed, mode, agree, flush=True)
            write(args.output / "run.json", record)
            del pack, case, values, archives, physical, results
        rows = tables(args.output, record)
        files = {k: bench.audit.save(args.output / f"BRIDGE_LAG_CPU_{k}.tsv", v) for k, v in rows.items()}
        for seed in SEEDS:
            r = record["seeds"][str(seed)]
            for mode in MODES:
                folder = process_path(args.root, mode, seed)
                verify(
                    sha(folder / "run.json") == r["inputs"][mode]
                    and read_json(folder / "complete.json")["run"] == r["inputs"][mode],
                    "changed B17 process report",
                )
                proc.unchanged_checkpoint(args.root, r["checkpoints"][mode])
        verify(
            record["source"] == scripts(SOURCES)
            and process.cpu_affinity() == [args.cpu]
            and sha(proc.PLAN) == proc.PLAN_SHA,
            "changed B17 benchmark",
        )
        record.update(
            files=files, cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=store.check_memory()
        )
        write(args.output / "run.json", record)
        verify(tables(args.output, read_json(args.output / "run.json")) == rows, "B17 numerical readback")
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
        print(record["cpu_s"], rows["GATES"], flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), history=record, cost=process_time() - cpu))
        raise


if __name__ == "__main__":
    run(cli)
