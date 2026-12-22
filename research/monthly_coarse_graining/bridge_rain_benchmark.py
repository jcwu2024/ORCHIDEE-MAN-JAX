"""B20 matched 021 three-year CPU cost and local physical log-parameter derivatives."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/rain")
PLAN = Path(__file__).with_name("BRIDGE_RAIN_PROTOCOL.md")
PLAN_SHA = "04c1e691f0c055cf53db4d9cde8c10ee16eee0c28c3118e5570b58c39c67f6ad"
SEEDS = (43, 71)


def options(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_excess_benchmark as bench
from . import bridge_rain as rain
from .compact_audit import array_sha, read_json, sha
from .compact_run import PARAMS, interval, measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODES = ("old", *rain.MODES)
SITE, N = bench.SITE, bench.N


class Feedback(NamedTuple):
    head: dict
    flags: object


def advance_with(integrate, logs, site, column, params, days, core, norm, feedback):
    # B7c's prefix verifier uses argument slot 4 for the original M48 initializer.
    p = {"m48": core, "rain": feedback.head}
    final, (daily, pred, x) = integrate(
        site,
        column,
        params * jnp.exp(logs),
        days,
        p,
        norm,
        feedback.flags,
        trace=True,
        remat=True,
        signed=True,
    )
    return final, daily, pred.end, pred.roots, x.gpp, x.assimilate


def advance(logs, *args):
    return advance_with(rain.integrate, logs, *args)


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
    verify(mode in MODES and kind in KERNELS and KERNELS[kind][0] is fn, "B20 benchmark kernel")
    if mode == "old":
        verify(feedback is None, "original M48 receives no rain head")
        return key, fn
    verify(
        isinstance(feedback, Feedback)
        and np.shape(feedback.flags) == (2,)
        and np.asarray(feedback.flags).dtype == np.bool_
        and np.array_equal(feedback.flags, rain.flags(mode)),
        "B20 registered rain switches",
    )
    # Dynamic weights and switches have identical shapes for the three candidates.
    return "rain." + kind, KERNELS[kind][1]


class Cache(bench.grad.Cache):
    def build(self, key, fn, *args):
        tag, selected = kernel(key, fn, args[-1])
        return super().build(tag, selected, *args)


def sources():
    from . import bridge_rain_process as proc

    return tuple(dict.fromkeys((*bench.SOURCES, *proc.source_files(), "bridge_rain_benchmark")))


def process_path(root, mode, seed):
    verify(mode in MODES and seed in SEEDS, "B20 process path")
    base = Path(root) / BASE
    if mode == "old":
        return base.parent / "trace/extended" / str(seed)
    return base / "process" / mode / str(seed)


def arg_for(args, mode, seed):
    return argparse.Namespace(root=args.root, mode=mode, seed=seed)


def rain_memory(value, mode, *, initial=False):
    a = np.asarray(value)
    verify(
        mode in rain.MODES and a.shape == (60,) and a.dtype == np.float64 and np.isfinite(a).all(),
        "B20 carried 60-value memory",
    )
    tail = a[48:]
    verify(np.all(tail >= 0), "B20 nonnegative rainfall history")
    if initial or mode == "today":
        np.testing.assert_array_equal(tail, np.zeros(12, dtype=np.float64))
    return dict(
        elements=a.size,
        sha=array_sha(a),
        rain_sha=array_sha(tail),
        rain_elements=tail.size,
        rain_min=float(tail.min()),
        rain_max=float(tail.max()),
    )


def projection(sigma):
    scale = np.asarray(sigma, dtype=np.float64)
    verify(scale.shape == (78,) and np.isfinite(scale).all() and (scale > 0).all(), "B20 observation weights")
    return np.linspace(0.5, 1.5, 78) / (78 * scale)


def prepare(args, ident, data, seed):
    from . import bridge_rain_process as proc

    root = args.root
    base = process_path(root, "old", seed)
    original, old = proc.read.trace_receipt(base, ident, data, "extended", seed, False)
    case, folder, row, ref = bench.floor.b3_site(data, SITE, base, original)
    p, norm, ck = proc.trace.weights(root, ident, data, "extended", seed)
    verify(ck == original["checkpoint"], "B20 original M48 checkpoint")
    days = interval(case.days, int(case.state.clock), 0, N)
    inputs, checkpoints, archives, parents, values, memory = {}, {}, {}, {}, {}, {}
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
                and all(binding["start"][k] == ck[k] for k in ("network", "report", "step", "weights"))
                and binding["network"]["feedback"] == mode
                and set(net) == {"m48", "rain"},
                "B20 registered weights and same historical M48 start",
            )
            jax.tree.map(np.testing.assert_array_equal, norm, scale)
            core, extra = net["m48"], Feedback(net["rain"], rain.flags(mode))
        verify(
            rec["runtime"] == ident
            and rec["selection"] == data.evidence
            and entry["site"] == SITE
            and all(entry[k] == ref[k] for k in ("case", "reference", "report")),
            "B20 forcing, initial state and physical target identity",
        )
        arm = entry["arms"]["base"]
        verify(arm["status"] == "ok" and arm["control"]["pass_all"], "B20 base forecast missing")
        np.testing.assert_array_equal(arm["params"], case.params)
        a = proc.read.load_forecast(path / SITE / "base.npz", arm, case)
        if mode != "old":
            final = proc.validate_terminal(a, arm["last_clock"], mode)
            checked = rain_memory(a["column.memory"], mode)
            initial = rain_memory(jax.device_get(rain.begin(net, case.state).memory), mode, initial=True)
            verify(
                final["elements"] == initial["elements"] == checked["elements"] == 60
                and final["end"] == checked["sha"] == arm["memory"]["end"]
                and checked["rain_elements"] == final["rain_elements"] == arm["memory"]["rain_elements"] == 12
                and checked["rain_sha"] == final["rain_sha"] == arm["memory"]["rain_sha"]
                and initial["sha"] == arm["memory"]["initial"]
                and arm["memory"]["extra_zero"],
                "B20 initial and terminal rain-memory receipt",
            )
            memory[mode] = dict(initial=initial, terminal=checked, flags=rain.flags(mode).tolist())
        archives[mode] = a
        parents[mode] = arm["sha"]
        inputs[mode] = digest
        checkpoints[mode] = rec["checkpoint"]
        values[mode] = jax.block_until_ready(
            jax.device_put((case.site, case.state, case.params, days, core, scale, extra))
        )
    actual, physical = proc.trace.shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(actual, case.params)
    verify(
        actual.shape == (4,) and np.isfinite(actual).all() and (actual > 0).all() and physical["carbon.valid"].all(),
        "B20 physical baseline",
    )
    sigma = bench.obs.normalize(bench.obs.observe(physical["obs"][:N]))
    weights = projection(sigma)
    group = dict(
        seed=seed,
        case=row["case"],
        reference=row["arms"]["base"],
        params=actual.tolist(),
        inputs=inputs,
        checkpoints=checkpoints,
        forecasts=parents,
        memory=memory,
        sigma=sigma.tolist(),
        projection=weights.tolist(),
        models={m: dict(builds={}, timings={}) for m in MODES},
    )
    return case, values, archives, physical, sigma, weights, group


def gates(record):
    """Keep B17's per-seed derivative and CPU gates, with no pooled seed comparisons."""
    rows = []
    verify(set(record["seeds"]) == {str(s) for s in SEEDS}, "B20 both registered seeds")
    for seed in SEEDS:
        group = record["seeds"][str(seed)]["models"]
        verify(set(group) == set(MODES), "B20 missing timed forecast")
        for mode in MODES:
            model = group[mode]
            agreement = model["agreement"]
            ratios = {}
            for kind in ("forward", "vjp", "jvp"):
                num, den = (group[m]["timings"][kind]["cpu_s"]["median"] for m in (mode, "old"))
                verify(np.isfinite([num, den]).all() and min(num, den) > 0, "B20 invalid CPU time")
                ratios[kind + "_ratio"] = num / den
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    **ratios,
                    reverse_abs=agreement["reverse_max_absolute"],
                    missing=agreement["fd_missing"],
                    failed_sides=len(model["fd_failures"]),
                    each_entry_any_step=agreement["each_entry_any_step"],
                    reverse_ok=agreement["reverse_ok"],
                    derivatives_ok=agreement["reverse_ok"]
                    and agreement["each_entry_any_step"]
                    and agreement["fd_missing"] == 0
                    and not model["fd_failures"],
                    time_ok=max(ratios["forward_ratio"], ratios["vjp_ratio"]) <= 1.25,
                )
            )
    return rows


def combine_tables(groups):
    """Merge B7c two-model outputs while verifying the original is identical in each pair."""
    verify(
        len(groups) == len(rain.MODES) and {m for m, _ in groups} == set(rain.MODES), "B20 all three paired comparisons"
    )
    combined = {}
    for mode, tables in groups:
        verify(mode in rain.MODES and set(tables) == {"TIMES", "DIFFERENCES"}, "B20 paired table identity")
        for name, rows in tables.items():
            verify({r["mode"] for r in rows} == {"old", mode}, "B20 paired models")
            if name not in combined:
                combined[name] = list(rows)
            else:
                verify(
                    [r for r in combined[name] if r["mode"] == "old"] == [r for r in rows if r["mode"] == "old"],
                    "changed B20 reference",
                )
                combined[name].extend(r for r in rows if r["mode"] == mode)
    verify(
        len(combined["TIMES"]) == len(SEEDS) * len(MODES) * 3
        and len(combined["DIFFERENCES"]) == len(SEEDS) * len(MODES) * len(bench.grad.STEPS) * 4,
        "B20 complete timing and difference tables",
    )
    return combined


def tables(folder, record):
    pairs = []
    for mode in rain.MODES:
        subset = {
            "seeds": {
                seed: {"models": {m: v["models"][m] for m in ("old", mode)}} for seed, v in record["seeds"].items()
            }
        }
        pairs.append((mode, bench.tables(folder, subset)))
    combined = combine_tables(pairs)
    # Check the original nonzero projection in every independently read archive.
    first = record["seeds"][str(SEEDS[0])]
    for seed, group in record["seeds"].items():
        verify(
            all(group[k] == first[k] for k in ("case", "reference", "params", "sigma", "projection")),
            "B20 common physical target and projection across seeds",
        )
        sigma = np.asarray(group["sigma"])
        weights = projection(sigma)
        np.testing.assert_array_equal(weights, group["projection"])
        for mode, model in group["models"].items():
            z = bench.trace.package.read_npz(folder / seed / mode / "derivatives.npz", model["arrays"])
            np.testing.assert_array_equal(z["sigma"], sigma)
            np.testing.assert_array_equal(z["weights"], weights)
    return dict(**combined, GATES=gates(record))


def run(args):
    from . import bridge_rain_process as proc

    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    proc.trace.batch_parents.check_runtime(args, ids)
    verify(
        proc.BASE == BASE
        and proc.PLAN_SHA == PLAN_SHA == sha(PLAN)
        and tuple(proc.MODES) == rain.MODES
        and tuple(proc.SEEDS) == SEEDS
        and all(os.getenv(k) == v for k, v in ENV.items())
        and args.output.resolve() == (args.root / BASE / "benchmark").resolve()
        and not args.output.exists(),
        "registered B20 benchmark scope",
    )
    for seed in SEEDS:
        for mode in rain.MODES:
            proc.sealed(process_path(args.root, mode, seed), mode, seed)
    data, loading = measured(proc.trace.inputs, args.root, ident)
    store = Cache(process)
    source = scripts(sources())
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=PLAN_SHA,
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
                model = group["models"][mode]
                agree, model["verification"] = measured(
                    bench.check,
                    store,
                    mode,
                    values[mode],
                    case,
                    archives[mode],
                    physical,
                    results[mode],
                    model,
                    args.output / str(seed) / mode,
                    sigma,
                    weights,
                )
                print(seed, mode, agree, flush=True)
                write(args.output / "run.json", record)
            del pack, case, values, archives, physical, results
        rows = tables(args.output, record)
        files = {k: bench.audit.save(args.output / f"BRIDGE_RAIN_CPU_{k}.tsv", v) for k, v in rows.items()}
        for seed in SEEDS:
            r = record["seeds"][str(seed)]
            for mode in MODES:
                folder = process_path(args.root, mode, seed)
                verify(
                    sha(folder / "run.json") == r["inputs"][mode]
                    and read_json(folder / "complete.json")["run"] == r["inputs"][mode],
                    "changed B20 process receipt",
                )
                proc.unchanged_checkpoint(args.root, r["checkpoints"][mode])
        verify(
            source == scripts(sources()) and process.cpu_affinity() == [args.cpu] and sha(PLAN) == PLAN_SHA,
            "changed B20 source or CPU",
        )
        record.update(
            files=files, cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=store.check_memory()
        )
        write(args.output / "run.json", record)
        verify(tables(args.output, read_json(args.output / "run.json")) == rows, "B20 numerical readback")
        verify(
            all(sha(args.output / f"BRIDGE_RAIN_CPU_{k}.tsv") == v["sha"] for k, v in files.items()), "B20 table seal"
        )
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=store.check_memory(),
            peak_private_mib=process.memory_info().peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
        print(record["cpu_s"], rows["GATES"], flush=True)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), history=record, cost=process_time() - cpu))
        raise


if __name__ == "__main__":
    run(cli)
