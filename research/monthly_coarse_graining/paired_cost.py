"""Paired CPU cost of fixed demand vs simulated demand, including two AD workloads."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter, process_time


def pin(cpu):
    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([cpu])
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1"
    )
    return proc


def paired(calls, repeats, inner=1):
    import jax
    import numpy as np

    names = list(calls)
    samples = {key: [] for key in calls}
    cpu = {key: [] for key in calls}
    for i in range(repeats):
        for k in names if i % 2 == 0 else names[::-1]:
            start = perf_counter()
            work = process_time()
            for _ in range(inner):
                jax.block_until_ready(calls[k]())
            cpu[k].append(1000 * (process_time() - work) / inner)
            samples[k].append(1000 * (perf_counter() - start) / inner)
    results = {}
    for k, y in samples.items():
        t = np.array(y)
        results[k] = dict(
            median_ms=float(np.median(t)),
            q10_ms=float(np.quantile(t, 0.1)),
            q90_ms=float(np.quantile(t, 0.9)),
            median_ratio=float(np.median(t / np.array(samples[names[0]]))),
            mean_process_ms=float(np.mean(cpu[k])),
            ms=y,
        )
    return results


def compile_case(data, step, mode):
    import jax

    from .carbon_pilot import simulate
    from .pilot_blocks import blocked, terminal_loss

    if mode == "all_grad":
        return blocked(*data, 1, daily_step=step)

    def loss(s, p, x):
        states, metrics = simulate(s, p, x, daily_step=step)
        return terminal_loss(metrics), (states, metrics)

    f = loss if mode == "forward" else jax.jacfwd(loss, argnums=1, has_aux=True)
    exe = jax.jit(jax.vmap(f)).lower(*data).compile()
    return lambda: exe(*data), exe.memory_analysis().temp_size_in_bytes


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import require
    from .carbon_pilot import day
    from .feedback import feedback_day, load_pair

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "backend")
    fixed, live, _ = load_pair(args.root, args.archive, "transition")
    args.output.mkdir(parents=True, exist_ok=False)
    rec = dict(
        cpu=args.cpu,
        batch=args.batch,
        months=args.months,
        days=int(live.lengths[: args.months].sum()),
        jax=jax.__version__,
        numpy=np.__version__,
        python=sys.executable,
        platform=platform.platform(),
        command=sys.argv,
        inputs=live.sources,
    )
    data = {}
    for key, w in (("fixed", fixed), ("live", live)):
        data[key] = jax.block_until_ready(
            jax.device_put(tuple(np.repeat(a[None], args.batch, axis=0) for a in w.inputs(args.months)))
        )
    ref = fixed.states[fixed.lengths.cumsum()[: args.months]]
    control = {}
    for mode in ("forward", "all_grad", "param_grad"):
        calls = {}
        meta = {}
        for key, step in (("fixed", day), ("live", feedback_day)):
            start = perf_counter()
            calls[key], temp = compile_case(data[key], step, mode)
            compile_s = perf_counter() - start
            t = perf_counter()
            check = jax.block_until_ready(calls[key]())
            first = perf_counter() - t
            require(all(np.isfinite(a).all() for a in jax.tree.leaves(check)), "invalid output")
            if mode == "all_grad":
                (loss, (states, metrics)), (ds, dp, dx) = check
                np.testing.assert_array_equal(np.asarray(dx)[..., -1], 0.0)
                control[key] = np.asarray(dp)
            elif mode == "param_grad":
                dp, (states, metrics) = check
                np.testing.assert_allclose(dp, control[key], atol=1e-9, rtol=1e-10)
            else:
                loss, (states, metrics) = check
            np.testing.assert_allclose(states, np.broadcast_to(ref, states.shape), atol=1e-9, rtol=0)
            if key == "fixed" and mode == "forward":
                target = np.asarray(metrics)
            np.testing.assert_allclose(metrics, target, atol=1e-9, rtol=0)
            meta[key] = dict(
                compile_s=compile_s,
                first_ms=first * 1000,
                temp_bytes=temp,
                derivatives=np.asarray(dp[0]).tolist() if mode != "forward" else None,
            )
            jax.block_until_ready(calls[key]())
        stats = paired(calls, args.repeats)
        rec[mode] = {k: {**meta[k], **stats[k]} for k in calls}
        print(mode, [(k, round(r["median_ms"], 3), round(r["median_ratio"], 3)) for k, r in stats.items()], flush=True)
    rec["peak_process_mib"] = proc.memory_info().peak_wset / 2**20
    (args.output / "paired.json").write_text(json.dumps(rec, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "archive", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--months", type=int, default=60)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=12)
    run(parser.parse_args())
