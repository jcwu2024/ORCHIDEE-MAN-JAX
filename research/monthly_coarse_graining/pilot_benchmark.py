"""Single logical CPU benchmark. Use a fresh process per length, batch and execution mode."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter


def run(args):
    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1"
    )

    import jax
    import jax.numpy as jnp
    import numpy as np

    from .carbon_pilot import simulate
    from .pilot_data import load_window

    def loss(s, p, x):
        states, metrics = simulate(s, p, x, remat=args.mode == "remat")
        # A fixed, nonzero terminal-month test objective. No parameter updates.
        return 0.5 * jnp.sum((metrics[-1, :2] / 10.0) ** 2), (states, metrics)

    w = load_window(args.root, args.archive, "transition")
    data = w.inputs(args.months)
    func = loss if args.mode == "forward" else jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)
    if args.batch > 1:
        data = tuple(np.repeat(a[None], args.batch, axis=0) for a in data)
        func = jax.vmap(func)
    data = jax.block_until_ready(jax.device_put(data))
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu]
    t = perf_counter()
    if args.mode.startswith("block"):
        from .pilot_blocks import blocked

        evaluate, temp_bytes = blocked(*data, int(args.mode[5:]))
    else:
        executable = jax.jit(func).lower(*data).compile()
        temp_bytes = executable.memory_analysis().temp_size_in_bytes

        def evaluate():
            return executable(*data)

    compile_s = perf_counter() - t
    rss = proc.memory_info().rss

    def call():
        return jax.block_until_ready(evaluate())

    t = perf_counter()
    check = call()
    first = perf_counter() - t
    timings = []
    for _ in range(3):
        call()
    for _ in range(args.repeats):
        t = perf_counter()
        call()
        timings.append((perf_counter() - t) * 1000)
    mem = proc.memory_info()
    ((value, (states, metrics)), grads) = (check, ()) if args.mode == "forward" else check
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(check))
    if grads:
        np.testing.assert_array_equal(np.asarray(grads[2])[..., -1], 0.0)
    ref = w.states[w.lengths.cumsum()[: args.months]]
    np.testing.assert_allclose(states, np.broadcast_to(ref, states.shape), rtol=0, atol=1e-9)
    rec = dict(
        months=args.months,
        batch=args.batch,
        mode=args.mode,
        days=int(w.lengths[: args.months].sum()),
        compile_s=compile_s,
        first_ms=1000 * first,
        median_ms=float(np.median(timings)),
        q10_ms=float(np.quantile(timings, 0.1)),
        q90_ms=float(np.quantile(timings, 0.9)),
        pre_run_mib=rss / 2**20,
        peak_mib=mem.peak_wset / 2**20,
        xla_temp_bytes=temp_bytes,
        loss=float(np.asarray(value).mean()),
        param_grad=np.asarray(grads[1]).reshape(-1, 2)[0].tolist() if grads else None,
        first_gpp_grad=float(np.asarray(grads[2]).flat[0]) if grads else None,
        times_ms=timings,
        command=sys.argv,
        python=sys.executable,
        system=platform.platform(),
        jax=jax.__version__,
        numpy=np.__version__,
        cpu=proc.cpu_affinity(),
        psutil=psutil.__version__,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.months}-{args.batch}-{args.mode}.json").open("x") as f:
        json.dump(rec, f, indent=2)
    print(args.months, args.batch, args.mode, round(rec["median_ms"], 3), round(rec["peak_mib"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--months", type=int, required=True, choices=[1, 12, 60])
    parser.add_argument("--batch", type=int, default=1, choices=[1, 16])
    parser.add_argument("--mode", required=True, choices=["forward", "reverse", "remat", "block1", "block12"])
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=21)
    run(parser.parse_args())
