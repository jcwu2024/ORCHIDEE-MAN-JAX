"""Assimilation cost probe: fuse the daily state after a weather-only encoder.

This is a distinct conditional architecture. Caching is compared only to
recomputing that same architecture. No training, coupling or scientific data.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from itertools import cycle
from pathlib import Path
from time import perf_counter, process_time

from .network_cost import STATE, dense, encode, initialize, inputs
from .paired_cost import paired, pin


def features(kind, p, weather):
    """At fixed weights, the bias but no daily state enters the time encoder."""
    import jax.numpy as jnp

    return encode(kind, p, weather, jnp.zeros((weather.shape[0], STATE), dtype=weather.dtype))


def online(p, code, state, live):
    """State-dependent terms must be recomputed for every parameter trial."""
    import jax
    import jax.numpy as jnp

    x = jnp.tanh(code + (state @ p["state"][0])[:, None, :])
    base, context = dense(x, p["out"]), dense(x, p["ctx"])

    def correction(pair):
        c, r = pair
        return jnp.tanh(c + r @ p["local"]) @ p["read"]

    return base + jax.lax.map(correction, (context.swapaxes(0, 1), live.swapaxes(0, 1))).swapaxes(0, 1)


def make_call(kind, mode, cached):
    import jax

    def run(p, source, state, live, ds, dl, cot):
        code = source if cached else features(kind, p, source)

        def fn(s, r):
            return online(p, code, s, r)

        if mode == "forward":
            return fn(state, live)
        if mode == "jvp":
            return jax.jvp(fn, (state, live), (ds, dl))
        if mode == "reverse":
            out, pull = jax.vjp(fn, state, live)
            return out, pull(cot)
        raise ValueError(mode)

    return run


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    import jax_orchidee

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled or proc.cpu_affinity() != [args.cpu]:
        raise RuntimeError("Requires a pinned x64 CPU")
    args.output.mkdir(parents=True, exist_ok=False)
    clock = perf_counter()
    info = dict(
        python=sys.executable,
        package=jax_orchidee.__file__,
        command=sys.argv,
        settings={k: v for k, v in vars(args).items() if k != "output"},
        scripts={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("weather_cache.py", "network_cost.py", "paired_cost.py")
        },
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        jax=jax.__version__,
        numpy=np.__version__,
        platform=platform.platform(),
        results={},
    )
    p = jax.device_put(initialize(args.kind, args.width, "online", args.rank, args.seed))
    weather, *dynamic = jax.device_put(inputs(args.batch, args.seed + 1))

    def compile_fn(fn, data):
        start = perf_counter()
        exe = jax.jit(fn).lower(*data).compile()
        elapsed = perf_counter() - start
        start = perf_counter()
        result = jax.block_until_ready(exe(*data))
        first = perf_counter() - start
        return (
            exe,
            result,
            dict(compile_s=elapsed, first_ms=1000 * first, temp_bytes=exe.memory_analysis().temp_size_in_bytes),
        )

    build, code, info["build"] = compile_fn(lambda p, w: features(args.kind, p, w), (p, weather))
    info["build"].update(paired({"build": lambda: build(p, weather)}, args.repeats, args.inner)["build"])
    info["bytes_per_site_day"] = code.nbytes // args.batch
    # Rotate distinct host-resident JAX buffers. Values stay identical for
    # derivative checks; this does not model disk transfer or a global run.
    buffers = [jax.device_put(np.array(code, copy=True)) for _ in range(args.buffers)]
    jax.block_until_ready(buffers)
    if len({x.unsafe_buffer_pointer() for x in buffers}) != args.buffers:
        raise RuntimeError("reused cache address")

    for mode in ("forward", "jvp", "reverse"):
        data = {}
        full, ref, data["recompute"] = compile_fn(make_call(args.kind, mode, False), (p, weather, *dynamic))
        hot, candidate, data["hot"] = compile_fn(make_call(args.kind, mode, True), (p, code, *dynamic))
        iterator = cycle(buffers)
        calls = {
            "recompute": lambda: full(p, weather, *dynamic),
            "hot": lambda: hot(p, code, *dynamic),
            "rotate": lambda: hot(p, next(iterator), *dynamic),
        }
        data["rotate"] = {}
        for name, result in [("hot", candidate), ("rotate", calls["rotate"]())]:
            errors = []
            for a, b in zip(jax.tree.leaves(ref), jax.tree.leaves(result), strict=True):
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise ArithmeticError((mode, name))
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
                errors.append(float(abs(a - b).max()))
            data[name]["max_abs"] = errors
        for key, v in paired(calls, args.repeats, args.inner).items():
            data[key].update(v)
        info["results"][mode] = data
        print(mode, [(k, round(v["median_ms"], 3)) for k, v in data.items()], flush=True)
    info.update(
        wall_s=perf_counter() - clock, process_cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--buffers", type=int, default=256)
    parser.add_argument("--kind", choices=("diagonal", "gru", "attention", "tcn"), default="diagonal")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261218)
    run(parser.parse_args())
