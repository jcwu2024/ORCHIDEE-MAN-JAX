"""Untrained x64 CPU probes for a daily water decoder. No rollout or fitting.

The state, driver rows, optional online boundary inputs and projection seeds
are synthetic. A "live" head times a row-by-row map on GIVEN current inputs;
it does not simulate the column or connect its feedback graph.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

from .paired_cost import paired, pin

STATE, FORCING, LIVE, OUTPUT, STEPS = 117, 13, 24, 13, 48
ENCODERS = ("row", "tcn", "gru", "attention", "diagonal")
HEADS = ("direct", "online", "shared", "correct")
LAGS = (1, 2, 4, 8, 16, 32)


def initialize(kind, width, head, rank, seed):
    """Deterministic shapes. Matrices are runtime operands, not XLA constants."""
    import numpy as np

    if width % 4 or width < 4 or rank < 1 or kind not in ENCODERS or head not in HEADS:
        raise ValueError((width, rank, kind, head))
    rng = np.random.default_rng(seed)

    def matrix(a, b):
        return rng.normal(size=(a, b)) / np.sqrt(a)

    def affine(a, b):
        return matrix(a, b), np.zeros(b)

    d = width
    p = dict(state=affine(STATE, d), weather=matrix(FORCING, d), out=affine(d, OUTPUT))
    if kind == "tcn":
        p["stages"] = tuple(affine(2 * d, d) for _ in LAGS)
    if kind == "gru":
        p["x"] = affine(d, 3 * d)
        p["h"] = affine(d, 3 * d)
    if kind == "attention":
        p["qkv"] = affine(d, 3 * d)
        p["mix"] = affine(d, d)
        p["expand"] = affine(d, 2 * d)
        p["reduce"] = affine(2 * d, d)
    if kind == "diagonal":
        p["gates"] = affine(d, 3 * d)
        p["mix"] = affine(d, d)
    if head in ("online", "correct"):
        p["ctx"] = affine(d, rank)
        p["local"] = matrix(LIVE, rank)
        p["read"] = matrix(rank, OUTPUT)
    if head == "shared":
        # Per-face codes are distinct. The adjustment rule is shared across faces.
        p["ctx"] = affine(d, 10 * rank)
        p["local"] = matrix(6, rank)
        p["read"] = matrix(rank, 1)
        p["edge_ctx"] = affine(d, rank)
        p["edge_local"] = matrix(LIVE, rank)
        p["edge_read"] = matrix(rank, 3)
    return p


def dense(x, pair):
    return x @ pair[0] + pair[1]


def encode(kind, p, weather, start):
    """Input B x T x 13, B x 117. Hidden state is private to a single day."""
    import jax
    import jax.numpy as jnp

    x = jnp.tanh(weather @ p["weather"] + dense(start, p["state"])[:, None, :])
    b, t, d = x.shape
    if kind == "row":
        return x
    if kind == "tcn":
        for lag, pair in zip(LAGS, p["stages"], strict=True):
            past = jnp.pad(x, ((0, 0), (lag, 0), (0, 0)))[:, :t]
            z = dense(jnp.concatenate((x, past), axis=-1), pair)
            x = (x + jnp.tanh(z)) * (0.5**0.5)
        return x
    if kind == "gru":

        def step(h, inputs):
            uz, ur, um = jnp.split(inputs, 3, axis=-1)
            vz, vr, vm = jnp.split(dense(h, p["h"]), 3, axis=-1)
            z = jax.nn.sigmoid(uz + vz)
            m = jnp.tanh(um + jax.nn.sigmoid(ur + vr) * vm)
            new = z * h + (1 - z) * m
            return new, new

        _, y = jax.lax.scan(step, jnp.zeros_like(x[:, 0]), dense(x, p["x"]).swapaxes(0, 1))
        return y.swapaxes(0, 1)
    if kind == "attention":

        def norm(y):
            centered = y - y.mean(-1, keepdims=True)
            return centered * jax.lax.rsqrt((centered**2).mean(-1, keepdims=True) + 1e-5)

        q, k, v = dense(norm(x), p["qkv"]).reshape(b, t, 3, 4, d // 4).transpose(2, 0, 3, 1, 4)
        score = (q @ k.swapaxes(-1, -2)) / ((d // 4) ** 0.5)
        mask = jnp.arange(t)[:, None] >= jnp.arange(t)[None, :]
        prob = jax.nn.softmax(jnp.where(mask, score, -jnp.inf), axis=-1)
        x = x + dense((prob @ v).transpose(0, 2, 1, 3).reshape(b, t, d), p["mix"])
        return x + dense(jax.nn.silu(dense(norm(x), p["expand"])), p["reduce"])
    if kind == "diagonal":
        a, u, g = jnp.split(dense(x, p["gates"]), 3, axis=-1)

        def step(h, inputs):
            keep, proposal = inputs
            new = keep * h + (1 - keep) * proposal
            return new, new

        fields = (jax.nn.sigmoid(a).swapaxes(0, 1), jnp.tanh(u).swapaxes(0, 1))
        _, y = jax.lax.scan(step, jnp.zeros_like(x[:, 0]), fields)
        return x + dense(jax.nn.sigmoid(g) * y.swapaxes(0, 1), p["mix"])
    raise ValueError(kind)


def proposals(kind, head, p, weather, start, live):
    """Raw proposals only. Keep the physical value transforms outside this timing."""
    import jax
    import jax.numpy as jnp

    x = encode(kind, p, weather, start)
    y = dense(x, p["out"])
    if head == "direct":
        return y
    ctx = dense(x, p["ctx"])

    def adjust(fields):
        context, observed = fields
        return jnp.tanh(context + observed @ p["local"]) @ p["read"]

    if head == "correct":
        # Inputs would have been obtained in a first physical pass. Return
        # both proposals, so the base readout is available to that pass.
        return y, y + adjust((ctx, live))

    def shared(fields):
        context, edge, observed = fields
        soil, sink = observed[:, :11], observed[:, 11:22]
        boundary = jnp.broadcast_to(observed[:, None, 22:], (soil.shape[0], 10, 2))
        adjacent = jnp.stack((soil[:, :-1], soil[:, 1:], sink[:, :-1], sink[:, 1:]), axis=-1)
        features = jnp.concatenate((adjacent, boundary), axis=-1)
        face = jnp.tanh(context.reshape(soil.shape[0], 10, -1) + features @ p["local"]) @ p["read"]
        other = jnp.tanh(edge + observed @ p["edge_local"]) @ p["edge_read"]
        return jnp.concatenate((other[:, :1], face[..., 0], other[:, 1:]), axis=-1)

    if head == "shared":
        data = (ctx, dense(x, p["edge_ctx"]), live)
        fn = shared
    elif head == "online":
        data = (ctx, live)
        fn = adjust
    else:
        raise ValueError(head)
    # A serial call per row, with vectorization only across sites/soil faces.
    correction = jax.lax.map(fn, tuple(f.swapaxes(0, 1) for f in data))
    return y + correction.swapaxes(0, 1)


def inputs(batch, seed, steps=STEPS):
    import numpy as np

    rng = np.random.default_rng(seed)
    return tuple(
        rng.normal(size=shape)
        for shape in (
            (batch, steps, FORCING),
            (batch, STATE),
            (batch, steps, LIVE),
            (batch, STATE),
            (batch, steps, LIVE),
            (batch, steps, OUTPUT),
        )
    )


def workload(kind, head, mode):
    """JVP and transposed products w.r.t. the daily state and live inputs, weights fixed."""
    import jax

    def run(p, weather, start, live, ds, dl, cot):
        def fun(state, observed):
            return proposals(kind, head, p, weather, state, observed)

        if mode == "forward":
            return fun(start, live)
        if mode == "jvp":
            return jax.jvp(fun, (start, live), (ds, dl))
        if mode == "reverse":
            out, pull = jax.vjp(fun, start, live)
            return out, pull((cot, cot) if head == "correct" else cot)
        raise ValueError(mode)

    return run


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    import jax_orchidee

    if proc.cpu_affinity() != [args.cpu] or jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Requires a pinned x64 CPU")
    if min(args.batch, args.repeats, args.inner) < 1:
        raise ValueError("empty benchmark")
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    cases = [(kind, args.head, width) for width in args.width for kind in args.kind]
    if args.compare_heads:
        cases = [(kind, head, width) for width in args.width for kind in args.kind for head in HEADS]
    fields = jax.device_put(inputs(args.batch, args.seed + 1))
    weather, start, live, ds, dl, cot = fields
    run_info = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        command=sys.argv,
        python=sys.executable,
        package=jax_orchidee.__file__,
        platform=platform.platform(),
        jax=jax.__version__,
        numpy=np.__version__,
        affinity=proc.cpu_affinity(),
        shape=[list(x.shape) for x in fields],
        seed=args.seed,
        rank=args.rank,
        repeats=args.repeats,
        inner=args.inner,
        cases={},
    )
    calls = {mode: {} for mode in ("forward", "jvp", "reverse")}
    for kind, head, width in cases:
        label = f"{kind}-{width}-{head}"
        p = jax.device_put(initialize(kind, width, head, args.rank, args.seed))
        stats = dict(parameters=sum(x.size for x in jax.tree.leaves(p)))
        results = {}
        for mode in calls:
            start_compile = perf_counter()
            exe = jax.jit(workload(kind, head, mode)).lower(p, *fields).compile()
            meta = dict(compile_s=perf_counter() - start_compile, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
            if mode == "jvp":
                jvp_exe = exe
            calls[mode][label] = lambda f=exe, weights=p: f(weights, *fields)
            tick = perf_counter()
            results[mode] = jax.block_until_ready(calls[mode][label]())
            meta["first_ms"] = 1000 * (perf_counter() - tick)
            stats[mode] = meta
            if not all(np.isfinite(a).all() for a in jax.tree.leaves(results[mode])):
                raise ArithmeticError((label, mode))
        y, (y1, tangent), (y2, (gs, gl)) = results["forward"], results["jvp"], results["reverse"]
        for a, b, c in zip(*map(jax.tree.leaves, (y, y1, y2)), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(a, c, atol=1e-10, rtol=1e-10)
        lhs = sum(np.vdot(row, cot) for row in jax.tree.leaves(tangent))
        rhs = np.vdot(ds, gs) + np.vdot(dl, gl)
        np.testing.assert_allclose(lhs, rhs, atol=1e-9, rtol=1e-10)
        stats["adjoint_abs"] = float(abs(lhs - rhs))
        k = 19
        modified = (weather.at[:, k:].add(0.4), start, live.at[:, k:].add(0.3), ds, dl, cot)
        changed, new_tangent = jvp_exe(p, *modified)
        for before, after in zip(jax.tree.leaves((y1, tangent)), jax.tree.leaves((changed, new_tangent)), strict=True):
            np.testing.assert_array_equal(before[:, :k], after[:, :k])
        stats["prefix_rows"] = k
        run_info["cases"][label] = stats
        print("checked", label, stats["parameters"], flush=True)

    for mode, group in calls.items():
        for fn in group.values():
            jax.block_until_ready(fn())
        for key, timings in paired(group, args.repeats, args.inner).items():
            run_info["cases"][key][mode].update(timings)
        print(mode, [(k, round(v[mode]["median_ms"], 3)) for k, v in run_info["cases"].items()], flush=True)
    run_info.update(
        wall_s=perf_counter() - started, process_cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
    )
    (args.output / "run.json").write_text(json.dumps(run_info, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--width", type=int, nargs="+", default=[32])
    parser.add_argument("--kind", choices=ENCODERS, nargs="+", default=list(ENCODERS))
    parser.add_argument("--head", choices=HEADS, default="direct")
    parser.add_argument("--compare-heads", action="store_true")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261218)
    run(parser.parse_args())
