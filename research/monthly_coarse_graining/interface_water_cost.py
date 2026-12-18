"""Price a conditional 11-node solve and its root diagnostics on the same 16 days.

Replay conditions match THRESHOLD.md. Replacing a solver with its known
answer, including its tangent, isolates a component cost. It is not a model.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .interface_resolution import full_year
from .paired_cost import paired, pin


def paths(dz, zz):
    import jax
    import jax.numpy as jnp

    from .causal_water import column, support

    step = column(dz, zz, with_tile=True)

    def solve(scale, soil, net, transpiration):
        def advance(state, inputs):
            water, tr = inputs
            new, growth, tile, _, _ = step(state, water, tr * scale)
            under = tile.solve.under_mcr.is_under_mcr[0].astype(jnp.float64)
            return new, (new, growth, under)

        return jax.lax.scan(advance, soil, (net, transpiration))[1]

    def diagnostics(scale, roots, mc, under, direction):
        def advance(prev, inputs):
            moisture, flags = inputs
            new, growth = support(moisture, prev, dz, flags.astype(bool))
            return new.roots, (new, growth, flags)

        return jax.lax.scan(advance, roots, (mc + (scale - 1.0) * direction, under))[1]

    return (jax.vmap(solve, (None, 0, 0, 0)), jax.vmap(diagnostics, (None, 0, 0, 0, 0)))


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .causal_water import Soil
    from .threshold_capture import SITE
    from .water_interface import archived_year

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    source = args.root / "outputs/research/monthly_coarse_graining/threshold_20261218"
    f, meta = full_year(source)
    site, shard, contract, z, _ = archived_year(args.root, args.archive, 1, 2002)
    verify(site == SITE, site)

    def field(key):
        (e,) = [v for v in contract["static_conditions"]["landpoint_static_leaves"] if v["name"] == key]
        return z["landpoint_static"][e["start"] : e["stop"]]

    verify(field("njsc").item() == 2 and field("hydrol_reinf_slope").item() == 0, "tile")
    dz, zz = field("hydrol_dz_mm"), field("hydrol_zz_mm")
    solve, readout = paths(dz, zz)
    # Days 2 to 17 inclusive. Each day starts at the preceding recorded day end.
    span = slice(1, 17)
    soil = Soil(*(f[k][:16, -1] for k in ("liquid", "roots", "uptake")))
    water = f["ground"][span] - f["bare"][span]
    args_full = jax.device_put((soil, water, f["transpir"][span]))
    calls, stats = {}, {}

    def compile_one(name, fn, values):
        def differentiated(scale, *data):
            return jax.jvp(lambda x: fn(x, *data), (scale,), (1.0,))

        for key, func in ((name + "_f", fn), (name + "_jvp", differentiated)):
            x = jax.device_put((1.0, *values))
            jax.block_until_ready(x)
            tick = time.perf_counter()
            exe = jax.jit(func).lower(*x).compile()
            stats[key] = dict(compile_s=time.perf_counter() - tick, temp_bytes=exe.memory_analysis().temp_size_in_bytes)
            calls[key] = lambda exe=exe, x=x: exe(*x)
            jax.block_until_ready(calls[key]())

    compile_one("soil", solve, args_full)
    reference = jax.device_get(calls["soil_jvp"]())
    (new, growth, under), (deriv, _, _) = reference
    gaps = {}
    for key, actual in (("liquid", new.mc), ("uptake", new.us), ("roots", new.roots), ("vegstress", growth)):
        gaps[key] = float(np.max(abs(actual - f[key][span])))
        verify(gaps[key] < 1e-8, gaps)
    np.testing.assert_array_equal(new.roots > 0, f["roots"][span] > 0)
    verify(np.isfinite(deriv.mc).all() and abs(deriv.mc).max() > 0, "uninformative tangent")
    compile_one("roots", readout, (soil.roots, new.mc, under, deriv.mc))
    for name, call in calls.items():
        expected = reference if name.endswith("_jvp") else reference[0]
        obtained = jax.device_get(call())
        for target, value in zip(jax.tree.leaves(expected), jax.tree.leaves(obtained), strict=True):
            verify(np.isfinite(value).all(), name)
            np.testing.assert_allclose(value, target, rtol=1e-8, atol=1e-9)

    timing = paired(calls, repeats=9, inner=4)
    for name in stats:
        stats[name].update(timing[name])
    report = dict(
        command=sys.argv,
        python=sys.executable,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        script=sha(Path(__file__).read_bytes()),
        column=sha(Path(__file__).with_name("causal_water.py").read_bytes()),
        frames=meta["recorded"]["frames"]["365"],
        shard=shard["shard_sha256"],
        days=[2, 17],
        gaps=gaps,
        max_mc_tangent=float(abs(deriv.mc).max()),
        timing=stats,
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("gaps", gaps, "ms", {name: t["median_ms"] for name, t in stats.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "archive", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
