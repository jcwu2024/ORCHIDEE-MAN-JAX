"""CPU cost of an untrained, reference-centred readout inside a real soil balance.

The reference trajectory and raw network offsets are external timing controls.
Neither the value agreement nor the derivative checks measure predictive skill.
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .flux_replay import Flux, functions, uptake
from .network_cost import dense, initialize, inputs
from .paired_cost import paired, pin
from .weather_cache import features

GAIN = 1e-3  # mm per unit of raw output, fixed for this timing control only


def prepare(p, code, soil, extras):
    import jax.numpy as jnp

    state = jnp.concatenate((*soil, extras), axis=-1)
    hidden = jnp.tanh(code + (state @ p["state"][0])[:, None])
    return dense(hidden, p["out"])[..., :12], dense(hidden, p["ctx"])


def adjust(p, context, soil, tr, net, potential):
    """Read the current entry, never the next moisture or root profile."""
    import jax
    import jax.numpy as jnp

    sink = jax.vmap(uptake)(soil.us, tr)
    signals = jnp.concatenate((soil.mc, sink, net[:, None], potential[:, None]), axis=-1)
    return (jnp.tanh(context + signals @ p["local"]) @ p["read"])[:, :12]


def runner(teacher, settle, *, physics=False, feedback=False, cached=False):
    import jax

    def run(fixed, dynamic):
        soil, tr, net, extras = dynamic
        if physics:
            return teacher(soil, net, tr)[0]
        p, weather, code, potential, q0, reference = fixed
        if not cached:
            code = features("diagonal", p, weather)
        base, ctx = prepare(p, code, soil, extras)

        def step(entry, data):
            demand, surface, evap, y, c, q, anchor = data
            if feedback:
                y = y + adjust(p, c, entry, demand, surface, evap)
            values = q + GAIN * (y - anchor)
            # The 12-component merged interface used by flux_replay.
            flux = Flux(values[:, 1:11], values[:, 0], values[:, 11])
            out = settle(entry, surface[:, None], demand[:, None], jax.tree.map(lambda x: x[:, None], flux))
            out = jax.tree.map(lambda x: x[:, 0], out)
            return out.soil, out

        rows = (tr, net, potential, base, ctx, q0, reference)
        _, result = jax.lax.scan(step, soil, tuple(x.swapaxes(0, 1) for x in rows))
        return jax.tree.map(lambda x: x.swapaxes(0, 1), result)

    return run


def task(fn, mode):
    import jax

    def call(fixed, dynamic, tangent, cot):
        def predict(d):
            return fn(fixed, d)

        if mode == "forward":
            return predict(dynamic)
        if mode == "jvp":
            return jax.jvp(predict, (dynamic,), (tangent,))
        if mode == "reverse":
            out, pull = jax.vjp(predict, dynamic)
            return out, pull(cot)[0]
        raise ValueError(mode)

    return call


def run(args):
    proc = pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np

    import jax_orchidee

    from .causal_water import Soil
    from .interface_resolution import full_year
    from .memory_swap import weights
    from .threshold_capture import SITE
    from .water_interface import archived_year

    verify(
        jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu],
        "pinned x64 CPU",
    )
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    f, meta = full_year(args.root / "outputs/research/monthly_coarse_graining/threshold_20261218")
    site, shard, contract, z, _ = archived_year(args.root, args.archive, 1, 2002)

    def field(key):
        (entry,) = [v for v in contract["static_conditions"]["landpoint_static_leaves"] if v["name"] == key]
        return z["landpoint_static"][entry["start"] : entry["stop"]]

    verify(site == SITE and field("njsc").item() == 2 and field("hydrol_reinf_slope").item() == 0, "tile")
    dz, zz = field("hydrol_dz_mm"), field("hydrol_zz_mm")
    teacher, settle, _ = functions(dz, zz, weights(dz))
    i = args.start_day - 1
    verify(1 <= i <= 349 and min(args.inner, args.repeats) > 0, "16 independent days in 2002 with previous entries")
    slot = slice(i, i + 16)
    soil = Soil(*(f[k][i - 1 : i + 15, -1] for k in ("liquid", "roots", "uptake")))
    w, s, *_ = inputs(16, args.seed + 1)
    p = initialize("diagonal", 32, "online", 16, args.seed)
    tr, net, potential = f["transpir"][slot], f["ground"][slot] - f["bare"][slot], f["potential"][slot]
    p, w, dynamic, potential = jax.device_put((p, w, (soil, tr, net, s[:, 33:]), potential))
    soil, tr, net, extras = dynamic
    code = features("diagonal", p, w)
    truth, q = jax.jit(teacher)(soil, net, tr)
    q0 = jnp.concatenate((q.runoff[..., None], q.interfaces, q.drain[..., None]), axis=-1)
    for y, key in zip(truth.soil, ("liquid", "roots", "uptake"), strict=True):
        np.testing.assert_allclose(y, f[key][slot], rtol=0, atol=1e-8)
    # Isolate numerical roundoff of the merged-flux replay from the effect of
    # adding a live network. Near wilting, root normalization amplifies it.
    replay = jax.jit(settle)(soil, net, tr, q)
    np.testing.assert_array_equal(replay.soil.roots > 0, truth.soil.roots > 0)
    np.testing.assert_array_equal(replay.soil.us.sum(-1) > 1e-8, truth.soil.us.sum(-1) > 1e-8)
    np.testing.assert_array_equal(replay.under, truth.under)
    for x, y in ((replay.soil.mc, truth.soil.mc), (replay.soil.us, truth.soil.us), (replay.growth, truth.growth)):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
    entries = jax.tree.map(lambda x, y: jnp.concatenate((x[:, None], y[:, :-1]), axis=1), soil, replay.soil)
    base, context = prepare(p, code, soil, extras)
    correction = jax.vmap(adjust, (None, 1, 1, 1, 1, 1), 1)(p, context, entries, tr, net, potential)
    rng = np.random.default_rng(args.seed + 2)

    def rand(x):
        return rng.normal(size=x.shape)

    tangent, cot = jax.device_put(jax.tree.map(rand, (dynamic, truth)))
    cases = ["soil", "direct", "feedback", "direct_cached", "feedback_cached"]
    if args.reverse_order:
        cases.reverse()
    report = dict(
        command=sys.argv,
        module=jax_orchidee.__file__,
        python=sys.executable,
        platform=platform.platform(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
        script=sha(Path(__file__).read_bytes()),
        jax=jax.__version__,
        numpy=np.__version__,
        frames=meta["recorded"]["frames"]["365"],
        checkpoint=meta["recorded"]["checkpoint"],
        shard=shard["shard_sha256"],
        site=site,
        year=2002,
        days=[i + 1, i + 16],
        cpu=args.cpu,
        seed=args.seed,
        gain=GAIN,
        replay_soil_gaps=[float(abs(x - y).max()) for x, y in zip(replay.soil, truth.soil, strict=True)],
        repeats=args.repeats,
        inner=args.inner,
        results={},
    )
    calls = {m: {} for m in ("forward", "jvp", "reverse")}

    def dot(a, b):
        return sum(float(np.vdot(x, y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))

    products = {}
    for name in cases:
        feedback = name.startswith("feedback")
        fn = runner(teacher, settle, physics=name == "soil", feedback=feedback, cached=name.endswith("_cached"))
        fixed = (p, w, code, potential, q0, base + correction if feedback else base)
        operands = (fixed, dynamic, tangent, cot)
        rec = report["results"][name] = {}
        for mode in calls:
            clock = perf_counter()
            exe = jax.jit(task(fn, mode)).lower(*operands).compile()
            info = rec[mode] = dict(
                compile_s=perf_counter() - clock, temp_bytes=exe.memory_analysis().temp_size_in_bytes
            )
            calls[mode][name] = lambda exe=exe, operands=operands: exe(*operands)
            result = jax.device_get(calls[mode][name]())
            verify(all(np.isfinite(x).all() for x in jax.tree.leaves(result)), (name, mode))
            out = result if mode == "forward" else result[0]
            target = truth if name == "soil" else replay
            gaps = [float(abs(x - y).max()) for x, y in zip(jax.tree.leaves(out), jax.tree.leaves(target), strict=True)]
            info["max_control_gap"] = max(gaps)
            verify(max(gaps) < 1e-10, (name, mode, gaps))
            np.testing.assert_array_equal(out.under, truth.under)
            np.testing.assert_array_equal(out.soil.roots > 0, truth.soil.roots > 0)
            np.testing.assert_array_equal(out.soil.us.sum(-1) > 1e-8, truth.soil.us.sum(-1) > 1e-8)
            info["max_mc_gap"] = float(abs(out.soil.mc - truth.soil.mc).max())
            info["max_root_gap"] = float(abs(out.soil.roots - truth.soil.roots).max())
            if mode != "forward":
                products[name, mode] = result[1]
        lhs = dot(products[name, "jvp"], cot)
        rhs = dot(products[name, "reverse"], tangent)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-8)
        rec.update(adjoint_relative=abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1), inner_product=lhs)
        print(name, "checked", flush=True)

    for mode, group in calls.items():
        if mode != "forward":
            for name in ("direct", "feedback"):
                for x, y in zip(
                    jax.tree.leaves(products[name, mode]),
                    jax.tree.leaves(products[name + "_cached", mode]),
                    strict=True,
                ):
                    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-8)
        for func in group.values():
            jax.block_until_ready(func())
        for name, stats in paired(group, args.repeats, args.inner).items():
            report["results"][name][mode].update(stats)
        print(mode, [(k, round(v[mode]["median_ms"], 3)) for k, v in report["results"].items()], flush=True)
    report.update(wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "archive", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--start-day", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--reverse-order", action="store_true")
    run(parser.parse_args())
