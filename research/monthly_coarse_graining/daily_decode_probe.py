"""Conditional daily water trajectories, root readout and early demand interventions.

All days restart from delivery records. No decoder, fitting or autonomous rollout.
See DAILY_DECODING.md for the physical scope and the distinction between
prescribed transpiration demand and the sink that enters the soil equations.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .interface_resolution import calculate, environment, full_year
from .paired_cost import paired, pin


def root_history(initial, factors):
    """Original positive-support rule on up to 48 rows. Earlier bits win ties."""
    import jax
    import jax.numpy as jnp

    n = factors.shape[0]
    verify(jax.config.x64_enabled and 0 < n <= 48, "one x64 day")
    # At the previous maximum, a positive factor selects a subset. If all
    # are dry the same set stays tied. Lost layers can never catch up.
    bits = (factors > 0).astype(jnp.int64) << jnp.arange(n - 1, -1, -1, dtype=jnp.int64)[:, None]
    scores = jnp.where(initial > 0, jnp.cumsum(bits, axis=0), -1)
    winners = (initial > 0) & (scores == scores.max(axis=1, keepdims=True))
    # Mask on ENTRY, as in support(). Masking this step's exact zero
    # prematurely erases the JAX clip tangent at the wilting boundary.
    entering = jnp.concatenate([(initial > 0)[None, :], winners[:-1]])
    allowed = jnp.where(entering, factors, 0.0)
    total = allowed.sum(axis=1, keepdims=True)
    normalized = allowed / jnp.where(total > 0, total, 1.0)
    # An empty intersection copies the previous numerical weights too.
    index = jnp.where(total[:, 0] > 0, jnp.arange(1, n + 1), 0)
    return jnp.concatenate([initial[None, :], normalized])[jax.lax.cummax(index, axis=0)]


def bulk_readout(dz):
    """Batched counterpart of causal_water.support, hydrol_soil 6473-6521, 6571-6727."""
    import jax
    import jax.numpy as jnp

    from jax_orchidee.sechiba import hydrol as hy

    from .causal_water import Soil

    def one(scale, initial, mc, flags, direction):
        mc = mc + (scale - 1.0) * direction
        sm = hy.hydrol_layer_moisture_content(mc, dz)
        wilt = hy.hydrol_layer_moisture_content(jnp.full_like(mc[0], hy.USDA_MCW[1]), dz)
        full = hy.hydrol_layer_moisture_content(jnp.full_like(mc[0], hy.USDA_MCF[1]), dz)
        span = full - wilt
        factors = jnp.clip((sm - wilt) / (hy.USDA_PCENT[1] * span) * span / span, 0, 1).at[:, 0].set(0.0)
        roots = root_history(initial, factors)
        us = jnp.where(flags.astype(bool).reshape(-1, 1), 0.0, factors * roots)
        growth = (jnp.clip((sm - wilt) * span / span**2, 0, 1) * roots).sum(axis=-1)
        return Soil(mc, roots, us), growth, flags

    return jax.vmap(one, (None, 0, 0, 0, 0))


def split_light(swdown):
    """Split a single daylight interval by step count. Odd middle step goes to late."""
    import numpy as np

    lit = swdown > 1e-8
    n = lit.sum(1, keepdims=True)
    verify((n >= 2).all() and (np.diff(lit, axis=1).sum(1) + lit[:, 0] + lit[:, -1] == 2).all(), "daylight")
    early = lit & (2 * np.cumsum(lit, axis=1) <= n)
    return early, lit & ~early


def replay(dz, zz):
    import jax
    import jax.numpy as jnp

    from .causal_water import column

    step = column(dz, zz, with_tile=True)

    def advance(state, inputs):
        new, growth, tile, _, _ = step(state, *inputs)
        x = tile.solve
        row = new, growth, x.under_mcr.is_under_mcr[0].astype(jnp.float64), x.dr_ns_final[0], x.ru_ns_final[0]
        return new, row

    def one(soil, net, demand):
        return jax.lax.scan(advance, soil, (net, demand))[1]

    return jax.jit(jax.vmap(one))


def compare(dz, zz, soil, new, flags):
    """Conditional readout given the same trajectories and a common moisture tangent."""
    import jax
    import numpy as np

    from .interface_water_cost import paths

    scan, bulk = paths(dz, zz)[1], bulk_readout(dz)
    # Fixed local direction in water content. The discrete dry flags stay fixed.
    direction = np.random.default_rng(20261218).normal(size=new.mc.shape)
    inputs = (soil.roots, new.mc, flags, direction)
    cases = {}
    errors = {}

    def with_jvp(fn):
        def tangent(scale, *args):
            return jax.jvp(lambda x: fn(x, *args), (scale,), (1.0,))

        return tangent

    for mode, transform in (("forward", lambda f: f), ("jvp", with_jvp)):
        calls = {}
        meta = {}
        for name, fun in (("scan", scan), ("bulk", bulk)):
            impl = jax.jit(transform(fun))
            samples = []
            for i in range(0, len(new.mc), 16):
                idx = np.minimum(i + np.arange(16), len(new.mc) - 1)
                data = jax.device_put((1.0, *(x[idx] for x in inputs)))
                if i == 0:
                    exe = impl.lower(*data).compile()
                    calls[name] = lambda exe=exe, data=data: exe(*data)
                    meta[name] = exe.memory_analysis().temp_size_in_bytes
                samples.append(jax.device_get(exe(*data)))
            result = jax.tree.map(lambda *a: np.concatenate(a)[: len(new.mc)], *samples)
            if name == "scan":
                reference = result
                continue
            gap = []
            for x, y in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
                verify(np.isfinite(x).all(), "readout")
                np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-10)
                gap.append(float(abs(x - y).max()))
            state, _, _ = result if mode == "forward" else result[0]
            np.testing.assert_array_equal(state.roots > 0, new.roots > 0)
            np.testing.assert_allclose(state.us, new.us, atol=1e-10, rtol=0)
            if mode == "jvp":
                verify(abs(result[1][0].us).max() > 0, "zero tangent")
            errors[mode] = gap
        cases[mode] = paired(calls, repeats=9, inner=8)
        for name in calls:
            cases[mode][name]["temp_bytes"] = meta[name]
    return errors, cases


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    import jax_orchidee

    from .audit_v6 import write_csv
    from .canopy_cost import capture, prepare
    from .causal_water import Soil
    from .delivery_feedback import canopy
    from .memory_swap import weights
    from .threshold_capture import SITE
    from .water_interface import archived_year

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu" and proc.cpu_affinity() == [args.cpu], "CPU x64")
    source = args.root / "outputs/research/monthly_coarse_graining/threshold_20261218"
    f, meta = full_year(source)
    site, shard, contract, z, _ = archived_year(args.root, args.archive, 1, 2002)
    verify(site == SITE, site)

    def field(key):
        (e,) = [v for v in contract["static_conditions"]["landpoint_static_leaves"] if v["name"] == key]
        return z["landpoint_static"][e["start"] : e["stop"]]

    verify(field("njsc").item() == 2 and field("hydrol_reinf_slope").item() == 0, "tile")
    dz, zz = field("hydrol_dz_mm"), field("hydrol_zz_mm")
    w = weights(dz)
    soil = Soil(*(f[k][:-1, -1] for k in ("liquid", "roots", "uptake")))
    data = {k: v[1:] for k, v in f.items()}
    net = data["ground"] - data["bare"]
    early, late = split_light(data["swdown"])
    env = environment(data)
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    calc = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    solve = replay(dz, zz)
    gaps, diagnostics, daily, event = {}, {}, [], []
    for pct in (100, 90, 110):
        demand = data["transpir"] * np.where(early, pct / 100, 1.0)
        new, growth, flags, drain, runoff = jax.device_get(solve(soil, net, demand))
        h = np.column_stack([soil.us.sum(-1), new.us.sum(-1)[:, :-1]])
        sink = np.where(h > 1e-8, demand, 0.0)
        storage = (new.mc - soil.mc[:, None]) @ w
        residual = np.diff(storage, axis=1, prepend=0.0) - net + sink + drain + runoff
        np.testing.assert_allclose(residual, 0, atol=1e-9, rtol=0)
        y = calculate(calc, dict(env, humrel=h), template)
        if pct == 100:
            for key, x in (
                ("liquid", new.mc),
                ("uptake", new.us),
                ("roots", new.roots),
                ("vegstress", growth),
                ("humrel", h),
                ("gpp", y),
            ):
                gaps[key] = float(abs(x - data[key]).max())
            print("control", gaps, flush=True)
            verify(max(gaps.values()) < 1e-8, gaps)
            np.testing.assert_array_equal(new.roots > 0, data["roots"] > 0)
            np.testing.assert_array_equal(h > 1e-8, data["humrel"] > 1e-8)
            np.testing.assert_array_equal(y == 0, data["gpp"] == 0)
            np.testing.assert_allclose(sink, demand, atol=1e-10, rtol=0)
            baseline, h0, water0, sink0, root0 = y, h, storage, sink, new.roots
            errors, timing = compare(dz, zz, soil, new, flags)
            print("readout", errors, flush=True)
        before = np.cumsum(early, axis=1) - early == 0
        np.testing.assert_array_equal(h[before], h0[before])
        np.testing.assert_array_equal(y[before], baseline[before])
        delta = ((y - baseline) * late).sum(1)
        dh = (h - h0) * late
        gates = ((h > 1e-8) != (h0 > 1e-8)) & late
        diff_roots = ((new.roots[:, -1] > 0) != (root0[:, -1] > 0)).any(-1)
        stats = dict(
            late_baseline=float((baseline * late).sum()),
            late_gpp_net=float(delta.sum()),
            late_gpp_abs=float(abs(delta).sum()),
            late_gpp_peak_day=int(abs(delta).argmax() + 2) if pct != 100 else None,
            late_gpp_peak=float(delta[abs(delta).argmax()]),
            late_h_peak=float(abs(dh).max()),
            late_gate_flips=int(gates.sum()),
            changed_end_support=int(diff_roots.sum()),
            end_water_peak_mm=float(abs(storage[:, -1] - water0[:, -1]).max()),
            requested_early_change_mm=float(((demand - data["transpir"]) * early).sum()),
            applied_early_change_mm=float(((sink - sink0) * early).sum()),
            late_sink_change_abs_mm=float((abs(sink - sink0) * late).sum()),
            water_residual_peak_mm=float(abs(residual).max()),
            water_residual_day_peak_mm=float(abs(residual.sum(1)).max()),
        )
        diagnostics[pct] = stats
        print(pct, stats, flush=True)
        # Inspect the extreme day, also studied in THRESHOLD.md.
        # Count half hours and soil nodes starting from 1.
        i = 7 - 2
        for t in range(48):
            event.append(
                dict(
                    day=i + 2,
                    step=t + 1,
                    pct=pct,
                    early=int(early[i, t]),
                    late=int(late[i, t]),
                    h_in=h[i, t],
                    demand=demand[i, t],
                    sink=sink[i, t],
                    gpp=y[i, t],
                    end_support=" ".join(map(str, np.flatnonzero(new.roots[i, t] > 0) + 1)),
                    end_h=new.us[i, t].sum(),
                    under=int(flags[i, t]),
                    water_delta_mm=storage[i, t] - water0[i, t],
                )
            )
        for i in range(len(y)):
            daily.append(
                dict(
                    day=i + 2,
                    pct=pct,
                    early_demand=(demand[i] * early[i]).sum(),
                    early_sink=(sink[i] * early[i]).sum(),
                    late_sink=(sink[i] * late[i]).sum(),
                    late_gpp=(y[i] * late[i]).sum(),
                    late_delta=delta[i],
                    late_abs_dh_max=abs(dh[i]).max(),
                    late_gate_flips=gates[i].sum(),
                    end_support_changed=int(diff_roots[i]),
                    end_water_delta_mm=storage[i, -1] - water0[i, -1],
                    residual_mm=residual[i].sum(),
                )
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "daily.csv", daily)
    write_csv(args.output / "jan07.csv", event)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        platform=platform.platform(),
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        script=sha(Path(__file__).read_bytes()),
        frames=meta["recorded"]["frames"]["365"],
        checkpoint=meta["recorded"]["checkpoint"],
        template=template_sha,
        shard=shard["shard_sha256"],
        days=[2, 365],
        site=site,
        year=2002,
        gaps=gaps,
        readout_errors=errors,
        timing=timing,
        diagnostics=diagnostics,
        csv=sha((args.output / "daily.csv").read_bytes()),
        event_csv=sha((args.output / "jan07.csv").read_bytes()),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("ms", {k: {n: t["median_ms"] for n, t in row.items()} for k, row in timing.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "archive", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
