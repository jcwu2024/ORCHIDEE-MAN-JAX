"""Offline test of daily flux interfaces under an early-day demand intervention.

The proposals come from the reference physics. One optional correction also
uses it on provisional states. None of these paths is a deployable surrogate.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

from .daily_decode_probe import split_light
from .delivery_capture import sha, verify
from .interface_resolution import calculate, environment, full_year
from .paired_cost import paired, pin


class Flux(NamedTuple):
    interfaces: object
    runoff: object
    drain: object


class Output(NamedTuple):
    soil: object
    growth: object
    under: object
    runoff: object
    drain: object


def uptake(us, demand):
    import jax.numpy as jnp

    h = us.sum()
    return jnp.where(h > 1e-8, demand * (us / jnp.where(h > 1e-8, h, 1.0)), 0.0)


def encode(w, before, raw, net, sink, runoff, drain):
    """10 effective redistributions including infiltration, before over/under routing."""
    import jax.numpy as jnp

    losses = (raw - before) * w + sink
    return Flux(net - runoff - jnp.cumsum(losses[:-1]), runoff, drain)


def decode(w, before, net, sink, flux):
    import jax.numpy as jnp

    top = net - flux.runoff
    faces = jnp.concatenate([top[None], flux.interfaces, flux.drain[None]])
    return before + (faces[:-1] - faces[1:] - sink) / w


def functions(dz, zz, w):
    import jax
    import jax.numpy as jnp

    from jax_orchidee.sechiba import hydrol as hy

    from .causal_water import column, support

    step = column(dz, zz, with_tile=True)
    one = jnp.ones(1)

    def original(state, xs):
        net, demand = xs
        new, growth, tile, _, _ = step(state, net, demand)
        x = tile.solve
        proposal = encode(
            w,
            state.mc,
            x.mc_after_mcl_update[0],
            net,
            uptake(state.us, demand),
            tile.ru_ns_after_reinf[0],
            x.dr_after_corr[0],
        )
        info = Output(new, growth, x.under_mcr.is_under_mcr[0].astype(jnp.float64), x.ru_ns_final[0], x.dr_ns_final[0])
        return new, (info, proposal)

    def budget(state, xs):
        net, demand, flux = xs
        raw = decode(w, state.mc, net, uptake(state.us, demand), flux)
        # Match causal_water.column. hydrol_soil 6076-6114, 7623-7770, 7935-8026.
        routed = hy.hydrol_route_over_mcs2(
            mc=raw[None],
            mcs=one * hy.USDA_MCS[1],
            dz_mm=dz,
            ru_ns=flux.runoff[None],
            dr_ns=flux.drain[None],
            free_drain_coef=one,
            ok_freeze_cwrr=False,
        )
        outflow = hy.hydrol_correct_negative_runoff(routed.ru_ns, routed.dr_ns)
        corrected = hy.hydrol_soil_smooth_under_mcr(
            mc=routed.mc, mcr=one * hy.USDA_MCR[1], dz_mm=dz, zmaxh_m=2.0, mask_soiltile=one, soil_tile_index=4
        )
        under = corrected.is_under_mcr[0]
        new, growth = support(corrected.mc[0], state.roots, dz, under)
        return new, Output(new, growth, under.astype(jnp.float64), outflow.ru_ns[0], outflow.dr_ns[0])

    def teacher(initial, net, demand):
        return jax.lax.scan(original, initial, (net, demand))[1]

    def settle(initial, net, demand, proposals):
        return jax.lax.scan(budget, initial, (net, demand, proposals))[1]

    def revise(initial, net, demand, provisional):
        # Each step is evaluated at its own provisional ENTRY, never an exit.
        entries = jax.tree.map(lambda x, y: jnp.concatenate([x[None], y[:-1]]), initial, provisional)
        return jax.vmap(original)(entries, (net, demand))[1][1]

    return tuple(jax.vmap(fn) for fn in (teacher, settle, revise))


def benchmark(teacher, settle, initial, net, demand, flux):
    """Time the same outputs. Propagate an oracle flux tangent, then omit it."""
    import jax
    import numpy as np

    batch = jax.device_put(jax.tree.map(lambda x: x[:16], (initial, net, demand, flux)))

    # Isolate the settlement cost. This extra physical solve is preparation,
    # and does not provide a usable derivative for an autonomous network.
    def oracle(state, water, tr):
        return jax.jvp(lambda t: teacher(state, water, t)[1], (tr,), (tr,))

    values, deriv = jax.block_until_ready(jax.jit(oracle)(*batch[:3]))
    for v, x in zip(values, batch[3], strict=True):
        np.testing.assert_allclose(v, x, atol=1e-10, rtol=1e-10)
    args = jax.device_put((1.0, *batch, deriv))

    def ref(scale, state, water, tr, q, dq):
        return teacher(state, water, tr * scale)[0]

    def candidate(scale, state, water, tr, q, dq):
        return settle(state, water, tr * scale, jax.tree.map(lambda x, d: x + (scale - 1.0) * d, q, dq))

    def directional(fn):
        def diff(scale, *data):
            return jax.jvp(lambda s: fn(s, *data), (scale,), (1.0,))

        return diff

    timing = {}
    for mode, transform in (("forward", lambda f: f), ("jvp", directional)):
        calls, stats = {}, {}
        for name, func in (("soil", ref), ("settle", candidate)):
            tick = time.perf_counter()
            exe = jax.jit(transform(func)).lower(*args).compile()
            stats[name] = dict(
                compile_s=time.perf_counter() - tick, temp_bytes=exe.memory_analysis().temp_size_in_bytes
            )
            calls[name] = lambda exe=exe: exe(*args)
            out = jax.device_get(calls[name]())
            verify(all(np.isfinite(x).all() for x in jax.tree.leaves(out)), name)
            if mode == "jvp":
                tangent = out[1].soil.us.sum(-1)
                stats[name]["supply_tangent_norm"] = float(np.linalg.norm(tangent))
                if name == "soil":
                    reference_tangent = tangent
                else:
                    import jax.numpy as jnp

                    omitted = jax.device_get(exe(*args[:-1], jax.tree.map(jnp.zeros_like, deriv)))[1].soil.us.sum(-1)
                    verify(np.isfinite(omitted).all(), "fixed tangent")
                    for label, t in (("oracle", tangent), ("fixed", omitted)):
                        stats[name][label + "_supply_relative_l2"] = float(
                            np.linalg.norm(t - reference_tangent) / np.linalg.norm(reference_tangent)
                        )
                        stats[name][label + "_supply_peak_abs"] = float(abs(t - reference_tangent).max())
                out = out[0]
            if name == "soil":
                target = out
            else:
                np.testing.assert_allclose(out.soil.us, target.soil.us, atol=1e-8, rtol=0)
            jax.block_until_ready(calls[name]())
        timing[mode] = paired(calls, 9, 4)
        for name, meta in stats.items():
            timing[mode][name].update(meta)
    return timing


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

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    f, meta = full_year(args.root / "outputs/research/monthly_coarse_graining/threshold_20261218")
    site, shard, contract, z, _ = archived_year(args.root, args.archive, 1, 2002)
    verify(site == SITE, site)

    def field(key):
        (entry,) = [v for v in contract["static_conditions"]["landpoint_static_leaves"] if v["name"] == key]
        return z["landpoint_static"][entry["start"] : entry["stop"]]

    verify(field("njsc").item() == 2 and field("hydrol_reinf_slope").item() == 0, "tile")
    dz, zz = field("hydrol_dz_mm"), field("hydrol_zz_mm")
    w = weights(dz)
    initial = Soil(*(f[k][:-1, -1] for k in ("liquid", "roots", "uptake")))
    data = {k: v[1:] for k, v in f.items()}
    net = data["ground"] - data["bare"]
    early, late = split_light(data["swdown"])
    env = environment(data)
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    c3 = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    funcs = functions(dz, zz, w)
    teacher, settle, revise = map(jax.jit, funcs)
    rows = []
    stats = []
    gaps = {}
    for pct in (100, 90, 110):
        demand = data["transpir"] * np.where(early, pct / 100, 1.0)
        inputs = (initial, net, demand)
        truth, flux = jax.device_get(teacher(*inputs))
        if pct == 100:
            base = flux
            for name, arr in (
                ("liquid", truth.soil.mc),
                ("roots", truth.soil.roots),
                ("uptake", truth.soil.us),
                ("vegstress", truth.growth),
            ):
                gaps[name] = float(abs(arr - data[name]).max())
            np.testing.assert_array_equal(truth.soil.roots > 0, data["roots"] > 0)
            verify(max(gaps.values()) < 1e-8, gaps)
            print("control", gaps, flush=True)

        def evaluate(name, out):
            h = np.column_stack([initial.us.sum(-1), out.soil.us.sum(-1)[:, :-1]])
            sink = np.where(h > 1e-8, demand, 0.0)
            water = (out.soil.mc - initial.mc[:, None]) @ w
            balance = np.diff(water, axis=1, prepend=0.0) - net + sink + out.drain + out.runoff
            verify(np.isfinite(balance).all(), "balance")
            np.testing.assert_allclose(balance, 0.0, atol=1e-8, rtol=0)
            gpp = calculate(c3, dict(env, humrel=h), template)
            if name == "teacher":
                return h, water, gpp
            dh = abs(h - ref_h)
            gates = (h > 1e-8) != (ref_h > 1e-8)
            mismatch = (out.soil.roots > 0) != (truth.soil.roots > 0)
            error = ((gpp - ref_gpp) * late).sum(1)
            end_error = water[:, -1] - ref_water[:, -1]
            outside = np.arange(len(net)) != 5
            stats.append(
                dict(
                    pct=pct,
                    path=name,
                    peak_mc_error=float(abs(out.soil.mc - truth.soil.mc).max()),
                    max_h_error=float(dh.max()),
                    all_gate_steps=int(gates.sum()),
                    late_gate_steps=int((gates & late).sum()),
                    wrong_root_days=int(mismatch[:, -1].any(-1).sum()),
                    under_mismatch=int((out.under != truth.under).sum()),
                    max_water_error_mm=float(abs(end_error).max()),
                    balance_max_mm=float(abs(balance).max()),
                    daily_balance_max_mm=float(abs(balance.sum(1)).max()),
                    late_gpp_abs=float(abs(error).sum()),
                    late_gpp_abs_ex_jan07=float(abs(error[outside]).sum()),
                    jan07_signed=float(error[5]),
                    late_ref=float((ref_gpp * late).sum()),
                    late_estimate=float((gpp * late).sum()),
                )
            )
            print(name, pct, stats[-1], flush=True)
            for i in range(len(net)):
                rows.append(
                    dict(
                        pct=pct,
                        path=name,
                        day=i + 2,
                        late_gpp=float(gpp[i, late[i]].sum()),
                        late_error=error[i],
                        end_water_error=end_error[i],
                        end_mask_wrong=int(mismatch[i, -1].any()),
                        late_flips=int((gates[i] & late[i]).sum()),
                        balance_mm=balance[i].sum(),
                    )
                )
            if name == "matched":
                np.testing.assert_allclose(out.soil.mc, truth.soil.mc, atol=1e-8, rtol=0)
                np.testing.assert_array_equal(mismatch, False)
                np.testing.assert_array_equal(gates, False)
                np.testing.assert_array_equal(out.under, truth.under)
                np.testing.assert_allclose(gpp, ref_gpp, atol=1e-8, rtol=0)

        ref_h, ref_water, ref_gpp = evaluate("teacher", truth)
        if pct == 100:
            gaps["gpp"] = float(abs(ref_gpp - data["gpp"]).max())
            np.testing.assert_allclose(ref_gpp, data["gpp"], atol=1e-10, rtol=0)
        evaluate("matched", jax.device_get(settle(*inputs, flux)))
        if pct == 100:
            # A zero-change control checks the correction time shift.
            corrected = revise(*inputs, truth.soil)
            for a, b in zip(corrected, flux, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)
        else:
            frozen = jax.device_get(settle(*inputs, base))
            evaluate("fixed", frozen)
            corrected = revise(*inputs, frozen.soil)
            evaluate("once", jax.device_get(settle(*inputs, corrected)))

    timing = benchmark(*funcs[:2], initial, net, data["transpir"], base)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "daily.csv", rows)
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
        site=site,
        year=2002,
        days=[2, 365],
        gaps=gaps,
        results=stats,
        timing=timing,
        csv=sha((args.output / "daily.csv").read_bytes()),
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time(),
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
