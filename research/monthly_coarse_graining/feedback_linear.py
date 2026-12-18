"""Offline local water-flow Jacobians, evaluated on the control trajectory."""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .daily_decode_probe import split_light
from .delivery_capture import sha, verify
from .interface_resolution import calculate, environment, full_year
from .paired_cost import paired, pin


def pack(flux):
    import numpy as np

    return np.concatenate([flux.interfaces, flux.runoff[..., None], flux.drain[..., None]], axis=-1)


def entry_states(initial, after):
    import jax
    import numpy as np

    return jax.tree.map(lambda a, b: np.concatenate([a[:, None], b[:, :-1]], axis=1), initial, after)


def sinks(us, demand):
    import numpy as np

    h = us.sum(-1, keepdims=True)
    return np.where(h > 1e-8, demand[..., None] * us / np.where(h > 1e-8, h, 1.0), 0.0)


def neighborhood():
    import numpy as np

    return np.array([(i, i + 1) for i in range(10)] + [(0, 0), (10, 10)])


def compress(matrix):
    import numpy as np

    rows = [matrix[..., i, pair, :] for i, pair in enumerate(neighborhood())]
    out = np.stack(rows, axis=-3)
    out[..., 10:, 1, :] = 0.0
    return out


def local_table(teacher, entries, net, demand, flux, mc_eps, sink_eps):
    """One-sided finite difference of 12 actions versus 11 moisture/sink pairs.

    Force a particular nonnegative rootsink by representing its normalized
    components as us and its sum as the total demand. Roots themselves do
    not enter the flux proposal. Only control step entries are sampled.
    """
    import jax
    import numpy as np

    from .causal_water import Soil

    shape = net.shape
    x = np.stack([entries.mc, sinks(entries.us, demand)], -1)
    matrix = np.empty((*shape, 12, 11, 2))
    check = 0.0
    eps = np.tile([mc_eps, sink_eps], 11)
    offsets = np.concatenate([np.zeros((1, 22)), np.diag(eps)], axis=0)
    for a in range(0, shape[0], 16):
        b = min(a + 16, shape[0])
        # Fixed batch size preserves compilation for the final short block.
        ix = np.minimum(a + np.arange(16), shape[0] - 1)
        state = x[ix, :, None] + offsets.reshape(23, 11, 2)
        mc = state[..., 0].reshape(-1, 11)
        u = state[..., 1].reshape(-1, 11)
        tr = u.sum(-1)
        us = u / np.where(tr > 0.0, tr, 1.0)[:, None]
        roots = np.broadcast_to(entries.roots[ix, :, None], state.shape[:-1]).reshape(-1, 11)
        surface = np.broadcast_to(net[ix, :, None], state.shape[:-2]).reshape(-1, 1)
        _, actions = jax.device_get(teacher(Soil(mc, roots, us), surface, tr[:, None]))
        q = pack(actions).reshape(16, 48, 23, 12)
        check = max(check, float(abs(q[:, :, 0] - flux[ix]).max()))
        diff = (q[:, :, 1:] - q[:, :, :1]) / eps[None, None, :, None]
        matrix[a:b] = diff[: b - a].swapaxes(-1, -2).reshape(b - a, 48, 12, 11, 2)
    verify(check < 1e-9 and np.isfinite(matrix).all(), (check, "local table"))
    return x, matrix, check


def inspect_tables(teacher, entries, net, demand, q0, x0, dense, dz, zz, args):
    """Identify the strongest responses on each input axis and compare steps."""
    import jax
    import numpy as np

    from .causal_water import Soil, column

    steps = np.array([args.mc_eps, args.sink_eps])
    _, fine, gap = local_table(teacher, entries, net, demand, q0, *(steps / 10))
    rows = []
    for start, stop in ((0, len(net)), (0, min(16, len(net))), (98, min(99, len(net)))):
        if stop <= start:
            continue
        for axis, var in enumerate(("moisture", "sink")):
            for label, table in (("coarse", dense), ("fine", fine)):
                area = table[start:stop, ..., axis]
                day, tick, face, node = np.unravel_index(abs(area).argmax(), area.shape)
                day += start
                index = (day, tick, face, node, axis)
                rows.append(
                    dict(
                        days=[start + 2, stop + 1],
                        extremum_of=label,
                        day=int(day + 2),
                        step=int(tick + 1),
                        output=f"interface_{face + 1}" if face < 10 else ("runoff" if face == 10 else "drain"),
                        input=var,
                        node=int(node + 1),
                        unit="mm/(m3/m3) per step" if axis == 0 else "mm/mm",
                        input_value=float(x0[day, tick, node, axis]),
                        output_mm=float(q0[day, tick, face]),
                        coarse=float(dense[index]),
                        fine=float(fine[index]),
                        coarse_delta_mm=float(dense[index] * steps[axis]),
                        fine_delta_mm=float(fine[index] * steps[axis] / 10),
                    )
                )
    # Inspect the source table selection and infiltration for the same samples.
    points = {(r["day"], r["step"], r["node"], r["input"]) for r in rows}
    state, roots, water = [], [], []
    for day, tick, node, var in sorted(points):
        x = x0[day - 2, tick - 1]
        axis = 0 if var == "moisture" else 1
        xs = np.repeat(x[None], 3, axis=0)
        xs[1:, node - 1, axis] += steps[axis] * np.array([1.0, 0.1])
        state.extend(xs)
        roots.extend(np.repeat(entries.roots[day - 2, tick - 1][None], 3, axis=0))
        water.extend(np.repeat(net[day - 2, tick - 1], 3))
    state = np.asarray(state)
    sink = state[..., 1]
    tr = sink.sum(-1)
    us = sink / np.where(tr > 0, tr, 1.0)[:, None]
    step = column(dz, zz, with_tile=True)

    def details(soil, water, tr):
        _, _, tile, _, _ = step(soil, water, tr)
        return dict(
            before_bin=tile.coef_before_infilt.bin_i[0],
            after_bin=tile.coef_after_infilt.bin_i[0],
            qinfilt=tile.infilt.qinfilt[0],
            dt_remaining=tile.infilt.dt_remaining[0],
            dr_before=tile.solve.dr_before_corr[0],
            drain=tile.solve.dr_after_corr[0],
        )

    measured = jax.device_get(
        jax.jit(jax.vmap(details))(Soil(state[..., 0], np.asarray(roots), us), np.asarray(water), tr)
    )
    for i, point in enumerate(sorted(points)):
        for row in rows:
            if point == (row["day"], row["step"], row["node"], row["input"]):
                row["source_samples_base_coarse_fine"] = {k: v[3 * i : 3 * i + 3].tolist() for k, v in measured.items()}
    return dict(rows=rows, fine_zero_gap=gap)


def feedback_rollout(settle, sparse):
    import jax
    import jax.numpy as jnp

    from .flux_replay import Flux, uptake

    local = jnp.asarray(neighborhood())

    def day(initial, net, demand, x0, q0, matrix):
        def advance(state, xs):
            water, requested, x, q, jac = xs
            delta = jnp.stack([state.mc, uptake(state.us, requested)], -1) - x
            if sparse:
                correction = (jac * delta[local]).sum((-1, -2))
            else:
                correction = jnp.einsum("ijk,jk->i", jac, delta)
            value = q + correction
            flux = Flux(value[:10], value[10], value[11])
            # Use the existing budget and physical routing on one time row.
            out = settle(
                jax.tree.map(lambda v: v[None], state),
                water.reshape(1, 1),
                requested.reshape(1, 1),
                jax.tree.map(lambda v: v[None, None], flux),
            )
            out = jax.tree.map(lambda v: v[0, 0], out)
            return out.soil, (out, value)

        return jax.lax.scan(advance, initial, (net, demand, x0, q0, matrix))[1]

    return jax.vmap(day)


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
    from .flux_replay import functions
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
    n = args.days
    verify(1 <= n <= 364 and args.mc_eps > 0 and args.sink_eps > 0, "scope and FD increments")
    initial = Soil(*(f[k][:n, -1] for k in ("liquid", "roots", "uptake")))
    data = {k: v[1 : n + 1] for k, v in f.items()}
    net = data["ground"] - data["bare"]
    teacher, settle, revise = map(jax.jit, functions(dz, zz, w))
    control, base = jax.device_get(teacher(initial, net, data["transpir"]))
    gaps = {
        name: float(abs(actual - data[name]).max())
        for name, actual in (
            ("liquid", control.soil.mc),
            ("roots", control.soil.roots),
            ("uptake", control.soil.us),
            ("vegstress", control.growth),
        )
    }
    verify(max(gaps.values()) < 1e-8, gaps)
    np.testing.assert_array_equal(control.soil.roots > 0, data["roots"] > 0)
    tick = time.perf_counter()
    q0 = pack(base)
    x0, dense, check = local_table(
        teacher, entry_states(initial, control.soil), net, data["transpir"], q0, args.mc_eps, args.sink_eps
    )
    if args.inspect_table:
        rec = inspect_tables(
            teacher, entry_states(initial, control.soil), net, data["transpir"], q0, x0, dense, dz, zz, args
        )
        rec.update(
            command=sys.argv,
            cpu_s=time.process_time(),
            wall_s=time.perf_counter() - start,
            frames=meta["recorded"]["frames"]["365"],
            shard=shard["shard_sha256"],
            source=sha(Path(__file__).read_bytes()),
            zero_gap=check,
        )
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "table.json").write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf8")
        print("table CPU s", rec["cpu_s"], flush=True)
        return
    early, late = split_light(data["swdown"])
    env = environment(data)
    frames, _, _, _, template_sha = capture(args.root)
    template = prepare(frames)
    c3 = jax.jit(jax.vmap(canopy, in_axes=(0, None)))
    feedback = {"dense": jax.jit(feedback_rollout(settle, False)), "neighbor": jax.jit(feedback_rollout(settle, True))}
    matrix = {"dense": dense, "neighbor": compress(dense)}
    preparation_s = time.perf_counter() - tick
    print("control", gaps, "FD zero", check, "preparation s", preparation_s, flush=True)
    rows, stats = [], []
    for pct in (100, 90, 110):
        demand = data["transpir"] * np.where(early, pct / 100, 1.0)
        inputs = (initial, net, demand)
        truth, flux = (control, base) if pct == 100 else jax.device_get(teacher(*inputs))

        def evaluate(name, out, values):
            finite = all(np.isfinite(a).all() for a in jax.tree.leaves((out, values)))
            if not finite:
                stats.append(dict(pct=pct, path=name, finite=False))
                print(stats[-1], flush=True)
                return None
            h = np.column_stack([initial.us.sum(-1), out.soil.us.sum(-1)[:, :-1]])
            sink = np.where(h > 1e-8, demand, 0.0)
            water = (out.soil.mc - initial.mc[:, None]) @ w
            balance = np.diff(water, axis=1, prepend=0.0) - net + sink + out.drain + out.runoff
            np.testing.assert_allclose(balance, 0.0, atol=1e-8, rtol=0)
            gpp = calculate(c3, dict(env, humrel=h), template)
            if name == "teacher":
                return h, water, gpp
            gates = (h > 1e-8) != (ref_h > 1e-8)
            mismatch = (out.soil.roots > 0) != (truth.soil.roots > 0)
            error = ((gpp - ref_gpp) * late).sum(1)
            end_error = water[:, -1] - ref_water[:, -1]
            mc_error = abs(out.soil.mc - truth.soil.mc)
            stats.append(
                dict(
                    pct=pct,
                    path=name,
                    finite=True,
                    peak_mc_error=float(mc_error.max()),
                    max_h_error=float(abs(h - ref_h).max()),
                    all_gate_steps=int(gates.sum()),
                    late_gate_steps=int((gates & late).sum()),
                    wrong_root_days=int(mismatch[:, -1].any(-1).sum()),
                    under_mismatch=int((out.under != truth.under).sum()),
                    max_water_error_mm=float(abs(end_error).max()),
                    balance_max_mm=float(abs(balance).max()),
                    daily_balance_max_mm=float(abs(balance.sum(1)).max()),
                    late_gpp_abs=float(abs(error).sum()),
                    late_ref=float((ref_gpp * late).sum()),
                    late_estimate=float((gpp * late).sum()),
                    flux_max_error_mm=float(abs(values - pack(flux)).max()),
                    raw_negative_runoff_steps=int((values[..., 10] < -1e-9).sum()),
                    raw_negative_drain_steps=int((values[..., 11] < -1e-9).sum()),
                )
            )
            print(stats[-1], flush=True)
            for i in range(n):
                rows.append(
                    dict(
                        pct=pct,
                        path=name,
                        day=i + 2,
                        late_gpp=float(gpp[i, late[i]].sum()),
                        late_error=float(error[i]),
                        end_water_error=float(end_error[i]),
                        end_mask_wrong=int(mismatch[i, -1].any()),
                        all_gate_steps=int(gates[i].sum()),
                        late_flips=int((gates[i] & late[i]).sum()),
                        peak_mc_error=float(mc_error[i].max()),
                        balance_mm=float(balance[i].sum()),
                    )
                )
            if pct == 100 or name == "matched":
                np.testing.assert_allclose(out.soil.mc, truth.soil.mc, atol=1e-8, rtol=0)
                np.testing.assert_array_equal(mismatch, False)
                np.testing.assert_array_equal(gates, False)
                np.testing.assert_array_equal(out.under, truth.under)
                np.testing.assert_allclose(gpp, ref_gpp, atol=1e-8, rtol=0)
            return h, water, gpp

        ref_h, ref_water, ref_gpp = evaluate("teacher", truth, pack(flux))
        if pct == 100:
            gaps["gpp"] = float(abs(ref_gpp - data["gpp"]).max())
            np.testing.assert_allclose(ref_gpp, data["gpp"], atol=1e-10, rtol=0)
        evaluate("matched", jax.device_get(settle(*inputs, flux)), pack(flux))
        if pct != 100:
            fixed = jax.device_get(settle(*inputs, base))
            evaluate("fixed", fixed, q0)
            once = jax.device_get(revise(*inputs, fixed.soil))
            evaluate("once", jax.device_get(settle(*inputs, once)), pack(once))
        for name, fn in feedback.items():
            result, values = jax.device_get(fn(*inputs, x0, q0, matrix[name]))
            evaluate(name, result, values)

    # Same forward outputs and 16-day scope. Jacobian preparation is offline.
    m = min(n, 16)
    batch = jax.device_put(jax.tree.map(lambda v: v[:m], (initial, net, data["transpir"], base, x0, q0, matrix)))
    calls = {"soil": lambda: teacher(*batch[:3]), "fixed": lambda: settle(*batch[:4])}
    for name, fn in feedback.items():
        calls[name] = lambda fn=fn, name=name: fn(*batch[:3], *batch[4:6], batch[6][name])
    for call in calls.values():
        jax.block_until_ready(call())
    timing = paired(calls, 7, 4)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "daily.csv", rows)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        platform=platform.platform(),
        module=jax_orchidee.__file__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        physics=subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip(),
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
        days=[2, n + 1],
        mc_eps=args.mc_eps,
        sink_eps=args.sink_eps,
        gaps=gaps,
        local_zero_gap=check,
        preparation_s=preparation_s,
        jac_max_abs=float(abs(dense).max()),
        results=stats,
        timing=timing,
        csv=sha((args.output / "daily.csv").read_bytes()),
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("timing", {k: v["median_ms"] for k, v in timing.items()}, "CPU", report["cpu_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--days", type=int, default=16)
    parser.add_argument("--mc-eps", type=float, default=1e-6)
    parser.add_argument("--sink-eps", type=float, default=1e-5)
    parser.add_argument("--inspect-table", action="store_true", help="only compare coarse and fine table extrema")
    run(parser.parse_args())
