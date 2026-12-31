"""D17 train-only loss-scale evidence. No optimization, checkpoint, validation or fit directory."""

import argparse
import os
import resource
import socket
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from .. import carbon_pilot
from ..d16.epoch import state_id
from ..d16.windows import OutsideDomain
from . import device, engine, model, network, objective, plan, route, source, speed, split
from . import loss_stats as ls
from .split import require, sha

WIDTH = 4  # forward only; no change to training batch size


def pair(p, norm, scales, site, initial, params, seed, days, target):
    """One physical trajectory drives both sets of losses. Reuse the public robust penalty."""
    model.check_start(site, initial, params)
    checkify.check((initial.clock % 87600 == 0) & (initial.clock + 87600 == days.end_clock[-1]), "comparison clock")

    def errors(deltas, offset):
        def one(scale):
            return jnp.stack([objective.penalty(x, scale[i + offset]) for i, x in enumerate(deltas)])

        return jax.vmap(one)(scales)

    def day(state, inputs):
        weather, y = inputs
        after, rec, x = model.advance(p, norm, site, state, params, seed, weather)
        b = x.end
        h = x.fields
        guess = (
            b.mc,
            b.ptn,
            b.roots,
            b.us,
            b.store,
            b.snow,
            h.humrel,
            h.qsurf,
            h.shumdiag,
            h.stempdiag,
            x.surface,
            h.growth,
            *(x.flux[:, i] for i in range(3)),
            *x.routes,
            *(rec.obs[i] for i in (0, 1, 4, 5)),
        )
        deltas = tuple(a - t for a, t in zip(guess, ls.fields(y), strict=True))
        metrics = errors(deltas, 0)
        reference = objective.daily(x, rec.obs, y)
        return after, (metrics, reference, rec.obs[2:4], rec.balance)

    def year(state, inputs):
        met, labels = inputs
        encoded = network.atmosphere(p, norm, met)
        state, (items, control, obs, ledger) = jax.lax.scan(day, state, (encoded, labels))
        return state, (items.mean(0), control.mean(0), obs[-1], ledger.max(0))

    blocks = jax.tree.map(lambda a: a.reshape(5, 365, *a.shape[1:]), (days, target))
    end, (steps, check, stocks, ledger) = jax.lax.scan(year, initial, blocks)
    start = carbon_pilot.biomass(initial.plant.carbon)
    truth = target.obs[364::365, 2:4]
    growth = jnp.diff(jnp.vstack((start, stocks)), axis=0)
    expected = jnp.diff(jnp.vstack((start, truth)), axis=0)
    yearly = errors(tuple((stocks - truth).T) + tuple((growth - expected).T), 21)
    values = jnp.concatenate((steps.mean(0), yearly), axis=1)
    groups = jnp.stack([values[:, a:b].mean(1) for a, b in ls.SLICES], axis=1)
    old = jnp.concatenate(
        (
            check.mean(0),
            jnp.stack(
                (objective.penalty(stocks - truth, (15.0, 7.5)), objective.penalty(growth - expected, (3.0, 1.5)))
            ),
        )
    )
    checkify.check(jnp.all(jnp.isfinite(values)) & (end.clock == days.end_clock[-1]), "invalid paired result")
    checkify.check(jnp.max(ledger) < 1e-8, "budget")
    return values, groups, old, start, stocks, truth, ledger.max(0), end.clock


def reference(trial):
    data = {}
    for row in trial["rows"]:
        require(row["attempted"] == row["updated"] and row["accepted"], "panel dropped a window")
        for i, key in enumerate(row["attempted"]):
            data[tuple(key)] = {k: row[k][i] for k in ("prediction", "reference", "components", "teacher", "clock")}
    return data


def forward(db, keys, stats, trial):
    original = reference(trial)
    pilot, norm = device.control()
    init = engine.Engine(norm, WIDTH)
    identity = state_id(init.initial)
    require(
        identity == trial["initial"] == pilot["initial"] and trial["stats"] == pilot["binding"]["stats"],
        "weights or inputs",
    )
    scales = np.array([ls.FIXED, [r["B"] for r in stats["items"]]])
    require(np.isfinite(scales).all() and np.min(scales) > 0, "scales")
    func = jax.jit(jax.vmap(checkify.checkify(pair), in_axes=(None, None, None, 0, 0, 0, 0, 0, 0)))
    p = init.unpack(init.initial.weights)
    rows = []
    times = []
    for off in range(0, len(keys), WIDTH):
        t = perf_counter()
        pack = []
        real = []
        for k in keys[off : off + WIDTH]:
            try:
                sample, info = db.sample(*k)
            except OutsideDomain as exc:
                rows.append(dict(key=k, failed=str(exc), category="unsupported"))
                continue
            require(info["receipt"] == original[k]["teacher"]["receipt"], "teacher receipt")
            pack.append(sample)
            real.append(k)
        if not real:
            continue
        batch, _ = engine.packed(pack, WIDTH)
        ready = perf_counter()
        err, data = jax.device_get(jax.block_until_ready(func(p, init.norm, jnp.asarray(scales), *batch)))
        done = perf_counter()
        times.append(dict(read=ready - t, forward=done - ready))
        for i, k in enumerate(real):
            failure = jax.tree.map(lambda x: x[i], err).get()
            if failure:
                rows.append(dict(key=k, failed=failure, category="prediction"))
                continue
            values, groups, old, start, stocks, truth, ledger, clock = [v[i] for v in data]
            ref = original[k]
            require(int(clock) == ref["clock"], "comparison clock")
            np.testing.assert_array_equal(truth, ref["reference"])
            np.testing.assert_allclose(start, ls.biomass(pack[i].initial.column.plant.carbon), rtol=1e-13, atol=1e-10)
            np.testing.assert_allclose(groups[0], old, rtol=1e-12, atol=1e-12)
            # Independent scalar evaluation of all four biomass losses, including the first year.
            delta = ls.years(start, stocks) - ls.years(start, truth)
            z = delta[None, :, :] / scales[:, None, -4:]
            np.testing.assert_allclose(
                (z * z / (1 + np.sqrt(1 + z * z))).mean(1), values[:, -4:], rtol=1e-11, atol=1e-12
            )
            rows.append(
                dict(
                    key=k,
                    values=values.tolist(),
                    groups=groups.tolist(),
                    stock=stocks.tolist(),
                    truth=truth.tolist(),
                    origin=start.tolist(),
                    balance=ledger.tolist(),
                    clock=int(clock),
                    delta_A=speed.maximum(groups[0], ref["components"]),
                    delta_stock=speed.maximum(stocks, ref["prediction"]),
                    public_delta=speed.maximum(groups[0], old),
                )
            )
        print("forward only", off, len(real), times[-1], flush=True)
    require(identity == state_id(init.initial) and int(init.initial.step) == 0, "immutable parameters")
    return dict(rows=rows, times=times, input_stats=trial["stats"], initial=identity, updates=0)


def compare(rows, keys):
    require(sorted(tuple(r["key"]) for r in rows) == sorted(keys) and len(set(keys)) == len(keys), "paired set")
    by_key = {tuple(r["key"]): r for r in rows}
    good = [by_key[k] for k in keys if "failed" not in by_key[k]]
    require(good, "no predictions")
    groups = np.array([r["groups"] for r in good])
    items = np.array([r["values"] for r in good])
    np.testing.assert_allclose(
        groups, np.stack([items[:, :, a:b].mean(2) for a, b in ls.SLICES], axis=-1), rtol=1e-12, atol=1e-14
    )
    losses = groups.mean(0)
    out = dict(
        requested=len(keys),
        effective=len(good),
        sites=len({r["key"][0] for r in good}),
        failures=[r for r in rows if "failed" in r],
        vs_r12_A=max(x["delta_A"] for x in good),
        vs_r12_stock=max(x["delta_stock"] for x in good),
        public_A=max(x["public_delta"] for x in good),
        names=ls.NAMES,
        within_r12_tolerance=sum(max(x["delta_A"], x["delta_stock"]) <= speed.TOL for x in good),
    )
    for i, name in enumerate(("A", "B")):
        out[name] = dict(
            items=items[:, i, :].mean(0).tolist(),
            groups=losses[i].tolist(),
            total=float(losses[i].mean()),
            fractions=(losses[i] / losses[i].sum()).tolist(),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "stats", "merge", "compare", "finish"))
    ap.add_argument("rank", type=int)
    ap.add_argument("label")
    args = ap.parse_args()
    pilot = args.mode == "pilot"
    job = os.environ.get("SLURM_JOB_ID", "")
    if pilot:
        require(
            not job and args.rank == 0 and socket.gethostname().split(".")[0] in [f"ibtest0{i}" for i in range(1, 5)],
            "free CPU test only",
        )
        require(args.label == "loss-mini-" + Path.cwd().name, "pilot namespace")
    else:
        require(
            job.isdigit() and args.label == "loss-targets-" + job and os.environ.get("SLURM_JOB_PARTITION") == "cnall",
            "requires separately approved CPU allocation",
        )
    root = route.OUT / args.label
    require(root.resolve(strict=True) == root and root.is_dir(), "campaign")
    require(jax.config.jax_enable_x64 and jax.__version__ == "0.4.38" and os.environ["JAX_PLATFORMS"] == "cpu", "stack")
    require(objective.NAMES == ls.NAMES and objective.WEIGHTS == (0.2,) * 5, "groups")
    trial, panel = ls.baseline()
    db = source.Source("train")
    require(db.keys == plan.population() and trial["source"] == source.RELEASE and len(db.keys) == 5350, "source")
    compare_keys = [panel[i] for i in ls.PILOT] if pilot else panel
    candidates = sorted(compare_keys) if pilot else list(db.keys)
    parts = (
        [candidates]
        if pilot
        else [candidates[i * 535 // ls.RANKS * 10 : (i + 1) * 535 // ls.RANKS * 10] for i in range(ls.RANKS)]
    )
    require(0 <= args.rank < len(parts) and sum(parts, []) == candidates, "rank partition")
    binding = dict(
        code=os.environ["ORCHIDEE_BENCH_GIT"],
        trial=ls.TRIAL,
        job=job,
        pilot=pilot,
        config=ls.SIGNATURE,
        route=source.RELEASE,
        split=split.PIN,
        order=sha(route.encode(candidates)),
        input=trial["stats"],
        compare=sha(route.encode(compare_keys)),
        training=False,
        updates=0,
    )
    rank = args.rank
    mode = args.mode
    t = perf_counter()
    if pilot or mode == "stats":
        ls.scan(db, root, parts[rank], rank, binding)
    if pilot or mode == "merge":
        stats = ls.merge(root, binding, parts)
        require(stats["support"] + len(stats["unsupported"]) == len(candidates), "target coverage")
        ls.write_result(root, "targets", stats)
        print("target counts", stats["support"], stats["distinct_stations"], stats["joins"], flush=True)
    if pilot or mode == "compare":
        stats = ls.read_result(root, "targets")
        require(stats["binding"] == binding, "target identity")
        block = compare_keys if pilot else compare_keys[16 * rank : 16 * (rank + 1)]
        measured = forward(db, block, stats, trial)
        ls.write_result(root, f"forward-{rank}", dict(binding=binding, **measured))
    if pilot or mode == "finish":
        rows = []
        for i in range(len(parts)):
            shard = ls.read_result(root, f"forward-{i}")
            require(
                shard["binding"] == binding and shard["initial"] == trial["initial"] and shard["updates"] == 0,
                "immutable start",
            )
            rows.extend(shard["rows"])
        result = compare(rows, compare_keys)
        print("comparison", result, flush=True)
        ls.write_result(root, "comparison", dict(binding=binding, **result))
    print("completed", mode, rank, perf_counter() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == "__main__":
    main()
