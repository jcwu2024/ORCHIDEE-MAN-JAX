"""Frozen-failure control and small D18-C continuous-state pilot. No promotable weights."""

import io
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from .. import carbon_pilot, forge_bench
from ..d16.restart import fingerprint
from ..d17 import engine, objective, route, source, workflow
from ..d17.split import require
from . import frozen, gradient, replay, stability

# Five ordinary slots plus three prior gradient-warning stations. All eight are train-only.
PILOT = (
    "239.0-113.0",
    "229.0-117.0",
    "099.0-087.0",
    "295.0-087.0",
    "303.0-085.0",
    "317.0-083.0",
    "231.0-117.0",
    "119.0-101.0",
)
LR = 2e-5


def stamp(x):
    return fingerprint(jax.device_get(x)._asdict())


def prepare(db, keys, carry=None):
    records, details = workflow.read_batch(db, keys)
    require(details["supported"] == list(map(list, keys)) and not details["unsupported"], "unsupported member")
    tensors, valid = engine.packed(records, len(keys))
    # Save the reference origin *only* to score year 1. The model always receives
    # its own inputs in later blocks, including its own stock and water stores.
    oracle = jax.vmap(carbon_pilot.biomass)(jax.device_put(tensors.initial.plant.carbon))
    if carry is not None:
        np.testing.assert_array_equal(carry.clock, tensors.initial.clock)
        tensors = tensors._replace(initial=carry)
    return (*jax.block_until_ready(jax.device_put((tensors, valid, oracle))), details)


def compile_step(unpack, decay, state, norm, data, track):
    def step(s, n, x, mask, lr, weights, origin, cut):
        return stability.differentiate(unpack, decay, s, n, x, mask, lr, weights, origin, cut, instrument=track)

    x, mask, origin = data[:3]
    args = (state, norm, x, mask, jnp.float64(LR), jnp.asarray(objective.WEIGHTS), origin, jnp.array(True))
    exe, build = forge_bench.build(jax.jit(step), args)
    print("compiled candidate", build, flush=True)
    return exe, build


def trace(dest, name, taps):
    # Daily maxima per field retain the time course; mixed field units are not normalized.
    water, plant = taps
    daily = {}
    for kind, group in (("water", water._asdict()), ("plant", plant)):
        for k, row in group.items():
            a = np.asarray(row)
            daily[kind + "." + k] = np.max(np.abs(a.reshape(*a.shape[:2], -1)), axis=-1)
    out = io.BytesIO()
    np.savez_compressed(out, **daily)
    path = name + "-inlet.npz"
    return dict(path=path, sha256=route.write(dest / path, out.getvalue()))


def step(exe, state, norm, keys, data, lr, cut, dest, name, archived=None):
    batch, mask, reference, details = data
    t = time.perf_counter()
    err, metrics, g, d0, clipped, next_state, end, taps = jax.block_until_ready(
        exe(state, norm, batch, mask, jnp.float64(lr), jnp.asarray(objective.WEIGHTS), reference, jnp.array(cut))
    )
    seconds = time.perf_counter() - t
    err, metrics, g, d0, clipped = jax.device_get((err, metrics, g, d0, clipped))
    errors = [jax.tree.map(lambda x: x[i], err).get() for i in range(len(keys))]
    if np.isfinite(g).all():
        np.testing.assert_allclose(clipped, gradient.clip(g), atol=2e-14, rtol=2e-11)
    r = dict(
        keys=keys,
        seconds=seconds,
        lr=lr,
        cut=cut,
        report=replay.host(metrics),
        errors=errors,
        trace=trace(dest, name, jax.device_get(taps)) if taps is not None else None,
        g=gradient.describe(g),
        d0=[gradient.describe(x) for x in d0],
        read_s=details["read_s"],
        receipts=[x["receipt"] for x in details["teacher"]],
        clip=gradient.describe(clipped),
        teacher_start=np.asarray(reference).tolist(),
        model_start=np.asarray(jax.vmap(carbon_pilot.biomass)(batch.initial.plant.carbon)).tolist(),
        candidate_valid=bool(metrics["valid"]) and not any(errors),
    )
    if archived is not None:
        r["archive"] = replay.reference_checks(metrics, *archived)
    route.write(dest / (name + ".json"), route.encode(r))
    print(
        name,
        "g",
        r["g"]["norm"],
        "finite",
        r["g"]["finite"],
        "loss",
        r["report"]["loss"],
        "archive",
        r.get("archive"),
        "test_valid",
        r["candidate_valid"],
        "seconds",
        seconds,
        flush=True,
    )
    return next_state, end, r


def repair(mode, dest, db, state, norm, unpack, decay, keys, old):
    # Short test uses one ordinary and one sentinel training window. The real
    # repair test must include every member of the original batch, in order.
    track = mode in ("candidate", "trace")
    ix = [0, 16] if track else list(range(32))
    assigned = [keys[i] for i in ix]
    data = prepare(db, assigned)
    require(data[3]["teacher"] == [old["teacher"][i] for i in ix], "batch mismatch")
    exe, build = compile_step(unpack, decay, state, norm, data, track)
    archived = old["rejected"], ix
    rows = {}
    for cut in [False, True] if track else [True]:
        tag = "truncated" if cut else "unchanged"
        _, _, rec = step(exe, state, norm, assigned, data, old["rejected"]["lr"], cut, dest, tag, archived)
        rows[tag] = rec
    test = rows["truncated"]
    verify = dict(
        replay=not track,
        epochs_committed=0,
        adam_before=stamp(state),
        keys=assigned,
        build=build,
        clock=test["archive"]["clock"],
        max_prediction_gap=test["archive"]["prediction"],
    )
    if track:
        for field in ("prediction", "ledger", "components", "clock", "events", "reference"):
            a, b = (np.asarray(x["report"][field]) for x in rows.values())
            verify[field + "_gap"] = float(np.max(abs(a - b)))
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    route.write(dest / "repair.json", route.encode(verify))
    require(
        verify["clock"]
        and test["archive"]["reference"] < 1e-9
        and test["archive"]["events"]
        and test["archive"]["prediction"] < 1e-6,
        "forward drift",
    )
    require(test["candidate_valid"], "candidate still fails on the complete supplied sample")


def autonomous(dest, db, state, norm, unpack, decay, *, short=False):
    # Explicit trial fork. Never use slot-1 or carry a D17 Adam into this stream.
    keys = PILOT[:2] if short else PILOT
    require(len(set(keys)) == len(keys) and set(keys) <= db.stations.keys(), "pilot must be train-only")
    binding, _ = frozen.settings()
    with np.load(frozen.read("epoch-06.npz"), allow_pickle=False) as z:
        require(json.loads(z["record"].tobytes())["binding"] == binding and int(z["step"]) == 1008, "epoch six")
        w = jax.device_put(z["weights"])
    state = engine.TrainState(w, jnp.zeros_like(w), jnp.zeros_like(w), jnp.int64(0))
    carry = None
    previous = None
    audit = []
    start = time.perf_counter()
    for year in route.YEARS[:2] if short else route.YEARS:
        assigned = [(k, year) for k in keys]
        data = prepare(db, assigned, carry)
        if carry is None:
            runner, cost = compile_step(unpack, decay, state, norm, data, False)
            np.testing.assert_array_equal(data[0].initial.clock, 0)
        else:
            np.testing.assert_allclose(
                data[2], np.asarray(previous["report"]["reference"])[:, -1], rtol=1e-12, atol=1e-10
            )
        next_state, end, row = step(runner, state, norm, assigned, data, LR, True, dest, str(year))
        if carry is not None:
            np.testing.assert_allclose(
                row["model_start"], np.asarray(previous["report"]["prediction"])[:, -1], rtol=1e-12, atol=1e-10
            )
        require(row["candidate_valid"] and row["report"]["step"] == len(audit) + 1, "invalid on-policy example")
        require(np.isfinite(row["g"]["norm"]) and row["g"]["norm"] > 0, "unsafe gradient")
        previous = row
        audit.append(
            dict(
                year=year,
                before=stamp(state),
                after=stamp(next_state),
                lr=LR,
                norm=row["g"]["norm"],
                loss=row["report"]["loss"],
                compute=row["seconds"],
                read=row["read_s"],
            )
        )
        state, carry = next_state, end
    np.testing.assert_array_equal(carry.clock, 87600 * len(audit))
    info = dict(
        stations=keys,
        blocks=audit,
        build=cost,
        start=frozen.PIN["epoch-06.npz"],
        adam="fresh",
        total_s=time.perf_counter() - start,
        trial_updates=int(state.step),
        published_weights=0,
        teacher_resets=0,
    )
    route.write(dest / "pilot.json", route.encode(info))


def main(mode, dest):
    require(mode in ("candidate", "candidate-roll", "trace", "repair", "pilot"), "incorrect stage")
    state, norm, unpack, decay, keys, old = replay.restore()
    db = source.Source("train", readers=2)
    if mode in ("pilot", "candidate-roll"):
        autonomous(dest, db, state, norm, unpack, decay, short=mode == "candidate-roll")
    else:
        repair(mode, dest, db, state, norm, unpack, decay, keys, old)
    frozen.read("head.json")
    frozen.read("slot-1.npz")
