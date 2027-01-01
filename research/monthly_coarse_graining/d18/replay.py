"""Replay the *attempt* before publication. No checkpoint writer or fit loop is called."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from .. import forge_bench
from ..d17 import checkpoint, engine, network, objective, plan, route, source, workflow
from ..d17.split import require, sha
from . import frozen, gradient

BAD = "blocked-12-0074-1798797463374924741.json"


def restore():
    binding, norm = frozen.settings()
    log = json.loads(frozen.read(BAD).read_bytes())
    frozen.read("head.json")
    frozen.read("slot-1.npz")
    p = network.initialize(engine.SEED)
    vector, unpack = ravel_pytree(p)
    decay = ravel_pytree(jax.tree.map(lambda a: np.full_like(a, engine.DECAY if a.ndim == 2 else 0.0), p))[0]
    state, schedule, rows, meta = checkpoint.restore(
        frozen.FIT, binding, engine.TrainState(vector, vector, vector, jnp.int64(0))
    )
    blocks = plan.order(binding["keys"], 32, 11)
    require(
        meta["cursor"] == len(rows) == log["cursor"] == 74
        and log["epoch"] == schedule["epoch"] == 11
        and meta["sha256"] == frozen.PIN["slot-1.npz"]
        and log["binding"] == sha(route.encode(binding))
        and int(state.step) == log["previous_step"] == 1922
        and not meta["final"],
        "wrong slot",
    )
    expected = log["attempt"]["rejected"]
    keys = blocks[74]
    require(
        len(keys) == 32
        and list(map(list, keys)) == log["keys"] == log["attempt"]["supported"]
        and plan.rate(schedule, len(blocks), sum(r["accepted"] for r in rows)) == expected["lr"] == 0.00015
        and not expected["accepted"]
        and expected["gradient"] is None
        and all(expected["member_ok"]),
        "not the frozen failure",
    )
    return state, jax.device_put(norm), unpack, decay, keys, log["attempt"]


def adam(state, clipped, lr, decay):
    # Equations and mask of r15. Counterfactuals never leave this computation as weights.
    step = state.step + 1
    m = 0.9 * state.first + 0.1 * clipped
    v = 0.999 * state.second + 0.001 * jnp.square(clipped)
    estimate = (m / (1 - 0.9**step)) / (jnp.sqrt(v / (1 - 0.999**step)) + 1e-8)
    delta = -lr * (estimate + decay * state.weights)
    return engine.TrainState(state.weights + delta, m, v, step), delta


def scaled_clip(g):
    # Preserve exact r15 operations in the ordinary range. Refuse non-finite components.
    maximum = jnp.max(jnp.abs(g))
    native = jnp.linalg.norm(g)
    u = g / jnp.where(maximum > 0, maximum, 1.0)
    length = jnp.linalg.norm(u)
    unit = u / jnp.where(length > 0, length, 1.0)
    robust = jnp.where(jnp.isfinite(native), g / jnp.maximum(1.0, native), unit)
    return robust, maximum * length


def step_report(state, g, lr, decay):
    native = jnp.linalg.norm(g)
    old = g / jnp.maximum(native, 1.0)
    scaled, norm = scaled_clip(g)

    def one(x):
        proposal, delta = adam(state, x, lr, decay)
        return dict(
            finite=engine.finite((proposal, delta, x)),
            clip=jnp.linalg.norm(x),
            changed=jnp.any(proposal.weights != state.weights),
            step_l2=jnp.linalg.norm(delta),
        )

    return dict(
        native=native,
        scaled=norm,
        raw_finite=jnp.isfinite(g).all(),
        old=one(old),
        stable=one(scaled),
        difference=jnp.linalg.norm(scaled - old),
    ), scaled


def raw(unpack, decay, state, norm, batch, mask, lr, weights):
    def loss(vector, mc):
        x = batch.initial
        x = x._replace(boundary=x.boundary._replace(mc=mc))
        return objective.objective(unpack(vector), norm, batch._replace(initial=x), mask, weights, replay="nested")

    (value, (err, terms, aux)), (g, d0) = jax.value_and_grad(loss, (0, 1), has_aux=True)(
        state.weights, batch.initial.boundary.mc
    )
    end, stocks, truth, budget, events = aux
    result, clipped = step_report(state, g, lr, decay)
    member = (
        jax.vmap(engine.finite)((end, terms, stocks, truth, budget, d0))
        & (budget.max(1) < 1e-8)
        & (end.clock == batch.days.end_clock[:, -1])
    )
    diag = dict(
        components=terms,
        loss=value,
        ledger=budget,
        clock=end.clock,
        prediction=stocks,
        reference=truth,
        events=events,
        member_ok=member,
        initial_gradient=jnp.linalg.norm(d0, axis=1),
        optimizer=result,
    )
    return err, diag, g, d0, clipped


def host(x):
    return jax.tree.map(lambda v: engine.safe(np.asarray(v).tolist()), x)


def reference_checks(actual, archived, ix):
    fields = ("prediction", "components", "reference", "ledger")
    match = {k: float(np.max(np.abs(actual[k] - np.asarray(archived[k])[ix]))) for k in fields}
    for k in ("clock", "events", "member_ok"):
        match[k] = bool(np.array_equal(actual[k], np.asarray(archived[k])[ix]))
    return match


def main(mode, dest):
    require(mode in ("replay", "replay-small"), "replay mode")
    t = time.perf_counter()
    state, norm, unpack, decay, keys, original = restore()
    historic = original["rejected"]
    small = mode.endswith("small")
    ix = [0, 16] if small else list(range(32))
    selected = [keys[i] for i in ix]
    db = source.Source("train", readers=2)
    examples, row = workflow.read_batch(db, selected)
    require(
        row["supported"] == list(map(list, selected)) and row["teacher"] == [original["teacher"][i] for i in ix],
        "different supervision",
    )
    batch, mask = jax.block_until_ready(jax.device_put(engine.packed(examples, len(selected))))
    del examples
    lr = jnp.asarray(historic["lr"], jnp.float64)
    weights = jnp.asarray(objective.WEIGHTS, jnp.float64)
    fn = jax.jit(lambda s, n, x, v, r, w: raw(unpack, decay, s, n, x, v, r, w))
    args = (state, norm, batch, mask, lr, weights)
    exe, build = forge_bench.build(fn, args)
    print("replay ready", len(selected), build, flush=True)

    def evaluate(valid, name):
        tick = time.perf_counter()
        err, diag, g, d0, clipped = jax.device_get(
            jax.block_until_ready(exe(state, norm, batch, jax.device_put(valid), lr, weights))
        )
        seconds = time.perf_counter() - tick
        errors = [jax.tree.map(lambda x: x[i], err).get() for i in range(len(selected))]
        check = reference_checks(diag, historic, ix)
        d = [gradient.describe(x) for x in d0]
        info = gradient.describe(g)
        if np.isfinite(g).all():
            np.testing.assert_allclose(gradient.clip(g), clipped, atol=2e-14, rtol=2e-11)
        body = dict(
            keys=selected,
            objective_members=np.flatnonzero(valid).tolist(),
            size=len(selected),
            results=host(diag),
            errors=errors,
            archive=check,
            g=info,
            d0=d,
            clipped=gradient.describe(clipped),
            seconds=seconds,
            updates=0,
            source=frozen.PIN["slot-1.npz"],
            step=1922,
            build=build,
            read_s=row["read_s"],
            elapsed=time.perf_counter() - t,
        )
        route.write(dest / (name + ".json"), route.encode(body))
        print(name, info, body["results"]["optimizer"], check, errors, flush=True)
        return body, g

    full, g = evaluate(np.ones(len(selected), bool), "raw")
    if not small and not any(full["errors"]) and full["g"]["finite"] == full["g"]["n"]:
        # Counterfactual VJPs only. Every lane executes with its authentic inputs.
        # Select by measured d0, then test weight contributions explicitly, including the complement.
        i = max(range(len(selected)), key=lambda j: full["d0"][j]["largest_finite"] or 0.0)
        selector = np.arange(len(selected)) == i
        peak, g1 = evaluate(selector, "peak")
        rest, g2 = evaluate(~selector, "complement")
        pred = g1 / len(selected) + (1.0 - 1.0 / len(selected)) * g2
        comparison = dict(
            pivot=selected[i],
            lane=i,
            full_vs_reconstructed=gradient.compare(g, pred),
            full_vs_one=gradient.compare(g, g1 / len(selected)),
            others=gradient.describe(g2),
            full_vs_others=gradient.compare(g, g2),
            count=len(selected),
            updates=0,
        )
        route.write(dest / "attribution.json", route.encode(comparison))
        print("attribution", comparison, flush=True)
    frozen.read("slot-1.npz")
    frozen.read("head.json")
    require(
        not any(full["errors"]) and full["archive"]["clock"] and full["archive"]["reference"] < 1e-9,
        "unmatched forward identity",
    )
    if not small:
        require(
            full["archive"]["prediction"] < 1e-6
            and full["archive"]["events"]
            and abs(full["results"]["loss"] - historic["loss"]) < 1e-8,
            "archived blocked attempt not reproduced",
        )
