"""One D16 epoch. The sampler, optimizer and resume cursor are shared by pilots and full runs."""

import os
import time
from hashlib import sha256

import jax
import numpy as np
import optax

from .. import forge_bench, forge_pool, forge_steps
from ..delivery_capture import verify
from . import epoch, exchange, model, objective, probe, windows


def finite(tree):
    return all(np.isfinite(a).all() for a in jax.tree.leaves(tree))


class Engine:
    """Compile once per real batch shape. No padding, hidden memory or remainder drop."""

    def __init__(self, reader):
        self.norm = jax.device_put(forge_pool.norm(reader.catalog))
        self.weights = jax.device_put(np.asarray(objective.WEIGHT))
        self.exes = {}
        self.build = {}
        self.optimizer = None
        self.fn = jax.jit(objective.derivatives)
        self.opt = jax.jit(objective.propose)

    def update(self, state, examples, row, proof=None):
        p, adam = state
        n = len(examples)
        start = time.perf_counter()
        batch = forge_steps.stack(*(x._replace(initial=model.begin(x.initial)) for x in examples))
        args = jax.block_until_ready((p, self.norm, jax.device_put(batch), self.weights))
        row["transfer_s"] = time.perf_counter() - start
        if n not in self.exes:
            self.exes[n], self.build[str(n)] = forge_bench.build(self.fn, args)
            print("compiled", n, self.build[str(n)])
        t = time.perf_counter()
        result = jax.block_until_ready(self.exes[n](*args))
        row["backward_and_forward_s"] = time.perf_counter() - t
        t = time.perf_counter()
        loss, grad, mc, (err, terms, aux) = jax.device_get(result)
        end, stocks, truth, ledger, counts = aux
        row["readback_s"] = time.perf_counter() - t
        for i, key in enumerate(row["eligible"]):
            error = jax.tree.map(lambda x: x[i], err).get()
            if (
                error is None
                and finite((terms[i], mc[i], stocks[i], ledger[i], jax.tree.map(lambda x: x[i], end)))
                and np.max(ledger[i]) < 1e-8
                and end.clock[i] == batch.days.end_clock[i, -1]
            ):
                row["valid"].append(key)
            else:
                row["failures"].append([key, error or "nonfinite, closure or clock"])
        if len(row["valid"]) != n:
            return state
        row.update(
            loss=float(loss) if np.isfinite(loss) else None,
            terms=terms.tolist(),
            prediction=stocks.tolist(),
            target=truth.tolist(),
            events=counts.tolist(),
            balances=ledger.tolist(),
            clock=end.clock.tolist(),
        )
        magnitude = float(np.sqrt(sum(np.vdot(g, g) for g in jax.tree.leaves(grad))))
        if not np.isfinite(loss) or not np.isfinite(magnitude):
            row["failures"].append(["batch", "nonfinite loss or gradient"])
            return state
        row["gradient_norm"] = magnitude
        opt_args = (p, adam, result[1])
        if self.optimizer is None:
            self.optimizer, self.build["adam"] = forge_bench.build(self.opt, opt_args)
        t = time.perf_counter()
        proposed = jax.block_until_ready(self.optimizer(*opt_args))
        new, next_adam = jax.device_get(proposed)
        row["adam_s"] = time.perf_counter() - t
        if not finite((new, next_adam)):
            row["failures"].append(["batch", "nonfinite proposal"])
            return state
        if proof is not None:
            row["update"] = probe.verify_update(proof, jax.device_get(p), new, next_adam, grad)
        row.update(accepted=True, updated=list(row["valid"]))
        return proposed


def fresh(mode, source):
    verify(jax.config.jax_enable_x64, "double precision required")
    p = jax.device_put(exchange.initialize(101))
    state = p, objective.OPTIMIZER.init(p)
    device = dict(
        kind=jax.devices()[0].device_kind,
        platform=jax.default_backend(),
        jax=jax.__version__,
        numpy=np.__version__,
        optax=optax.__version__,
    )
    token = epoch.binding(mode, state, source, device, os.environ["ORCHIDEE_BENCH_GIT"])
    return state, token


def batch(engine, reader, keys, i, state, proof=None):
    t = time.perf_counter()
    row = dict(
        index=i,
        visited=keys,
        read=[],
        eligible=[],
        valid=[],
        updated=[],
        failures=[],
        accepted=False,
        before=epoch.state_id(state),
        inputs=[],
    )
    examples = []
    for site, year in keys:
        key = [site, year]
        try:
            example, meta = reader.sample(site, year)
        except windows.OutsideDomain as exc:
            row["read"].append(key)
            row["failures"].append([key, str(exc)])
            continue
        row["read"].append(key)
        row["eligible"].append(key)
        row["inputs"].append(
            dict(
                category=meta["category"],
                source_sha=sha256(epoch.encode(meta["header"])).hexdigest(),
                ledger=meta["signed_water_residual_mm"],
            )
        )
        examples.append(example)
    row["input_s"] = time.perf_counter() - t
    # Never silently train on a subset of a scheduled batch.
    if len(examples) == len(keys):
        state = engine.update(state, examples, row, proof)
    else:
        row["failures"].append(["batch", "not run: incomplete physical admission"])
    row["step"] = int(state[1][1][0].count)
    row["after"] = epoch.state_id(state)
    row["batch_s"] = time.perf_counter() - t
    return state, row


def train(engine, reader, mode, source, home, *, resume=False, stop=None):
    """Persist after each opportunity, including rejections. A broken source stops before commit."""
    initial, identity = fresh(mode, source)
    plan = epoch.schedule(mode, source)
    if resume:
        state, history, todo = epoch.restore(home, identity, initial)
    else:
        home.mkdir(exist_ok=mode == "epoch", parents=True)
        state, history, todo = initial, [], plan["order"]
        path = home / "plan.json"
        plan_raw = epoch.encode(dict(binding=identity, plan=plan))
        if path.exists():
            verify(not (home / "head.json").exists() and path.read_bytes() == plan_raw, "not an empty recovery")
        else:
            epoch.atomic(path, plan_raw)
    for keys in todo:
        i = len(history)
        proof = home / "probe-only.npz" if mode != "epoch" and i == 0 else None
        state, row = batch(engine, reader, keys, i, state, proof)
        history.append(row)
        pin = epoch.save(home, identity, history, state)
        print(
            mode,
            "batch",
            i + 1,
            len(keys),
            "step",
            row["step"],
            "loss",
            row.get("loss"),
            "failures",
            row["failures"],
            "seconds",
            round(row["batch_s"], 3),
            pin,
        )
        if stop is not None and len(history) == stop:
            break
    released, check, remaining = epoch.restore(home, identity, initial)
    verify(history == check and len(remaining) + len(history) == len(plan["order"]), "recovery")
    report = dict(
        binding=identity,
        summary=epoch.summary(plan["order"], history),
        final=epoch.state_id(released),
        remaining=len(remaining),
        build=dict(engine.build),
    )
    if not remaining:
        epoch.atomic(home / "fit.json", epoch.encode(report))
    return state, history, report
