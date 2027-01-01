"""One prefetched chunk, one compiled D18 update, one possible isolated-lane rescue."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, time_ns

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from .. import carbon_pilot
from ..d17 import engine, isolation, network, objective, train, workflow
from ..d17.split import require
from . import candidate, gradient, replay
from . import fit_plan as fp
from . import fit_state as fs


def fresh(vector):
    require(vector.dtype == np.float64 and vector.shape == (357857,) and np.isfinite(vector).all(), "D17 weights")
    w = jax.device_put(vector)
    return engine.TrainState(w, jnp.zeros_like(w), jnp.zeros_like(w), jnp.int64(0))


def pack(pairs, carry, size):
    batch, mask = engine.packed([ex for _, ex in pairs], size)
    reference = jax.vmap(carbon_pilot.biomass)(jax.device_put(batch.initial.plant.carbon))
    if carry is None:
        np.testing.assert_array_equal(batch.initial.clock, 0)
        return batch, mask, reference, reference
    # For a rescue, retain the surviving model lanes, not the same positions
    # in the full template. Pad all fields with the same last survivor.
    idx = [i for i, _ in pairs]
    idx.extend([idx[-1]] * (size - len(idx)))
    live = jax.tree.map(lambda a: a[idx], carry)
    np.testing.assert_array_equal(live.clock, batch.initial.clock)
    require(np.min(live.clock) > 0, "unexpected cold state")
    start = jax.vmap(carbon_pilot.biomass)(jax.device_put(live.plant.carbon))
    return batch._replace(initial=live), mask, reference, start


class Runner:
    def __init__(self, norm, size):
        template = network.initialize(engine.SEED)
        _, self.unpack = ravel_pytree(template)
        self.decay = ravel_pytree(
            jax.tree.map(lambda a: np.full_like(a, engine.DECAY if a.ndim == 2 else 0.0), template)
        )[0]
        self.size = size
        self.norm = jax.device_put(norm)
        self.exe = self.build = self.carry = self.end = None
        self.checked = False

    def transfer(self, examples):
        t = perf_counter()
        packed = pack(examples, self.carry, self.size)
        dt = perf_counter() - t
        t = perf_counter()
        return jax.block_until_ready(jax.device_put(packed)), dict(stack_s=dt, transfer_s=perf_counter() - t)

    def run(self, state, data, n, lr):
        batch, mask, origin, start = data
        require(lr == fp.LR == candidate.LR and 0 < n <= self.size, "step geometry")
        np.testing.assert_array_equal(mask, np.arange(self.size) < n)
        if self.exe is None:
            self.exe, self.build = candidate.compile_step(self.unpack, self.decay, state, self.norm, data, False)
        t = perf_counter()
        err, stats, g, d0, clipped, proposal, end, _ = jax.block_until_ready(
            self.exe(
                state, self.norm, batch, mask, jnp.float64(lr), jnp.asarray(objective.WEIGHTS), origin, jnp.array(True)
            )
        )
        compute = perf_counter() - t
        t = perf_counter()
        errors, metrics, live, reference, own = jax.device_get((err, stats, end, origin, start))
        self.end = jax.tree.map(lambda a: a[:n], live)
        messages = [jax.tree.map(lambda x: x[i], errors).get() for i in range(n)]
        report = replay.host(metrics)
        opt = report.pop("optimizer")
        numerical = report.pop("valid")
        ok = numerical and not any(messages)
        report = {k: v[:n] if isinstance(v, list) else v for k, v in report.items()}
        probe = None
        if not self.checked or not ok:
            # First successful device step doubles as the gate. Never run an extra training step.
            g1, c1, x0 = jax.device_get((g, clipped, d0))
            probe = dict(weight=gradient.describe(g1), clip=gradient.describe(c1), entry=gradient.describe(x0[:n]))
            if ok:
                require(
                    g1.shape == (357857,)
                    and g1.dtype == np.float64
                    and np.isfinite(g1).all()
                    and np.isfinite(x0).all(),
                    "device gate",
                )
                np.testing.assert_allclose(gradient.clip(g1), c1, rtol=2e-11, atol=2e-14)
                np.testing.assert_allclose(probe["weight"]["norm"], opt["scaled"], rtol=2e-11)
                self.checked = True
        if ok:
            require(opt["raw_finite"] and opt["stable"]["changed"] and opt["stable"]["finite"], "device status")
            np.testing.assert_allclose(opt["native"], opt["scaled"], rtol=2e-11)
            np.testing.assert_allclose(opt["stable"]["clip"], min(1.0, opt["scaled"]), rtol=2e-11, atol=1e-14)
        report.update(
            gradient=opt["scaled"],
            gradient_finite=357857 if opt["raw_finite"] else None,
            native=opt["native"],
            clip=opt["stable"]["clip"],
            step_l2=opt["stable"]["step_l2"],
            probe=probe,
            teacher_start=reference[:n].tolist(),
            model_start=own[:n].tolist(),
            errors=messages,
            lr=lr,
            numerical=numerical,
            accepted=ok,
            compute_s=compute,
            readback_s=perf_counter() - t,
        )
        if not ok:
            report["step"] -= 1
        return (proposal if ok else state), report


def attempt(runner, state, examples, row, previous, seen, failed):
    require(
        not row["unsupported"] and row["supported"] == row["attempted"] and len(examples) == len(row["teacher"]),
        "D17 training pool changed",
    )
    active = [s for s, _ in previous["updated"]] if previous else [s for s, _ in row["attempted"]]
    pairs = [(key, x) for key, x in zip(row["attempted"], examples, strict=True) if key[0] in active]
    require([k[0] for k, _ in pairs] == active and bool(previous) == (runner.carry is not None), "lane order")
    row["unavailable"] = [k for k in row["attempted"] if k[0] not in active]
    row["supported"] = [k for k, _ in pairs]
    row.update(enter=fs.digest(runner.carry), before=fs.stamp(state))
    if previous:
        require(previous["exit"] == row["enter"] and previous["after"] == row["before"], "input chain")
    # Reuse the original classifier and abort thresholds. Never reset a failed site
    # from the next teacher window. A failed trajectory re-enters only in a new epoch.
    pairs = list(enumerate(x for _, x in pairs))
    proposed = isolation.attempt(runner, state, pairs, row, fp.LR, seen=seen, previous=failed)
    isolation.confirm(row, failed, seen)
    require(int(proposed.step) == row["step"] == int(state.step) + 1, "AdamW step")
    row.update(exit=fs.digest(runner.end), after=fs.stamp(proposed))
    fp.verify_start(row, previous)
    return proposed, runner.end


def execute(db, runner, home, binding, epoch, state, carry, rows, stop=None):
    blocks = fp.order(epoch, binding["smoke"])
    start = len(rows)
    end = len(blocks) if stop is None else stop
    require(0 <= start < end <= len(blocks) and int(state.step) == (epoch - 1) * 170 + start, "prefix")
    require((carry is not None) == bool(start % 10), "incorrect state at restart")
    audit = fp.verify_epoch(binding, epoch, rows)
    seen, failed = audit["eligible"], audit["isolated"]
    runner.carry = carry
    last_save = start
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(workflow.read_batch, db, blocks[start])
        for i in range(start, end):
            begin = perf_counter()
            row = None
            try:
                examples, row = job.result()
                row["wait_s"] = perf_counter() - begin
                if i + 1 < end:
                    job = pool.submit(workflow.read_batch, db, blocks[i + 1])
                else:
                    job = None
                require(row["attempted"] == list(map(list, blocks[i])), "source order")
                prev = rows[-1] if i % 10 else None
                proposal, live = attempt(runner, state, examples, row, prev, seen, failed)
                del examples
            except Exception as exc:
                diagnostic = dict(
                    epoch=epoch, cursor=i, keys=blocks[i], previous_step=int(state.step), error=repr(exc), attempt=row
                )
                train.sealed(home / f"blocked-{epoch:02}-{i:04}-{time_ns()}.json", diagnostic)
                if i > start and last_save < i:
                    fs.save(home, binding, epoch, rows, state, runner.carry)
                raise
            seen += len(row["supported"])
            failed += len(row["failed"])
            state = proposal
            runner.carry = live if (i + 1) % 10 else None
            row["wall_s"] = perf_counter() - begin
            rows.append(row)
            if i == 0 or (i + 1) % 5 == 0 or i + 1 == end:
                meta = fs.save(home, binding, epoch, rows, state, runner.carry)
                last_save = i + 1
                if i == 0 or i + 1 == end:
                    state, runner.carry, rec, check = fs.restore(home, binding)
                    require(meta == check and rec["rows"] == rows, "checkpoint roundtrip")
            print(
                "fit",
                epoch,
                i + 1,
                "of",
                len(blocks),
                "step",
                row["step"],
                "used",
                row["effective"],
                "loss",
                row["loss"],
                "norm",
                row["gradient"],
                "wait",
                row["wait_s"],
                "seconds",
                row["wall_s"],
                flush=True,
            )
    return state, runner.carry, rows, meta
