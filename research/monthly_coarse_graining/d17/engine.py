"""One compiled masked update, including finite checks, clipping and AdamW."""

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from .. import forge_bench, forge_pool, forge_steps
from . import model, network, objective
from .split import require

DECAY = 1e-4
SEED = 101


class TrainState(NamedTuple):
    weights: object
    first: object
    second: object
    step: object


def packed(examples, size):
    """Pad a remainder without a second compilation or extra optimization weight."""
    n = len(examples)
    require(1 <= n <= size, "batch size")
    rows = [ex._replace(initial=model.begin(ex.initial)) for ex in examples]
    return forge_steps.stack(*(rows + [rows[-1]] * (size - n))), np.arange(size) < n


def finite(tree):
    return jnp.stack([jnp.isfinite(v).all() for v in jax.tree.leaves(tree)]).all()


def update(unravel, decay, state, norm, batch, valid, lr, weights, replay="nested"):
    """Candidate lives on device. Publish it only after also checking checkify effects."""

    def loss(vector, mc):
        x = batch.initial
        x = x._replace(boundary=x.boundary._replace(mc=mc))
        return objective.objective(unravel(vector), norm, batch._replace(initial=x), valid, weights, replay=replay)

    (value, (err, terms, aux)), (g, d0) = jax.value_and_grad(loss, (0, 1), has_aux=True)(
        state.weights, batch.initial.boundary.mc
    )
    end, stocks, truth, budget, events = aux
    magnitude = jnp.linalg.norm(g)
    clipped = g / jnp.maximum(magnitude, 1.0)
    step = state.step + 1
    first = 0.9 * state.first + 0.1 * clipped
    second = 0.999 * state.second + 0.001 * jnp.square(clipped)
    ghat = (first / (1 - 0.9**step)) / (jnp.sqrt(second / (1 - 0.999**step)) + 1e-8)
    delta = -lr * (ghat + decay * state.weights)
    proposal = TrainState(state.weights + delta, first, second, step)
    member_ok = (
        jax.vmap(finite)((end, terms, stocks, truth, budget, d0))
        & (budget.max(1) < 1e-8)
        & (end.clock == batch.days.end_clock[:, -1])
    )
    numerical = (
        finite((value, g, magnitude, proposal, delta))
        & jnp.all(member_ok)
        & (magnitude > 0)
        & (lr > 0)
        & (jnp.any(proposal.weights != state.weights))
    )
    summary = dict(
        loss=value,
        components=terms,
        gradient=magnitude,
        initial_gradient=jnp.linalg.norm(d0, axis=1),
        step_l2=jnp.linalg.norm(delta),
        prediction=stocks,
        reference=truth,
        ledger=budget,
        clock=end.clock,
        events=events,
        member_ok=member_ok,
        numerical=numerical,
        step=step,
    )
    return proposal, (err, summary)


def safe(value):
    if isinstance(value, (list, tuple)):
        return [safe(x) for x in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class Engine:
    def __init__(self, norm, size, *, replay="nested"):
        require(replay in objective.REPLAY, "AD schedule")
        self.replay = replay
        require(jax.config.jax_enable_x64, "requires binary64")
        self.size = size
        p = network.initialize(SEED)
        vector, self.unpack = ravel_pytree(p)
        require(vector.dtype == jnp.float64, "parameter type")
        # Decay matrices, never biases. Flatten once instead of launching kernels per leaf.
        mask = ravel_pytree(jax.tree.map(lambda a: np.full_like(a, DECAY if a.ndim == 2 else 0.0), p))[0]
        self.initial = TrainState(vector, jnp.zeros_like(vector), jnp.zeros_like(vector), jnp.int64(0))
        self.norm = jax.device_put(forge_pool.norm(dict(norm=norm)))
        self.fn = jax.jit(
            lambda state, n, batch, valid, lr, weights: update(
                self.unpack, mask, state, n, batch, valid, lr, weights, replay
            )
        )
        self.exe = None
        self.build = None

    def transfer(self, examples):
        t = time.perf_counter()
        batch = packed(examples, self.size)
        stack = time.perf_counter() - t
        t = time.perf_counter()
        arrays = jax.block_until_ready(jax.device_put(batch))
        return arrays, dict(stack_s=stack, transfer_s=time.perf_counter() - t)

    def compile_for(self, example):
        """Lower the real train step with shapes only. No wide payload or update is allocated."""
        require(self.exe is None, "already compiled")
        one = example._replace(initial=model.begin(example.initial))
        arrays = jax.tree.map(lambda x: jax.ShapeDtypeStruct((self.size, *np.shape(x)), np.asarray(x).dtype), one)
        args = (
            self.initial,
            self.norm,
            arrays,
            jax.ShapeDtypeStruct((self.size,), np.bool_),
            jax.ShapeDtypeStruct((), np.float64),
            jax.ShapeDtypeStruct((5,), np.float64),
        )
        self.exe, self.build = forge_bench.build(self.fn, args)
        return self.build

    def run(self, state, device_batch, n, lr, weights=objective.WEIGHTS):
        args = (
            state,
            self.norm,
            *device_batch,
            jnp.asarray(lr, dtype=jnp.float64),
            jnp.asarray(weights, dtype=jnp.float64),
        )
        if self.exe is None:
            self.exe, self.build = forge_bench.build(self.fn, args)
            print("compiled", self.size, self.build, flush=True)
        start = time.perf_counter()
        candidate, details = jax.block_until_ready(self.exe(*args))
        mid = time.perf_counter()
        errors, summary = jax.device_get(details)
        # Error tokens and O(batch) summaries only. Never copy weights here.
        members = [jax.tree.map(lambda x: x[i], errors).get() for i in range(n)]
        row = {k: safe((v[:n] if v.ndim else v).tolist()) for k, v in summary.items()}
        row.update(errors=members, compute_s=mid - start, readback_s=time.perf_counter() - mid, lr=float(lr))
        row["accepted"] = row["numerical"] and not any(members)
        row["step"] -= int(not row["accepted"])
        return (candidate if row["accepted"] else state), row
