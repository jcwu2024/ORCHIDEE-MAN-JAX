"""Exact long-trajectory VJP by replaying one block at a time from its own carry."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import checked_fit, daily_joint, rooted_boundary, rooted_model, signed_rooted
from . import training_probe as core
from .compact_run import compile_checked, execute
from .delivery_capture import verify


def reductions(target, block):
    """Each original mean gets its whole-series denominator, including the sparse term."""
    profile = np.asarray(target.end.shumdiag)
    verify(block > 0 and len(profile) > 0 and len(profile) % block == 0, "incomplete block")
    n = len(profile) // block
    counts = np.count_nonzero((profile > 0).reshape(n, -1), axis=1)
    weights = np.full((n, len(rooted_boundary.TERMS)), 1.0 / n, dtype=np.float64)
    weights[:, rooted_boundary.TERMS.index("positive_profile")] = counts / max(int(counts.sum()), 1)
    return weights


def dot_state(state, bar):
    """The day clock and logical fields have no real tangent space."""
    terms = jax.tree.map(lambda a, b: jnp.vdot(a, b) if a.dtype.kind == "f" else 0.0, state, bar)
    return sum(jax.tree.leaves(terms))


def advance(p, old, norm, site, params, days):
    encoded = rooted_model.encode(p, norm, days)
    end, d = signed_rooted.scan(site, old, params, encoded, p, norm)
    return end, d.obs, jnp.max(jnp.abs(d.carbon.balance))


def local(p, old, norm, site, params, days, target, weights, d_obs, bar, expected, obs):
    """Scalar pullback pairing. Auxiliary terms are differentiated only once."""
    encoded = rooted_model.encode(p, norm, days)
    end, (d, pred, _) = signed_rooted.scan(site, old, params, encoded, p, norm, trace=True, remat=True)
    checkify.check(jnp.all(d.carbon.valid) & jnp.all(jnp.abs(d.carbon.balance) < core.ATOL), "invalid plant or carbon")
    checkify.check(jnp.max(jnp.abs(d.obs - obs)) <= core.ATOL, "replay changed trajectory")
    checkify.check(jnp.all(jnp.sign(d.obs) == jnp.sign(obs)), "replay changed signs")

    def same(x, y):
        return jnp.all(jnp.abs(x - y) <= core.ATOL) if x.dtype.kind == "f" else jnp.all(x == y)

    test = jax.tree.map(same, end, expected)
    checkify.check(jnp.all(jnp.stack(jax.tree.leaves(test))), "replay changed carry")
    aux = rooted_boundary.losses(pred, target.end, norm, target.moisture, target.roots) * weights
    value = dot_state(end, bar) + jnp.vdot(d.obs, d_obs) + aux.mean()
    return value, aux


def reverse(p, old, norm, site, params, days, target, weights, d_obs, bar, expected, obs):
    pull = jax.value_and_grad(checked_fit.preserve_checks(local), argnums=(0, 1), allow_int=True, has_aux=True)
    ((v, parts), (g, b)) = pull(p, old, norm, site, params, days, target, weights, d_obs, bar, expected, obs)
    checkify.check(jnp.isfinite(v), "nonfinite VJP")
    # Integer and boolean primals would otherwise expose JAX float0 tangents.
    cot = jax.tree.map(lambda a, x: a if x.dtype.kind == "f" else jnp.zeros_like(x), b, old)
    return g, cot, parts


@jax.jit
def initial_gradient(p, column, bar):
    return jax.grad(lambda q: dot_state(rooted_model.begin(q, column), bar))(p)


@jax.jit
def carbon(obs, truth, balance):
    def loss(x):
        parts = daily_joint.carbon_terms(x, truth)
        return parts.mean(), parts

    (_, parts), sensitivity = jax.value_and_grad(loss, has_aux=True)(obs)
    z, miss = obs[:, 0] == 0, truth[:, 0] == 0
    stats = jnp.stack(
        (
            obs[:, 0].sum(),
            obs[:, 1].sum(),
            obs[-1, 2],
            obs[-1, 3],
            z.sum(),
            (z & ~miss).sum(),
            (~z & miss).sum(),
            balance,
            (obs[:, 0] < 0).sum(),
        )
    )
    return sensitivity, parts, stats


def slice_time(seq, i, block):
    return jax.tree.map(lambda x: x[i * block : (i + 1) * block], seq)


@jax.jit
def accumulate(prev, add):
    return jax.tree.map(jnp.add, prev, add)


class Stream:
    """Keep only boundaries, scalar diagnostics and carbon responses between block kernels."""

    def __init__(self, initial, item, block):
        p, norm = initial
        site, column, params, days, target = item
        self.block = block
        verify(len(days.end_clock) == len(target.obs) and len(target.obs) % 365 == 0, "complete years")
        weights = reductions(target, block)
        self.count = len(weights)
        self.start = jax.jit(rooted_model.begin)
        site, column, params = jax.device_put((site, column, params))
        old = self.start(p, column)
        self.build = {}
        first = slice_time(days, 0, block)
        self.forward, self.build["advance"] = compile_checked(advance, p, old, norm, site, params, first)
        obs = target.obs[:block]
        self.backward, self.build["reverse"] = compile_checked(
            reverse, p, old, norm, site, params, first, slice_time(target, 0, block), weights[0], obs, old, old, obs
        )

    def path(self, initial, site, column, params, days):
        p, norm = initial
        verify(len(days.end_clock) == self.count * self.block, "inconsistent trajectory length")
        states = [self.start(p, column)]
        values = []
        balances = []
        for i in range(self.count):
            part = slice_time(days, i, self.block)
            (state, obs, residual), _ = execute(self.forward, p, states[-1], norm, site, params, part)
            states.append(state)
            values.append(obs)
            balances.append(residual)
        return states, values, balances

    def predict(self, initial, inputs):
        site, column, params, days = inputs
        states, values, _ = self.path(initial, *jax.device_put((site, column, params)), days)
        return jax.block_until_ready((jnp.concatenate(values), states[-1]))

    def differentiate(self, initial, item):
        p, norm = initial
        site, column, params = jax.device_put(item[:3])
        days, target = item[3:]
        weights = reductions(target, self.block)
        states, values, balances = self.path(initial, site, column, params, days)
        d_obs, main, stats = carbon(jnp.concatenate(values), target.obs, jnp.stack(balances).max())
        total = jax.tree.map(jnp.zeros_like, p)
        aux = jnp.zeros(len(rooted_boundary.TERMS), dtype=jnp.float64)
        bar = jax.tree.map(jnp.zeros_like, states[-1])
        for i in reversed(range(self.count)):
            (g, bar, parts), _ = execute(
                self.backward,
                p,
                states[i],
                norm,
                site,
                params,
                slice_time(days, i, self.block),
                slice_time(target, i, self.block),
                weights[i],
                slice_time(d_obs, i, self.block),
                bar,
                states[i + 1],
                values[i],
            )
            total, aux = accumulate((total, aux), (g, parts))
        # Initial hidden state is trainable. Propagate the very first state adjoint too.
        total = accumulate(total, initial_gradient(p, column, bar))
        return jax.block_until_ready(((main.mean() + aux.mean(), (jnp.concatenate((main, aux)), stats)), total))
