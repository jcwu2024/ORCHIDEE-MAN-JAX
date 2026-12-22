"""B17: a causal one-day feedback path around the untouched rooted M48 step.

There is one and only one physical canopy call in either entry point.
The extra state summarizes the completed day. It is consumed tomorrow,
including across year boundaries. No labels or other arms enter this module.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import daily_boundary as net
from . import rooted_model, signed_rooted
from .delivery_capture import verify

MODES = ("water", "canopy")
MEMORY = 48
PACKED = 96
COUNT = 43267


def initialize(original, seed):
    verify(
        seed in (43, 71) and sum(x.size for x in jax.tree.leaves(original)) == 34512,
        "requires original 34,512-weight M48",
    )
    rng = np.random.Generator(np.random.PCG64(seed + 90000))

    def linear(n, m):
        return jnp.asarray(rng.standard_normal((n, m)) / np.sqrt(n)), jnp.zeros(m, dtype=jnp.float64)

    lag = dict(read=linear(39, 16), pool=linear(16, 3), inject=jnp.zeros((48, 168), dtype=jnp.float64))
    weights = dict(m48=original, lag=lag)
    verify(sum(x.size for x in jax.tree.leaves(weights)) == COUNT, "B17 parameter count")
    return weights


def begin(p, column):
    old = rooted_model.begin(p["m48"], column)
    return old._replace(memory=jnp.concatenate((old.memory, jnp.zeros_like(old.memory))))


def injection(p, packed):
    """Keep both original matrix products intact. Inject only into their biases."""
    if packed.shape != (PACKED,):
        raise ValueError("B17 needs the full 96-component restart memory")
    offset = packed[MEMORY:] @ p["lag"]["inject"]
    core = p["m48"]
    w, b = core["input"]
    v, a = core["decoder"]
    return dict(core, input=(w, b + offset[:144]), decoder=(v, a + offset[144:]))


def history_rows(day, previous, pred, exchange, use_canopy):
    # daily_reduced.annual changes neither the two previous entries nor the encoded weather.
    fields = net.inlet(pred.end, previous.humrel, previous.qsurf)
    residual = jnp.arcsinh(1000.0 * (fields.qsurf - day.air.qair))
    outputs = jnp.stack((jnp.arctan(exchange.gsmean / 0.25), jnp.arcsinh(exchange.gpp / 0.25)), axis=-1)
    return jnp.concatenate(
        (
            day.code.rows,
            fields.humrel[:, None],
            residual[:, None],
            fields.shumdiag,
            jnp.where(use_canopy, outputs, 0.0),
        ),
        axis=-1,
    )


def pool(head, rows):
    if rows.shape != (48, 39):
        raise ValueError("B17 needs 48 completed half hours and 39 features")
    hidden = jnp.tanh(net.dense(head["read"], rows))
    weights = jax.nn.softmax(net.dense(head["pool"], hidden), axis=0)
    return (weights.T @ hidden).reshape((48,))


def advance(site, old, params, day, p, norm, use_canopy, *, trace=False, signed=True):
    core = injection(p, old.memory)
    state = old._replace(memory=old.memory[:MEMORY])
    step = signed_rooted.advance if signed else rooted_model.advance
    new, (daily, pred, x) = step(site, state, params, day, core, norm, trace=True)
    rows = history_rows(day, state, pred, x, use_canopy)
    extra = pool(p["lag"], rows)
    checkify.check(
        jnp.all(jnp.isfinite(rows))
        & jnp.all(jnp.isfinite(extra))
        & jnp.all(jnp.isfinite(x.gsmean))
        & jnp.all(jnp.isfinite(x.gpp)),
        "invalid daily feedback at {clock}",
        clock=day.end_clock,
    )
    packed = new._replace(memory=jnp.concatenate((new.memory, extra)))
    return packed, (daily, pred, x) if trace else daily


def block(site, initial, params, days, p, norm, use_canopy, *, trace=False, remat=False, signed=True):
    """Resume an already packed state, without resetting either part of memory."""
    if params.shape != (4,) or days.end_clock.ndim != 1 or not days.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )
    encoded = rooted_model.encode(p["m48"], norm, days)

    def step(old, day):
        return advance(site, old, params, day, p, norm, use_canopy, trace=trace, signed=signed)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, use_canopy, *, trace=False, remat=False, signed=True):
    return block(site, begin(p, column), params, days, p, norm, use_canopy, trace=trace, remat=remat, signed=signed)
