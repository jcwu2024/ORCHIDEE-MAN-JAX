"""Rooted daily model with the guarded packed root-support implementation.

This is an independent entry point: no decoder globals are patched. The
source-ordered gates and daily biological transition are those in rooted_model.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import daily_boundary as net
from . import daily_reduced as base
from . import packed_roots
from . import rooted_boundary as decoder
from .rooted_model import State, begin, encode


def decode(p, norm, memory, entering, prior_h, plant, code, qair):
    """The rooted decoder with only uptake dispatch replaced."""
    features = jnp.concatenate((plant, entering, (entering != 0.0).astype(plant.dtype), prior_h[None]))
    new = net.remember(p, memory, features, code.summary)
    offset = net.dense(p["decoder"], jnp.concatenate((memory, new, features)))
    x = jnp.tanh(code.rows + offset[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))
    y = net.dense(p["out"], x)
    wet = y[:, :11]
    amount = jax.nn.sigmoid(y[:, 11:22])
    roots, h, g, gate, profile = packed_roots.uptake(entering, wet, amount)
    q = 0.001 * jax.nn.softplus((qair + norm.humidity.inverse(y[:, 22])) / 0.001)
    end = net.Fields(h, q, g, norm.temperature.inverse(y[:, 23:]), profile)
    moisture = jax.nn.sigmoid(net.dense(p["aux"], new))
    return new, decoder.Prediction(end, gate, wet, amount, moisture, roots)


def advance(site, old, params, day, p, norm, *, trace=False):
    state = base.opening(site, old, day)
    roots = jnp.where(day.new_year, site.initial_roots, state.roots)
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, pred = decode(p, norm, state.memory, roots, state.humrel, features, day.code, day.air.qair)
    y = pred.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(y.qsurf))
        & jnp.all(y.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(y.humrel))
        & jnp.all(jnp.isfinite(pred.logit))
        & jnp.all(pred.roots >= 0)
        & (jnp.abs(pred.roots.sum() - 1.0) < 1.0e-10)
        & jnp.all((roots != 0.0) | (pred.roots == 0.0)),
        "invalid predicted profile or root support at {clock}",
        clock=day.end_clock,
    )
    fields = net.inlet(y, state.humrel, state.qsurf)
    plant, daily, canopy = base.living(site, state, params, day, fields)
    new = State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
    return new, (daily, pred, canopy) if trace else daily


def scan(site, initial, params, encoded, p, norm, *, trace=False, remat=False):
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(state, day):
        return advance(site, state, params, day, p, norm, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, *, trace=False, remat=False):
    return scan(site, begin(p, column), params, encode(p, norm, days), p, norm, trace=trace, remat=remat)
