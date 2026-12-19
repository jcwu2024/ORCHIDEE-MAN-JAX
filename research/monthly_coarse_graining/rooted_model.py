"""Standalone 11-layer root-support hybrid on the verified warm USDA2 domain."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import daily_boundary as net
from . import daily_reduced as base
from . import rooted_boundary as decoder


class State(NamedTuple):
    plant: object
    memory: object
    humrel: object
    qsurf: object
    inundation: object
    clock: object
    roots: object


def begin(p, column):
    return State(*base.begin(p, column), column.fast.soil.soil.roots)


def encode(p, norm, days):
    return base.encode(p, norm, days)


def advance(site, old, params, day, p, norm, *, trace=False):
    state = base.opening(site, old, day)
    roots = jnp.where(day.new_year, site.initial_roots, state.roots)
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, pred = decoder.decode(p, norm, state.memory, roots, state.humrel, features, day.code, day.air.qair)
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
    plant, d, x = base.living(site, state, params, day, fields)
    new = State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
    return new, (d, pred, x) if trace else d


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
