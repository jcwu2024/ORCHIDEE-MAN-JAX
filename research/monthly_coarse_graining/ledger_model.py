"""A daily hybrid with conservative canopy and total mineral-water accounting.

Wet canopy and bare-tile states remain signed. Only the initial liquid
column profile is read from the physical package. A total water deficit
is a forecast failure, never water to be manufactured at a lower bound.
"""

from collections import namedtuple
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import daily_boundary as net
from . import daily_evap
from . import flux_model as flux
from . import ledger_decoder as decoder
from .canopy_bridge import entering


class State(NamedTuple):
    canopy: flux.State
    soil_mm: object
    ae: object

    @property
    def clock(self):
        return self.canopy.clock


Record = namedtuple(
    "Record", flux.Record._fields + ("soil_mm", "soil_ae", "uptake", "runoff", "drainage", "water_residual")
)


def begin(site, p, column):
    f = column.fast.soil
    return State(flux.begin(p, column), decoder.storage(site, f.soil.mc), f.ae)


def encode(p, norm, days):
    return flux.encode(p, norm, days)


def _advance(site, state, params, day, p, norm, *, trace=False, training=False):
    old = state.canopy
    cap = decoder.capacity(site)
    q = decoder.condition(p, state.soil_mm, cap)
    new, (d, y, f) = flux.advance(site, old, params, day, q, norm, trace=True)
    inlet = net.inlet(y.prediction.end, old.humrel, old.qsurf)
    ae, tr = daily_evap.split(
        state.ae, entering(old.limit, y.limit), 1.0 - old.plant.veget, f.bare, inlet.humrel, f.transpir
    )
    loss, uptake = jnp.sum(ae), jnp.sum(tr)
    available = state.soil_mm + d.ground - loss - uptake
    flow = jnp.stack((d.ground, loss, uptake, d.wet))
    soil, runoff, drain = decoder.release(p, available, cap, new.memory, flow)
    residual = (soil - state.soil_mm) + (new.store - old.store) + d.wet + loss + uptake + runoff + drain - d.rain
    checkify.check(
        jnp.isfinite(residual)
        & jnp.isfinite(ae[-1])
        & (jnp.abs(residual) < 1e-8)
        & (runoff >= 0)
        & (drain >= 0)
        & (soil <= cap + 1e-8),
        "invalid water balance at {clock}",
        clock=d.clock,
    )
    if not training:
        checkify.check(soil >= 0.0, "soil water deficit at {clock}: {mm} mm", clock=d.clock, mm=soil)
    state = State(new, soil, ae[-1])
    rec = Record(*d, soil, loss, uptake, runoff, drain, residual)
    return state, (rec, y, f) if trace else rec


def _scan(site, initial, params, encoded, p, norm, *, trace=False, remat=False, training=False):
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four physical parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2) & (initial.soil_mm >= 0.0) & (initial.soil_mm <= decoder.capacity(site) + 1e-8),
        "expected warm USDA2 column and valid initial storage",
    )

    def step(state, day):
        return _advance(site, state, params, day, p, norm, trace=trace, training=training)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def scan(site, initial, params, encoded, p, norm, *, trace=False, remat=False):
    return _scan(site, initial, params, encoded, p, norm, trace=trace, remat=remat)


def integrate(site, column, params, days, p, norm, *, trace=False, remat=False):
    return scan(site, begin(site, p, column), params, encode(p, norm, days), p, norm, trace=trace, remat=remat)


def loss_trace(site, column, params, days, p, norm):
    """For optimizing infeasible weights only. Retain and penalize every deficit."""
    return _scan(
        site, begin(site, p, column), params, encode(p, norm, days), p, norm, trace=True, remat=True, training=True
    )[1]
