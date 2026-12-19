"""Daily neural soil and heat boundaries, with physical canopy flux feedback.

Only source state, DIM2 forcing, physiology and fitted weights are used.
Intercepted water is prognostic and conservative. There is no independent
mineral-column or surface-energy closure in this ablation.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import canopy_bridge as bridge
from . import compact_carbon as carbon
from . import daily_boundary as net
from . import daily_reduced as base
from . import flux_boundary as decoder
from . import flux_day, negative_gpp


class State(NamedTuple):
    plant: object
    memory: object
    humrel: object
    qsurf: object
    inundation: object
    clock: object
    surface: object
    temperature: object
    store: object
    rstruct: object
    limit: object
    previous: object


class Record(NamedTuple):
    obs: object
    carbon: object
    inundation: object
    clock: object
    active: object
    supplied: object
    h_mean: object
    gs_sum: object
    min_q: object
    min_soil: object
    rain: object
    transpir: object
    wet: object
    bare: object
    ground: object
    store: object
    canopy_balance: object
    min_surface: object


def begin(p, column):
    f = column.fast
    return State(
        *base.begin(p, column),
        f.surface,
        f.ground_temperature,
        f.soil.store,
        f.rstruct,
        f.soil.limit,
        jnp.zeros(4, dtype=column.plant.carbon.dtype),
    )


def encode(p, norm, days):
    return decoder.encode(p, norm, days)


def exchange(site, state, air, fields, temperature, limit):
    """Compute source conductance once. All changing surface operands come from this trajectory."""
    h, q = fields.humrel, fields.qsurf
    plant = state.plant
    canopy = bridge.evaluate(site, plant, air, state.inundation, h, q)
    aero = bridge.recover_aero_energy(site, plant, air, q, state.surface, state.temperature, temperature)
    flux = flux_day.exchange(
        site,
        plant,
        air,
        h,
        canopy,
        state.store,
        state.rstruct,
        bridge.entering(state.temperature, temperature),
        aero.speed_drag,
        bridge.entering(state.limit, limit),
        aero.energy_exchange,
    )
    return canopy, aero.final_surface, flux


def advance(site, old, params, day, p, norm, *, trace=False):
    state = base.opening(site, old, day)
    plant = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, y = decoder.decode(p, norm, state.memory, plant, state.previous, day)
    end = y.prediction.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(end.qsurf))
        & jnp.all(end.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(end.humrel))
        & jnp.all(jnp.isfinite(y.temperature))
        & jnp.all(y.temperature > 273.15)
        & jnp.all(jnp.isfinite(y.limit)),
        "invalid warm surface at {clock}",
        clock=day.end_clock,
    )
    fields = net.inlet(end, state.humrel, state.qsurf)
    x, surface, f = exchange(site, state, day.air, fields, y.temperature, y.limit)
    balance = jnp.max(jnp.abs(f.balance))
    checkify.check(
        (balance < 1e-8)
        & jnp.all(f.vbeta1 == 0.0)
        & jnp.all(jnp.isfinite(f.transpir + f.bare + f.wet))
        & jnp.all(jnp.isfinite(x.rstruct))
        & jnp.all(jnp.where(fields.humrel > 1e-8, True, f.transpir == 0.0)),
        "invalid canopy flux at {clock}",
        clock=day.end_clock,
    )
    forcing = carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    new_plant, c = negative_gpp.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(c.valid, "invalid daily carbon at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    # All four entries are integrated signed mm over the completed day.
    previous = jnp.stack((f.transpir.sum(), f.wet.sum(), f.bare.sum(), f.ground.sum()))
    new = State(
        new_plant,
        memory,
        end.humrel[-1],
        end.qsurf[-1],
        state.inundation,
        day.end_clock,
        surface,
        y.temperature[-1],
        f.store[-1],
        x.rstruct[-1],
        y.limit[-1],
        previous,
    )
    record = Record(
        obs,
        c,
        state.inundation,
        day.end_clock,
        x.assimilate.sum(),
        jnp.sum((fields.humrel > 1e-8) & (day.air.swdown > 1e-8)),
        jnp.mean(fields.humrel),
        jnp.sum(x.gsmean),
        jnp.min(fields.qsurf),
        jnp.min(fields.stempdiag),
        day.air.precip_rain.sum(),
        *previous,
        new.store,
        balance,
        y.temperature.min(),
    )
    return new, (record, y, f) if trace else record


def scan(site, initial, params, encoded, p, norm, *, trace=False, remat=False):
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four physical parameters and a nonempty trajectory")
    checkify.check(jnp.all(site.heat.njsc == 2), "requires USDA2 warm column")

    def step(state, day):
        return advance(site, state, params, day, p, norm, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, *, trace=False, remat=False):
    return scan(site, begin(p, column), params, encode(p, norm, days), p, norm, trace=trace, remat=remat)
