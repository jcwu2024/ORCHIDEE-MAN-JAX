"""A standalone PFT14 carbon hybrid with one learned fast-state update per day.

No boundary labels or plant histories are accepted. Only the fixed atmosphere
is cacheable across changes in the four physiological parameter values.
The water/energy pathway is approximated. This column cannot supply a
conservative water, heat or whole-ecosystem carbon budget.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from jax_orchidee.sechiba import diffuco as df

from . import compact_carbon as carbon
from . import daily_boundary as net
from .daily_canopy import evaluate


class State(NamedTuple):
    plant: carbon.CompactCarbonState
    memory: object
    humrel: object
    qsurf: object
    inundation: object
    clock: object


class Atmosphere(NamedTuple):
    air: object
    code: net.Code
    new_year: object
    end_clock: object


class Record(NamedTuple):
    obs: object
    carbon: carbon.CarbonDiagnostics
    inundation: object
    clock: object
    active: object
    supplied: object
    h_mean: object
    gs_sum: object
    min_q: object
    min_soil: object


def begin(p, column):
    """Start once from the admitted physical restart, including two previous-step values."""
    f = column.fast
    return State(column.plant, net.begin(p, column), f.humrel, f.qsurf, column.inundation, column.clock)


def encode(p, norm, days):
    if days.met.ndim != 3 or days.met.shape[1:] != (48, 13):
        raise ValueError("expected consecutive DIM2 days")
    return Atmosphere(days.air, net.encode(p, norm, net.atmosphere(days)), days.new_year, days.end_clock)


def annual(site, state):
    """diffuco.f90 diffuco_main 470–622, same firstcall as compact_prepare.reset."""
    stock = state.plant.carbon[:12]
    biomass = jnp.zeros((1, 14, 12, 1), dtype=stock.dtype).at[0, 13, :, 0].set(stock)
    tide = df.mangrove_control_inundation(
        df.ControlInundateInputs(
            z_soil=site.z_soil, rprof=site.rprof, tide_height=site.tide, biomass=biomass, pft_index=13
        ),
        **site.aeration,
    ).control_inudate[0]
    return state._replace(plant=state.plant._replace(firstcall_season=jnp.asarray(True)), inundation=tide)


def opening(site, old, day):
    checkify.check(old.clock + 48 == day.end_clock, "non-consecutive source clock")
    state = jax.lax.cond(day.new_year, lambda s: annual(site, s), lambda s: s, old)
    checkify.check(jnp.isfinite(state.inundation), "inundation control")
    return state


def living(site, state, params, day, fields):
    """The shared physical path consumes the actual *entry* h/q and *end* growth and soil fields."""
    x = evaluate(site, state.plant, day.air, state.inundation, fields.humrel, fields.qsurf)
    forcing = carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    plant, c = carbon.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    rec = Record(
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
    )
    return plant, rec, x


def advance(site, old, params, day, p, norm, *, trace=False):
    state = opening(site, old, day)
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, prediction = net.decode(p, norm, state.memory, features, day.code, day.air.qair)
    end = prediction.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(end.qsurf))
        & (jnp.min(end.qsurf) >= 0.0)
        & jnp.all(jnp.isfinite(end.humrel)),
        "invalid fast state at {clock}",
        clock=day.end_clock,
    )
    fields = net.inlet(end, state.humrel, state.qsurf)
    plant, rec, x = living(site, state, params, day, fields)
    updated = State(plant, memory, end.humrel[-1], end.qsurf[-1], state.inundation, day.end_clock)
    return updated, (rec, prediction, x) if trace else rec


def scan(site, initial, params, encoded, p, norm, *, trace=False, remat=False):
    """Continue a previous State using the frozen weights that created it. Apply checkify before jit."""
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or encoded.end_clock.size == 0:
        raise ValueError("expected four parameters and a nonempty day sequence")

    def step(state, day):
        return advance(site, state, params, day, p, norm, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, *, trace=False, remat=False):
    """Public all-in trajectory. Recompute the encoder and initial state when fitting network weights."""
    return scan(site, begin(p, column), params, encode(p, norm, days), p, norm, trace=trace, remat=remat)
