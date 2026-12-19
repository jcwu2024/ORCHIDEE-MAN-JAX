"""Rooted daily recurrence with the previously verified signed reserve debit.

This research variant leaves the frozen rooted_model and all its callers
unchanged. Only daily carbon dispatch differs. No labels enter this module.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import compact_carbon, daily_canopy, daily_reduced, negative_gpp
from . import rooted_model as model


def forcing_at_dawn(site, old, day, p, norm):
    state = daily_reduced.opening(site, old, day)
    roots = jnp.where(day.new_year, site.initial_roots, state.roots)
    features = model.net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, pred = model.decoder.decode(p, norm, state.memory, roots, state.humrel, features, day.code, day.air.qair)
    y = pred.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(y.qsurf))
        & jnp.all(y.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(y.humrel))
        & jnp.all(jnp.isfinite(pred.logit))
        & jnp.all(pred.roots >= 0)
        & (jnp.abs(pred.roots.sum() - 1.0) < 1e-10)
        & jnp.all((roots != 0.0) | (pred.roots == 0.0)),
        "invalid predicted profile or root support at {clock}",
        clock=day.end_clock,
    )
    fields = model.net.inlet(y, state.humrel, state.qsurf)
    x = daily_canopy.evaluate(site, state.plant, day.air, state.inundation, fields.humrel, fields.qsurf)
    f = compact_carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    return state, memory, pred, fields, x, f


def advance(site, old, params, day, p, norm, *, trace=False):
    state, memory, pred, fields, x, f = forcing_at_dawn(site, old, day, p, norm)
    plant, c = negative_gpp.carbon_step(state.plant, f, params, site.geometry)
    checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    d = daily_reduced.Record(
        jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth)),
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
    new = model.State(
        plant, memory, pred.end.humrel[-1], pred.end.qsurf[-1], state.inundation, day.end_clock, pred.roots
    )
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
    return scan(site, model.begin(p, column), params, model.encode(p, norm, days), p, norm, trace=trace, remat=remat)
