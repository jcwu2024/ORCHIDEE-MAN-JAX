"""Cold-source and warm-hybrid integration for the D3 daily networks."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import bridge_cold_model as cold
from . import compact_carbon as carbon
from . import compact_water, negative_gpp, rooted_model, signed_rooted
from . import daily_boundary as net
from . import daily_reduced as base
from . import large_boundary as decoder

State = rooted_model.State


def begin(p, column):
    if decoder.is_original(p):
        return rooted_model.begin(p, column)
    fast = column.fast
    memory = decoder.initial_memory(p, net.initial_vector(column))
    return State(column.plant, memory, fast.humrel, fast.qsurf, column.inundation, column.clock, fast.soil.soil.roots)


def encode(p, norm, days):
    return rooted_model.encode(p, norm, days)


def _valid_prediction(memory, roots, pred):
    y = pred.end
    return (
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(y.qsurf))
        & jnp.all(y.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(y.humrel))
        & jnp.all(jnp.isfinite(pred.logit))
        & jnp.all(pred.roots >= 0)
        & (jnp.abs(pred.roots.sum() - 1.0) < 1.0e-10)
        & jnp.all((roots != 0.0) | (pred.roots == 0.0))
    )


def _forecast(site, state, roots, day, p, norm):
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    memory, pred = decoder.decode(
        p, norm, state.memory, roots, state.humrel, features, day.code, day.air.qair, njsc=site.heat.njsc
    )
    fields = net.inlet(pred.end, state.humrel, state.qsurf)
    return memory, pred, fields


def _record(state, day, fields, x, c):
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    return base.Record(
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


def _continue_state(plant, memory, pred, state, day):
    return State(plant, memory, pred.end.humrel[-1], pred.end.qsurf[-1], state.inundation, day.end_clock, pred.roots)


def _forcing(site, state, day, fields):
    x = base.evaluate(site, state.plant, day.air, state.inundation, fields.humrel, fields.qsurf)
    f = carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, fields.growth, fields.stempdiag, fields.shumdiag)
    return x, f


def _verified_texture(site, p):
    if "soil" not in p:
        return jnp.all(site.heat.njsc == 2)
    return compact_water.texture_matches(site.water, site.heat.njsc)


def hybrid_first(site, column, params, seed, day, p, norm):
    """Run the first, pre-prescription day from the empty source column."""
    if decoder.is_original(p):
        return cold.hybrid_first(site, column, params, seed, day, p, norm)
    cold.check_origin(column, day)
    state = begin(p, column)
    encoded = base.Atmosphere(day.air, net.encode(p, norm, net.atmosphere(day)), day.new_year, day.end_clock)
    roots = state.roots
    checkify.check(
        _verified_texture(site, p) & (roots[0] == 0.0) & jnp.all(roots >= 0.0) & (jnp.abs(roots.sum() - 1.0) < 1e-8),
        "cold root geometry",
    )
    memory, pred, fields = _forecast(site, state, roots, encoded, p, norm)
    checkify.check(_valid_prediction(memory, roots, pred), "cold root support or profile")
    x, f = _forcing(site, state, day, fields)
    checkify.check(~jnp.any(x.assimilate), "no foliage on inaugural day")
    plant, c, _ = cold.establish(state.plant, seed, f, params, site.geometry)
    daily = _record(state, day, fields, x, c)
    return _continue_state(plant, memory, pred, state, day), daily, pred


def advance(site, old, params, day, p, norm, *, signed=True, trace=False):
    """Run one occupied day using the original root and carbon processes."""
    if decoder.is_original(p):
        model = signed_rooted if signed else rooted_model
        return model.advance(site, old, params, day, p, norm, trace=trace)
    state = base.opening(site, old, day)
    roots = jnp.where(day.new_year, site.initial_roots, state.roots)
    memory, pred, fields = _forecast(site, state, roots, day, p, norm)
    checkify.check(
        _valid_prediction(memory, roots, pred),
        "invalid predicted profile or root support at {clock}",
        clock=day.end_clock,
    )
    if signed:
        x, f = _forcing(site, state, day, fields)
        plant, c = negative_gpp.carbon_step(state.plant, f, params, site.geometry)
        checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
        checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
        daily = _record(state, day, fields, x, c)
    else:
        plant, daily, x = base.living(site, state, params, day, fields)
    new = _continue_state(plant, memory, pred, state, day)
    return new, (daily, pred, x) if trace else daily


def scan(site, initial, params, encoded, p, norm, *, signed=True, trace=False, remat=False):
    if decoder.is_original(p):
        model = signed_rooted if signed else rooted_model
        return model.scan(site, initial, params, encoded, p, norm, trace=trace, remat=remat)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        _verified_texture(site, p)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified mineral root configuration",
    )

    def step(state, day):
        return advance(site, state, params, day, p, norm, signed=signed, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def hybrid_continue(site, state, params, days, p, norm, *, signed=True, trace=False, remat=False):
    """Continue without resetting memory or physical states between chunks."""
    return scan(site, state, params, encode(p, norm, days), p, norm, signed=signed, trace=trace, remat=remat)
