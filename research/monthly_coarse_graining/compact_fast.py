"""Physical compact PFT14 column with scanned warm water and thermal solves.

The numeric argument and result packets are those of compact_model.integrate.
All other source transitions retain their original order and diagnostics.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import compact_carbon as carbon
from . import compact_heat_scan as heat
from . import compact_surface as surface
from . import compact_water as water
from . import compact_water_scan
from .compact_model import Daily, Ledger, exchange_step
from .compact_prepare import Column, Fast, moisture, reset


def _water_step(config, state, exchange):
    """Physical arm of compact_water.step with its two CWRR solves replaced."""
    # The shared source water step does not accept a physical-solve provider.
    # Keep this physical branch in source order and reuse its boundary helpers.
    store, intercepted, ground = water.interception(config, state, exchange)
    frac_bare = 1.0 - exchange.veget
    ae = water.split_evaporation(state, exchange.bare, frac_bare)
    sink = water.uptake(state.soil.us, exchange.transpir)
    net = ground - ae
    mc, runoff, drain, under, tmc, dummy, bottom = compact_water_scan.physical(
        config, state, exchange, ae, ground, sink, frac_bare
    )
    feasible = jnp.all(jnp.isfinite(mc) & (mc > 0.0))
    soil, humrel, growth, aggregate, shum = water.moisture_diagnostics(config, mc, state.soil.roots, under)
    litter, wilt, residual, field = water._litter(config, mc)
    limit = water._bare_limit(tmc, dummy, bottom, exchange.potential, frac_bare, litter, wilt, residual, under)
    wet_litter = jnp.clip((litter - wilt) / (field - wilt), 0.0, 1.0)
    transpiration = sink.sum()
    balance = jnp.dot(water.weights(config.dz), mc - state.soil.mc) - net + transpiration + runoff + drain
    canopy_balance = store - state.store + exchange.wet + ground - exchange.rain
    return water.WaterState(soil, store, limit, ae), water.WaterOutput(
        ground=ground,
        intercepted=intercepted,
        ae=ae,
        sink=sink,
        transpiration=transpiration,
        runoff=runoff,
        drain=drain,
        humrel=humrel,
        growth=growth,
        litter=litter,
        soil_wet_litter=wet_litter,
        mc_layh=aggregate.mc_layh[0],
        mcl_layh=aggregate.mcl_layh[0],
        soilmoist=aggregate.soilmoist[0],
        shumdiag=shum.shumdiag[0],
        shumdiag_perma=shum.shumdiag_perma[0],
        under=under,
        feasible=feasible & jnp.isfinite(limit),
        virtual_budget=tmc - dummy - bottom,
        balance=balance,
        canopy_balance=canopy_balance,
    )


def _half_hour(site, plant, old, air, inundation, factors, water_step, *, trace=False):
    """Physical source half-hour with the selected water and heat providers."""
    aero, x, e = exchange_step(site, plant, old, air, inundation)
    flux = water.WaterExchange(
        air.precip_rain, e.wet, e.bare, e.transpir, e.evapot, e.evapot_penm, plant.veget, plant.lai
    )
    column, w = water_step(site.water, old.soil, flux)

    def pft(v):
        return jnp.stack((jnp.zeros_like(v), v))[None]

    s = surface.compact_surface_step(
        pft(plant.veget),
        site.heat.veget_max,
        pft(plant.lai),
        pft(plant.height),
        air.zlev[None],
        air.temp_air[None],
        air.pb[None],
        aero.u[None],
        aero.v[None],
        site.surface,
        snowdz=site.snow["snowdz"],
    )
    t = heat.compact_heat_step(
        old.thermal,
        moisture(w.shumdiag_perma, w.mc_layh, w.mcl_layh, w.soilmoist),
        e.temp_sol[None],
        air.pb[None],
        site.heat,
        **site.snow,
        factors=factors,
    )
    new = Fast(column, t.next_state, s.next_state, e.temp_sol, e.qsurf, x.rstruct, w.humrel)
    checkify.check(
        w.feasible & (e.temp_sol > 273.15) & (e.snow == 0.0) & (e.flood == 0.0), "unsupported water/energy transition"
    )
    forcing = carbon.CompactCarbonForcing(x.gpp, air.temp_air, w.growth, t.next_state.stempdiag[0], w.shumdiag)
    ledger = Ledger(
        w.balance,
        w.canopy_balance,
        e.water_residual,
        e.energy_residual,
        (old.humrel > 1.0e-8) & (air.swdown > 1.0e-8),
        jnp.sum(column.soil.roots > 0.0),
        jnp.min(t.next_state.ptn),
        w.runoff,
        w.drain,
    )
    diagnostic = (aero, x, e, w, t, s, column, inundation) if trace else None
    return new, (forcing, ledger, diagnostic)


def _advance(site, state, params, day, factors, water_step, *, trace=False):
    """The compact_model.advance physical daily arm and source checks."""
    checkify.check(state.clock + 48 == day.end_clock, "non-consecutive source clock")
    state = jax.lax.cond(day.new_year, lambda q: reset(site, q, day.air.pb[0]), lambda q: q, state)

    def step(fast, air):
        return _half_hour(site, state.plant, fast, air, state.inundation, factors, water_step, trace=trace)

    fast, (forcing, ledger, detail) = jax.lax.scan(step, state.fast, day.air)
    plant, c = carbon.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(c.valid, "unsupported daily plant transition")
    checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    peaks = jax.tree.map(lambda x: jnp.max(jnp.abs(x)), ledger)
    summary = peaks._replace(
        heat_min=jnp.min(ledger.heat_min),
        water_available=jnp.sum(ledger.water_available),
        active_roots=ledger.active_roots[-1],
        runoff=jnp.sum(ledger.runoff),
        drainage=jnp.sum(ledger.drainage),
    )
    checkify.check(
        (summary.soil < 1e-8) & (summary.canopy < 1e-8) & (summary.evaporation < 1e-8) & (summary.energy < 1e-7),
        "water or energy imbalance",
    )
    daily = Daily(
        obs,
        c,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        state.inundation,
        day.end_clock,
    )
    return Column(fast, plant, state.inundation, day.end_clock), (daily, detail) if trace else daily


def integrate(site, initial, params, days, *, remat=False, water_scan=True):
    """Advance the source physical column with the warm scanned heat solver.

    ``water_scan=False`` uses the original full physical water step. Both
    keyword options are static JAX choices. The input and output are the
    physical compact model's numeric packets. Call through checkify and
    handle its error before using results.
    """
    if params.shape != (4,) or days.met.shape[1:] != (48, 13):
        raise ValueError("expected four physical parameters and 48 intervals")
    water_step = _water_step if water_scan else water.step
    factors = heat.prepare_factors(site.heat)

    def step(state, day):
        return _advance(site, state, params, day, factors, water_step)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, days)
