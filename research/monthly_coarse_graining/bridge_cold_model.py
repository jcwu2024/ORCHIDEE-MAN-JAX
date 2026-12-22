"""Cold first day, followed by the unchanged strict B15 and compact scans."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import carbon_pilot as pilot
from . import compact_carbon as cc
from . import compact_model as physics
from . import daily_boundary as net
from . import daily_reduced as base
from . import rooted_boundary as decoder
from . import rooted_model as hybrid
from .feedback import canopy


def check_origin(state, day):
    checkify.check((state.clock == 0) & (day.end_clock == 48) & day.new_year, "expected the first noleap day")
    checkify.check(
        (state.plant.lai == 0)
        & (state.plant.veget == 1)
        & state.plant.firstcall_season
        & jnp.all(state.plant.carbon == 0)
        & (state.plant.height > 0),
        "expected an empty imposed PFT14",
    )
    checkify.check(jnp.isfinite(state.inundation), "cold inundation")


def establish(state, seed, forcing, params, geometry):
    """First day only. No photosynthesis/maintenance before prescribe at midnight.

    Uses STOMATE's own first-interval temperature memories, half-hour integrals,
    and precomputed prescribe stocks. The latter enter after the subdaily fold.
    The CO2_TO_BM source is a separate input to the live-carbon ledger.
    """
    vc, slope, alloc, res = params
    gpp, t2m, wet, soil_t, soil_h, a, r, uncut = cc.fold(forcing, slope, geometry.root_weights)
    week = cc.relax(state.moiavail_week, wet, 7, state.firstcall_season)
    temp = cc.relax(state.tsoil_month, soil_t, 20, state.firstcall_season)
    soil = cc.relax(state.soilhum_month, soil_h, 20, state.firstcall_season)
    air = cc.relax(state.t2m_month, t2m, 20, state.firstcall_season)
    nt = jnp.sum(temp * geometry.nitrogen_weights)
    nh = jnp.sum(soil * geometry.nitrogen_weights)
    limit_w = jnp.clip(week, 0.1, 1.0)
    limit_n = jnp.clip(jnp.clip(nh, 0.5, 1.0) * jnp.clip(2 ** ((nt - 273.15 - 25.0) / 10.0), 0.1, 1.0), 0.1, 1.0)
    resource = jnp.minimum(limit_w, limit_n)
    charges = cc.maintenance_parts(state.carbon[:12], a, r)
    checkify.check(
        jnp.all(forcing.gpp == 0) & jnp.all(charges == 0) & jnp.all(state.carbon == 0), "cold pre-prescribe flux"
    )
    checkify.check(
        cc._valid_stock(seed) & jnp.all(seed[12:17] == 0) & (seed[17] == 1.0) & jnp.all(seed[18:] == 0),
        "prescribed first cohort",
    )
    new, b = pilot.day(seed, jnp.concatenate((gpp[None], charges, resource[None])), jnp.stack((alloc, res)))
    lai, vmax = canopy(new, vc)
    plant = cc.CompactCarbonState(
        new, week, temp, soil, air, lai, vmax, air - 273.15, state.height, 1 - jnp.exp(-lai), jnp.asarray(False)
    )
    agb, bgb = pilot.biomass(new)
    dead, turnover = b.dead.sum(), b.turnover.sum()
    live = new[:12].sum()
    balance = live - state.carbon[:12].sum() - seed[:12].sum() - b.npp + dead + turnover
    upper = 1.0 + 2 * geometry.root_weights.size * cc.EPS
    valid = (
        jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in (*state, *forcing, *plant, params)]))
        & cc._valid_stock(new)
        & (jnp.min(forcing.vegstress) >= 0)
        & (jnp.max(forcing.vegstress) <= upper)
        & (jnp.min(forcing.shumdiag) >= 0)
        & (jnp.max(forcing.shumdiag) <= 1)
        & (vc >= 0)
        & (alloc >= 0)
        & (alloc <= 0.8)
        & (res > 0)
        & (state.height > 0)
        & (state.lai == 0)
        & jnp.all(jnp.isfinite(jnp.stack((agb, bgb, balance, resource, vmax))))
    )
    checkify.check(valid & (b.npp == 0) & (jnp.abs(balance) < 1e-8), "cold carbon transition")
    diag = cc.CarbonDiagnostics(
        gpp,
        b.npp,
        agb,
        bgb,
        b.maintenance,
        b.growth,
        dead,
        turnover,
        live,
        balance,
        wet,
        limit_w,
        limit_n,
        resource,
        gpp,
        valid,
        uncut,
        jnp.sum(forcing.gpp < 0),
    )
    obs = jnp.stack((gpp, b.npp, agb, bgb, b.maintenance, b.growth))
    return plant, diag, obs


def first_wind(air):
    """DIM2 1155–1179. Missing restart z0=val_exp applies to wind only, exactly once.

    Present the already lowered first observation at scalar height, so the
    shared compact kernel applies no second height change. Keep z0m for drag.
    The neural encoder still sees the unmodified observation-height sequence.
    """

    def lower(x):
        first = x[0] * jnp.log(air.zlev[0] / 999999.0) / jnp.log(air.zlevuv[0] / 999999.0)
        return x.at[0].set(first)

    return air._replace(u=lower(air.u), v=lower(air.v), zlevuv=air.zlevuv.at[0].set(air.zlev[0]))


def physical_first(site, column, params, seed, day):
    """No annual restart at k=0. The first full step is exposed for audit."""
    check_origin(column, day)

    def step(fast, air):
        end, (forcing, ledger, _) = physics.half_hour(
            site, column.plant, fast, air, column.inundation, None, None, None
        )
        return end, (forcing, ledger, end)

    fast, (forcing, ledger, history) = jax.lax.scan(step, column.fast, first_wind(day.air))
    plant, c, obs = establish(column.plant, seed, forcing, params, site.geometry)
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
        "cold water or energy imbalance",
    )
    daily = physics.Daily(
        obs,
        c,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        column.inundation,
        day.end_clock,
    )
    end = physics.Column(fast, plant, column.inundation, day.end_clock)
    return end, daily, jax.tree.map(lambda x: x[0], history)


def hybrid_first(site, column, params, seed, day, p, norm):
    """Run the frozen encoder, recurrent update and root uptake from the first morning."""
    check_origin(column, day)
    state = hybrid.begin(p, column)
    code = net.encode(p, norm, net.atmosphere(day))
    features = net.dawn(site, state.plant, state.inundation, day.new_year)
    entering = state.roots
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (entering[0] == 0.0)
        & jnp.all(entering >= 0.0)
        & (jnp.abs(entering.sum() - 1.0) < 1e-8),
        "cold root geometry",
    )
    memory, pred = decoder.decode(p, norm, state.memory, entering, state.humrel, features, code, day.air.qair)
    y = pred.end
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(y.qsurf))
        & jnp.all(y.qsurf >= 0.0)
        & jnp.all(jnp.isfinite(y.humrel))
        & jnp.all(jnp.isfinite(pred.logit))
        & jnp.all(pred.roots >= 0)
        & (jnp.abs(pred.roots.sum() - 1.0) < 1.0e-10)
        & jnp.all((entering != 0.0) | (pred.roots == 0.0)),
        "cold root support or profile",
    )
    f = net.inlet(y, state.humrel, state.qsurf)
    x = base.evaluate(site, state.plant, day.air, state.inundation, f.humrel, f.qsurf)
    checkify.check(~jnp.any(x.assimilate), "no foliage on inaugural day")
    forcing = cc.CompactCarbonForcing(x.gpp, day.air.temp_air, f.growth, f.stempdiag, f.shumdiag)
    plant, c, obs = establish(state.plant, seed, forcing, params, site.geometry)
    daily = base.Record(
        obs,
        c,
        state.inundation,
        day.end_clock,
        x.assimilate.sum(),
        jnp.sum((f.humrel > 1e-8) & (day.air.swdown > 1e-8)),
        jnp.mean(f.humrel),
        jnp.sum(x.gsmean),
        jnp.min(f.qsurf),
        jnp.min(f.stempdiag),
    )
    end = hybrid.State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
    return end, daily, pred


def hybrid_continue(site, state, params, days, p, norm):
    """Keep hidden state across every year, including 1962→1963."""
    return hybrid.scan(site, state, params, hybrid.encode(p, norm, days), p, norm)
