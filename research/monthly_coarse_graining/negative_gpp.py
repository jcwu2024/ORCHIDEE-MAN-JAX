"""Candidate occupied PFT14 daily carbon step for source-signed GPP.

The original compact path owns every nonnegative day. The distinct negative
branch uses the source reserve charge and zero allocatable biomass, retaining
the ordinary stock domain and every other compact daily validity assertion.
"""

import jax
import jax.numpy as jnp

from . import compact_carbon as carbon
from .carbon_pilot import biomass, day
from .feedback import canopy


def negative_day(state, gpp, parts, resource, params):
    """npp_calc 383–386, 499–530: signed reserve debit, no allocation.

    Apply the reserve debit before reusing the ordinary zero-allocation
    turnover, floor-credit, and leaf-age machinery. That call accordingly
    receives zero incremental allocatable carbon and zero remaining demand.
    The returned budget restores the original signed GPP and full demand.
    """
    demand = parts.sum()
    debit = gpp - demand
    shifted = state.at[7].add(debit)
    zero_inputs = jnp.concatenate((jnp.zeros(13, dtype=state.dtype), resource[None]))
    new, budget = day(shifted, zero_inputs, params)
    maintenance = demand - budget.credit.sum()
    return new, budget._replace(
        draw=jnp.zeros_like(parts).at[7].set(-debit),
        maintenance=maintenance,
        npp=gpp - budget.growth - maintenance,
    )


def _negative_step(state, forcing, params, geometry, folded):
    vcmax25, _, alloc_min, residence = params
    gpp, t2m, wet, soil_t, soil_h, air_coeff, root_coeff, uncut = folded
    week = carbon.relax(state.moiavail_week, wet, 7, state.firstcall_season)
    tsoil_month = carbon.relax(state.tsoil_month, soil_t, 20, state.firstcall_season)
    soilhum_month = carbon.relax(state.soilhum_month, soil_h, 20, state.firstcall_season)
    t2m_month = carbon.relax(state.t2m_month, t2m, 20, state.firstcall_season)
    nitrogen_t = jnp.sum(tsoil_month * geometry.nitrogen_weights)
    nitrogen_h = jnp.sum(soilhum_month * geometry.nitrogen_weights)
    limit_w = jnp.clip(week, 0.1, 1.0)
    limit_n = jnp.clip(
        jnp.clip(nitrogen_h, 0.5, 1.0) * jnp.clip(2 ** ((nitrogen_t - 273.15 - 25.0) / 10.0), 0.1, 1.0),
        0.1,
        1.0,
    )
    resource = jnp.minimum(limit_w, limit_n)
    parts = carbon.maintenance_parts(state.carbon[:12], air_coeff, root_coeff)
    new, budget = negative_day(state.carbon, gpp, parts, resource, jnp.stack((alloc_min, residence)))
    lai, vcmax = canopy(new, vcmax25)
    plant = carbon.CompactCarbonState(
        new,
        week,
        tsoil_month,
        soilhum_month,
        t2m_month,
        lai,
        vcmax,
        t2m_month - 273.15,
        state.height,
        1 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    agb, bgb = biomass(new)
    dead, turnover = budget.dead.sum(), budget.turnover.sum()
    live = new[:12].sum()
    balance = live - state.carbon[:12].sum() - budget.npp + dead + turnover
    finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in (*state[:-1], *forcing, params)]))
    upper = 1.0 + 2 * geometry.root_weights.size * carbon.EPS
    valid = (
        finite
        & carbon._valid_stock(state.carbon)
        & carbon._valid_stock(new)
        & (gpp < 0.0)
        & (jnp.min(forcing.vegstress) >= 0.0)
        & (jnp.max(forcing.vegstress) <= upper)
        & (jnp.min(forcing.shumdiag) >= 0.0)
        & (jnp.max(forcing.shumdiag) <= 1.0)
        & (vcmax25 >= 0.0)
        & (alloc_min >= 0.0)
        & (alloc_min <= 0.8)
        & (residence > 0.0)
        & (state.height > 0.0)
        & (jnp.abs(state.lai - 0.0153 * state.carbon[0]) < 1e-10)
        & jnp.all(jnp.isfinite(jnp.stack((agb, bgb, balance, resource, vcmax))))
    )
    return plant, carbon.CarbonDiagnostics(
        gpp,
        budget.npp,
        agb,
        bgb,
        budget.maintenance,
        budget.growth,
        dead,
        turnover,
        live,
        balance,
        wet,
        limit_w,
        limit_n,
        resource,
        jnp.zeros_like(gpp),
        valid,
        uncut,
        jnp.sum(forcing.gpp < 0.0),
    )


def carbon_step(state, forcing, params, geometry):
    """Retain signed folded GPP; independently admit only source negative days."""
    folded = carbon.fold(forcing, params[1], geometry.root_weights)
    return jax.lax.cond(
        folded[0] < 0.0,
        lambda _: _negative_step(state, forcing, params, geometry, folded),
        lambda _: carbon.carbon_step(state, forcing, params, geometry),
        operand=None,
    )
