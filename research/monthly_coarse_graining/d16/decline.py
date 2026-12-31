"""Prescribed evergreen trees below the *source* C3 light/LAI gate.

The prescribed tile remains occupied when foliage coverage vanishes. No
phenological flushing, DGVM kill or repeated seed is triggered by zero LAI.
Use the full kernels where cohort arithmetic changes with the stock scale.
"""

import jax
import jax.numpy as jnp

from jax_orchidee.stomate import carbon_kernels as ck
from research.monthly_coarse_graining import compact_carbon as c
from research.monthly_coarse_graining import negative_gpp
from research.monthly_coarse_graining.carbon_pilot import Budget, biomass

# diffuco_trans_co2 2346, OK_LAIdev=False. Not a biomass cutoff.
LAI_GATE = 0.01
SLA = 0.0153


def tile(v):
    return jnp.stack((jnp.zeros_like(v), v))[None]


def occupied(stock, *, no_area=False):
    """PFT14 present with surviving wood. Never infer stock from area.

    Vmax 302–309 returns zero fractions if their sum is below min_stomate.
    The archived 231 native run has representable leaf stock but a flushed
    LAI product. Require *both* the missing area and the binary64 scale of
    that product. An ordinary positive stock with missing classes fails.
    """
    leaf = stock[0]
    total = jnp.sum(stock[17:])
    empty = (total == 0) & no_area & (leaf < jnp.finfo(stock.dtype).tiny / SLA)
    cohorts = jnp.where(leaf > 0, (jnp.abs(total - 1.0) < 1e-10) | empty, total == 0.0)
    return jnp.all(jnp.isfinite(stock) & (stock >= 0)) & (stock[3] > 0.0) & cohorts


def inactive_day(stock, parts, vcmax25, residence):
    """Zero assimilation only. Full NPP, age, sequential turnover and Vmax.

    stomate_npp 383–386, 499–531, 544–672. Maintenance comes from
    reserves and only a negative pool receives a matching carbon credit.
    """
    present = jnp.array([[False, True]])
    tree = present[0]
    disabled = jnp.zeros(2, dtype=bool)
    zero = jnp.zeros((1, 2), dtype=stock.dtype)
    sla = jnp.array([0.0, SLA], dtype=stock.dtype)
    npp = ck.npp_closed_update(
        tile(stock[:12])[:, :, :, None],
        zero,
        jnp.zeros((1, 2, 12), dtype=stock.dtype),
        tile(parts),
        present,
        jnp.array([0.0, 0.28], dtype=stock.dtype),
        min_stomate=c.FLOOR,
    )
    ages = ck.npp_leaf_age_sla_age_update(
        npp.biomass,
        npp.biomass_before_alloc,
        npp.bm_alloc,
        tile(stock[13:17]),
        tile(stock[17:]),
        tile(stock[12]),
        present,
        tree,
        sla[None],
        sla[None],
        sla,
        sla,
        dt_days=1.0,
        min_stomate=c.FLOOR,
    )
    # lpj_gap 229–246, fixed residence. Only the mortality branch at
    # carbon_kernels 5071–5079 and 5114–5116 is active on this tile.
    dead = (1.0 / (365.0 * residence)) * npp.biomass
    live = npp.biomass - dead
    crit = jnp.array([1.0, 730.0], dtype=stock.dtype)
    # turn 577–658: run classes in source order. No aggregate survival
    # product at tiny mass. Zero is written only by the original arithmetic.
    live, litter, frac, _ = ck.turnover_leaf_age_fall(
        live,
        jnp.zeros_like(live),
        ages.leaf_age,
        ages.leaf_frac,
        jnp.zeros(1, dtype=stock.dtype),  # unused grass-only temperature
        is_tree=tree,
        natural=tree,
        ok_laidev=disabled,
        leafagecrit=crit,
    )
    live, litter, age = ck.turnover_tree_fruit_and_sapwood(
        live,
        litter,
        ages.age,
        is_tree=tree,
        tau_fruit=jnp.array([1.0, 90.0]),
        tau_sap=crit,
        ok_dgvm=False,
    )
    vmax = ck.vmax_step(
        leaf_age=ages.leaf_age,
        leaf_frac=frac,
        vcmax25=tile(vcmax25)[0],
        n_limfert=jnp.ones_like(zero),
        leaf_timecst=crit / 4,
        leafagecrit=crit,
        pheno_type=jnp.array([0, 1]),
        leaf_tab=jnp.array([0, 2]),
        ok_laidev=disabled,
        min_stomate=c.FLOOR,
    )
    new = jnp.concatenate((live[0, 1, :, 0], age[0, 1:2], vmax.leaf_age[0, 1], vmax.leaf_frac[0, 1]))
    before = npp.biomass_before_alloc[0, 1, :, 0]
    credit = jnp.where(before < 0, c.FLOOR - before, 0.0)
    transfers = Budget(
        npp.bm_alloc[0, 1, :, 0],
        jnp.zeros_like(parts).at[7].set(parts.sum()),
        credit,
        dead[0, 1, :, 0],
        litter[0, 1, :, 0],
        npp.resp_maint[0, 1],
        npp.resp_growth[0, 1],
        npp.npp[0, 1],
    )
    return new, transfers, vmax.vcmax[0, 1]


def depletion(state, forcing, params, geometry, *, project_lai=None):
    """Continue weather and resource memories even with no assimilating leaf."""
    v, slope, alloc, residence = params
    gpp, air, wet, temp, hum, aa, rr, uncut = c.fold(forcing, slope, geometry.root_weights)
    week = c.relax(state.moiavail_week, wet, 7, state.firstcall_season)
    soil_t = c.relax(state.tsoil_month, temp, 20, state.firstcall_season)
    soil_h = c.relax(state.soilhum_month, hum, 20, state.firstcall_season)
    month = c.relax(state.t2m_month, air, 20, state.firstcall_season)
    nt = jnp.sum(soil_t * geometry.nitrogen_weights)
    nh = jnp.sum(soil_h * geometry.nitrogen_weights)
    water = jnp.clip(week, 0.1, 1.0)
    nitrogen = jnp.clip(jnp.clip(nh, 0.5, 1.0) * jnp.clip(2 ** ((nt - 273.15 - 25.0) / 10.0), 0.1, 1.0), 0.1, 1.0)
    resource = jnp.minimum(water, nitrogen)
    parts = c.maintenance_parts(state.carbon[:12], aa, rr)
    new, budget, vcmax = inactive_day(state.carbon, parts, v, residence)
    lai = SLA * new[0]
    if project_lai is not None:
        lai = project_lai(lai)
    plant = c.CompactCarbonState(
        new,
        week,
        soil_t,
        soil_h,
        month,
        lai,
        vcmax,
        month - 273.15,
        state.height,
        1.0 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    agb, bgb = biomass(new)
    dead, turnover = budget.dead.sum(), budget.turnover.sum()
    live = new[:12].sum()
    balance = live - state.carbon[:12].sum() - budget.npp + dead + turnover
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in (*state[:-1], *forcing, params, *plant[:-1])]))
    valid = (
        finite
        & occupied(state.carbon, no_area=(state.lai == 0) & (state.vcmax == 0) & (state.veget == 0))
        & occupied(new, no_area=(plant.lai == 0) & (plant.vcmax == 0) & (plant.veget == 0))
        & (state.lai >= 0)
        & (state.lai <= LAI_GATE)
        & (jnp.abs(state.lai - SLA * state.carbon[0]) < 1e-10)
        & (jnp.abs(state.veget - (1 - jnp.exp(-state.lai))) < 1e-10)
        & (new[0] <= state.carbon[0])
        & (gpp == 0)
        & jnp.all(forcing.gpp == 0)
        & (jnp.min(forcing.vegstress) >= 0.0)
        & (jnp.max(forcing.vegstress) <= 1.0 + 2 * geometry.root_weights.size * c.EPS)
        & (jnp.min(forcing.shumdiag) >= 0.0)
        & (jnp.max(forcing.shumdiag) <= 1.0)
        & (v >= 0.0)
        & (alloc >= 0.0)
        & (alloc <= 0.8)
        & (residence > 0.0)
        & (state.height > 0.0)
        & jnp.all(jnp.isfinite(jnp.stack((agb, bgb, balance, resource, vcmax))))
    )
    return plant, c.CarbonDiagnostics(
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
        water,
        nitrogen,
        resource,
        gpp,
        valid,
        uncut,
        jnp.sum(forcing.gpp < 0),
    )


def carbon_step(state, forcing, params, geometry, *, project_lai=None):
    """Choose by LAI, not temperature, calendar, station or a future zero day."""
    args = state, forcing, params, geometry
    return jax.lax.cond(
        state.lai <= LAI_GATE,
        lambda x: depletion(*x, project_lai=project_lai),
        lambda x: negative_gpp.carbon_step(*x),
        args,
    )
