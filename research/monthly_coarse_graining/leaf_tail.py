"""Candidate source-closed tail for a positive, depleted evergreen PFT14 leaf stock.

The regular compact carbon path is unchanged. The additional branch is only
for non-DGVM constant-mortality PFT14, zero daily GPP and a positive leaf
stock crossing or below min_stomate. Zero/unrepresented leaf stocks and
other unsupported states remain rejected.
"""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import compact_carbon as carbon
from .carbon_pilot import HEART, SAP, Budget, biomass
from .compact_model import Daily, half_hour, reset
from .compact_prepare import Column
from .feedback import canopy

# Source turnover_leaf_age_fall uses the relative cancellation only for
# positive, represented leaf mass (>= sqrt(finfo(dtype).tiny)).
LEAF_FLOOR = carbon.FLOOR
C3_LAI_GATE = 0.01


def migrate(ages, frac):
    """stomate_vmax::vmax 197–310, including its guarded normalization."""
    ages = ages + (frac > LEAF_FLOOR).astype(ages.dtype)
    transfer = frac[:-1] / (730.0 / 4)
    leaving = jnp.append(transfer, 0.0)
    mass = frac + jnp.insert(transfer, 0, 0.0) - leaving
    active = transfer > LEAF_FLOOR
    mixed = ((frac[1:] - leaving[1:]) * ages[1:] + transfer * ages[:-1]) / jnp.where(active, mass[1:], 1.0)
    ages = jnp.concatenate((ages[:1], jnp.where(active, mixed, ages[1:])))
    mass = jnp.maximum(0.0, mass)
    total = mass.sum()
    valid = total > LEAF_FLOOR
    return ages, jnp.where(valid, mass / jnp.where(valid, total, 1.0), 0.0)


def day(state, parts, residence):
    """The source zero-GPP reserve branch and subsequent positive-leaf turnover.

    This routine receives maintenance demands and relies on the caller's
    explicit zero-GPP, positive represented leaf and occupied-static-PFT gates.
    It is not the general NPP routine.
    """
    stock, age, ages, frac = state[:12], state[12], state[13:17], state[17:]
    demand = parts.sum()
    allocation = jnp.zeros_like(stock)
    draw = jnp.eye(12, dtype=stock.dtype)[7] * demand
    before = stock - draw
    credit = jnp.where(before < 0.0, LEAF_FLOOR - before, 0.0)
    live = jnp.where(before < 0.0, LEAF_FLOOR, before)
    maintenance = demand - credit.sum()
    growth = jnp.zeros_like(maintenance)

    # npp_calc 570–588 updates fractions only above min_stomate.
    # On a zero-allocation day, leaf cohort ages remain unchanged in NPP.
    has_leaf = live[0] > LEAF_FLOOR
    frac = jnp.where(has_leaf, frac * before[0] / jnp.where(has_leaf, live[0], 1.0), frac)
    # lpj_gap gap 231–240, then turn 577–655. A positive tiny leaf
    # contributes the same proportional cohort loss as a larger leaf.
    dead = live / (365.0 * residence)
    live = live - dead
    risk = frac * jnp.where(ages > 365.0, jnp.minimum(0.99, (ages / 730.0) ** 4 / 730.0), 0.0)
    prefix = jnp.cumprod(1.0 - risk)
    loss = risk * jnp.insert(prefix[:-1], 0, 1.0)
    turnover = jnp.zeros_like(live)
    idx = jnp.array([0, 5, 6])
    turnover = turnover.at[idx].set(live[idx] * loss.sum())
    turnover = turnover.at[6].add((live[6] - turnover[6]) / 90.0)
    live = live - turnover
    positive = (live[0] > 0.0) & (prefix[-1] > 0.0)
    frac = jnp.where(positive, (frac - loss) / jnp.where(positive, prefix[-1], 1.0), 0.0)

    # turn 841–925 applies fruit turnover, wood conversion and tree age.
    sap, heart = jnp.array(SAP), jnp.array(HEART)
    hw = live[heart].sum()
    conv = live[sap] / 730.0
    live = live.at[sap].add(-conv).at[heart].add(conv)
    new_hw = live[heart].sum()
    age = age + 1.0 / 365.0
    age = jnp.where(new_hw > 0.0, age * hw / jnp.where(new_hw > 0.0, new_hw, 1.0), age)
    ages, frac = migrate(ages, frac)
    new = jnp.concatenate((live, age[None], ages, frac))
    return new, Budget(allocation, draw, credit, dead, turnover, maintenance, growth, -maintenance)


def represented_stock(values):
    """The tiny-leaf extension keeps every other original stock assertion."""
    cutoff = jnp.sqrt(jnp.finfo(values.dtype).tiny)
    return (
        jnp.all(jnp.isfinite(values))
        & jnp.all(values >= 0.0)
        & (values[0] >= cutoff)
        & (values[3] > 0.0)
        & (jnp.abs(jnp.sum(values[17:]) - 1.0) < 1e-10)
    )


def tail_step(state, forcing, params, geometry):
    vcmax25, slope, alloc_min, residence = params
    gpp, t2m, wet, soil_t, soil_h, air_coeff, root_coeff, uncut = carbon.fold(forcing, slope, geometry.root_weights)
    week = carbon.relax(state.moiavail_week, wet, 7, state.firstcall_season)
    tsoil_month = carbon.relax(state.tsoil_month, soil_t, 20, state.firstcall_season)
    soilhum_month = carbon.relax(state.soilhum_month, soil_h, 20, state.firstcall_season)
    t2m_month = carbon.relax(state.t2m_month, t2m, 20, state.firstcall_season)
    nitrogen_t = jnp.sum(tsoil_month * geometry.nitrogen_weights)
    nitrogen_h = jnp.sum(soilhum_month * geometry.nitrogen_weights)
    limit_w = jnp.clip(week, 0.1, 1.0)
    limit_n = jnp.clip(
        jnp.clip(nitrogen_h, 0.5, 1.0) * jnp.clip(2 ** ((nitrogen_t - 273.15 - 25.0) / 10.0), 0.1, 1.0), 0.1, 1.0
    )
    resource = jnp.minimum(limit_w, limit_n)
    parts = carbon.maintenance_parts(state.carbon[:12], air_coeff, root_coeff)
    new, budget = day(state.carbon, parts, residence)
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
    # Every original boundary remains, except the source-proven positive leaf
    # range below min_stomate. Further restrict to a zero-GPP depleted canopy,
    # consistent entry vegetation, positive represented stocks and normalized
    # leaf fractions. Never admit exact zero or the signed daily-GPP branch.
    valid = (
        finite
        & represented_stock(state.carbon)
        & represented_stock(new)
        & (gpp == 0.0)
        & (new[0] <= LEAF_FLOOR)
        & (state.lai <= C3_LAI_GATE)
        & (jnp.abs(state.veget - (1 - jnp.exp(-state.lai))) < 1e-10)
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
        gpp - jnp.minimum(parts.sum(), 0.8 * gpp),
        valid,
        uncut,
        jnp.sum(forcing.gpp < 0.0),
    )


def carbon_step(state, forcing, params, geometry):
    """Ordinary exact path, plus source-validated positive near-zero leaf branch."""

    def ordinary(_):
        plant, diag = carbon.carbon_step(state, forcing, params, geometry)
        # The usual branch supplies the actual end stock. Only a positive
        # crossing can select the separate zero-GPP tail recomputation.
        crosses = (plant.carbon[0] > 0.0) & (plant.carbon[0] <= LEAF_FLOOR) & (diag.gpp == 0.0)
        return jax.lax.cond(
            crosses, lambda _: tail_step(state, forcing, params, geometry), lambda _: (plant, diag), None
        )

    return jax.lax.cond(
        state.carbon[0] > LEAF_FLOOR, ordinary, lambda _: tail_step(state, forcing, params, geometry), None
    )


def advance(site, state, params, day_inputs, *, trace=False):
    """Original physical half-hours and checks plus the candidate carbon transition."""
    checkify.check(state.clock + 48 == day_inputs.end_clock, "non-consecutive source clock")
    state = jax.lax.cond(day_inputs.new_year, lambda s: reset(site, s, day_inputs.air.pb[0]), lambda s: s, state)

    rows = None

    def step(fast, data):
        air, row = data
        return half_hour(site, state.plant, fast, air, state.inundation, None, None, row, trace=trace)

    fast, (forcing, ledger, detail) = jax.lax.scan(step, state.fast, (day_inputs.air, rows))
    plant, c = carbon_step(state.plant, forcing, params, site.geometry)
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
        day_inputs.end_clock,
    )
    new = Column(fast, plant, state.inundation, day_inputs.end_clock)
    return new, (daily, detail) if trace else daily


def integrate(site, initial, params, days, *, trace=False, remat=False):
    """Candidate continuous physical scan. Apply the unchanged checkify gateway."""
    if params.shape != (4,) or days.met.shape[1:] != (48, 13):
        raise ValueError("expected four physical parameters and 48 intervals")

    def step(state, day_inputs):
        return advance(site, state, params, day_inputs, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, days)
