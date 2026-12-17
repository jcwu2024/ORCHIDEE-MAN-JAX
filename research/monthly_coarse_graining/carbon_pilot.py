"""Conditional PFT14 JAX pilot. Only the occupied, evergreen, zero-translocation branch.

Single site primitives, mapped across sites by vmap. State layout is 12 stocks
in paper order, internal age (years), 4 leaf ages (days), 4 fractions.
Daily inputs are GPP, 12 raw maintenance demands and the W/N resource factor.
See CARBON_PILOT.md for scope, initialization and Fortran references.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

SAP = (1, 2, 8, 9)
HEART = (3, 4, 10, 11)
FLOOR = 1e-8


class Budget(NamedTuple):
    allocation: jax.Array
    draw: jax.Array
    credit: jax.Array
    dead: jax.Array
    turnover: jax.Array
    maintenance: jax.Array
    growth: jax.Array
    npp: jax.Array


def fractions(leaf, age, resource, alloc_min):
    """stomate_alloc.f90 alloc 624–817. Retain the signed residual."""
    lai = 0.0153 * leaf
    light = jnp.maximum(0.1, jnp.exp(-0.5 * lai))
    sap = 1.05 * resource / (2 * light + resource)
    root = jnp.maximum(0.15, 1.05 * light / (light + 2 * resource))
    foliage = jnp.clip(1 - root - sap, 0.2, 0.5)
    root = 1 - foliage - sap
    sap = jnp.where(lai > 12, sap + foliage, sap)
    foliage = jnp.where(lai > 12, 0.0, foliage)
    above = alloc_min + (0.8 - alloc_min) * (1 - jnp.exp(-age / 5))
    stem = sap * above
    return (
        0.975
        * jnp.array(
            [foliage, stem * 0.7, sap * (1 - above), 0.0, 0.0, root, 0.0, 0.0, stem * 0.25, stem * 0.05, 0.0, 0.0]
        )
        + jnp.eye(12)[6] * 0.025
    )


def migrate(ages, frac):
    """stomate_vmax.f90 vmax 197–310. Age only represented cohorts."""
    ages = ages + (frac > FLOOR).astype(ages.dtype)
    transfer = frac[:-1] / (730.0 / 4)
    leaving = jnp.append(transfer, 0.0)
    mass = frac + jnp.insert(transfer, 0, 0.0) - leaving
    active = transfer > FLOOR
    mixed = ((frac[1:] - leaving[1:]) * ages[1:] + transfer * ages[:-1]) / jnp.where(active, mass[1:], 1.0)
    ages = jnp.concatenate((ages[:1], jnp.where(active, mixed, ages[1:])))
    mass = jnp.maximum(0.0, mass)
    return ages, mass / mass.sum()


def day(state, forcing, params):
    """StomateLpj 1095–1118, 1237–1268, 1552–1559. One noleap day."""
    stock, age, ages, frac = state[:12], state[12], state[13:17], state[17:]
    gpp, parts, resource = forcing[0], forcing[1:13], forcing[13]
    alloc_min, residence = params
    # npp_calc 332–387, 447–530. A zero-GPP day charges reserves alone.
    demand = parts.sum()
    cost = jnp.minimum(demand, 0.8 * gpp)
    draw = jnp.where(gpp > 0, (demand - cost) * parts / jnp.where(demand > 0, demand, 1.0), jnp.eye(12)[7] * demand)
    gross = fractions(stock[0], age, resource, alloc_min) * (gpp - cost)
    growth = 0.28 * jnp.where(gross > 0, gross, 0.0).sum()
    allocation = jnp.where(gross > 0, gross * 0.72, gross)
    old = stock - draw
    prior = old + allocation
    credit = jnp.where(prior < 0, FLOOR - prior, 0.0)
    live = jnp.where(prior < 0, FLOOR, prior)
    maintenance = demand - credit.sum()
    # npp_calc 542–588, 644–652. The youngest class receives new tissue.
    fresh = allocation[0]
    masses = (frac * old[0]).at[0].add(fresh)
    active = (fresh > 0) & (masses[0] > 0)
    a0 = ages[0] * (masses[0] - fresh) / jnp.where(active, masses[0], 1.0)
    ages = ages.at[0].set(jnp.where(active, jnp.maximum(0.0, a0), ages[0]))
    frac = masses / live[0]
    # lpj_gap gap 220–284 and stomate_turnover turn 577–655, 841–921.
    dead = live / (365.0 * residence)
    live = live - dead
    risk = frac * jnp.where(ages > 365.0, jnp.minimum(0.99, (ages / 730.0) ** 4 / 730.0), 0.0)
    # Each cohort removes carbon from the remaining stock, including fruit.
    prefix = jnp.cumprod(1 - risk)
    loss = risk * jnp.insert(prefix[:-1], 0, 1.0)
    frac = (frac - loss) / prefix[-1]
    turnover = jnp.zeros_like(live)
    idx = jnp.array([0, 5, 6])
    turnover = turnover.at[idx].set(live[idx] * loss.sum())
    turnover = turnover.at[6].add((live[6] - turnover[6]) / 90.0)
    live = live - turnover
    heart = jnp.array(HEART)
    sap = jnp.array(SAP)
    hw = live[heart].sum()
    conv = live[sap] / 730.0
    live = live.at[sap].add(-conv).at[heart].add(conv)
    new_hw = live[heart].sum()
    age = (age + 1.0 / 365.0) * hw / jnp.where(new_hw > 0, new_hw, 1.0)
    ages, frac = migrate(ages, frac)
    result = jnp.concatenate((live, age[None], ages, frac))
    return result, Budget(allocation, draw, credit, dead, turnover, maintenance, growth, gpp - maintenance - growth)


def biomass(state):
    """AGB and BGB in Mg dry matter/ha. Fruit and reserve excluded."""
    return 0.02 * jnp.stack((state[jnp.array([0, 1, 3, 8, 10, 9, 11])].sum(), state[jnp.array([2, 4, 5])].sum()))


def simulate(initial, params, months, *, remat=False, daily_step=day):
    """One continuous scan. Each padded month has 31 slots with a validity flag.

    Return month-end states, mean daily AGB and BGB, and integrated NPP,
    maintenance, growth, gap mortality, turnover and floor credit.
    """

    def step(state, row):
        def active(s):
            after, budget = daily_step(s, row[:-1], params)
            flux = jnp.stack(
                (
                    budget.npp,
                    budget.maintenance,
                    budget.growth,
                    budget.dead.sum(),
                    budget.turnover.sum(),
                    budget.credit.sum(),
                )
            )
            return after, jnp.concatenate((biomass(after), flux))

        return jax.lax.cond(row[-1] > 0, active, lambda s: (s, jnp.zeros(8, dtype=s.dtype)), state)

    def month(state, rows):
        end, daily = jax.lax.scan(step, state, rows)
        total = daily.sum(0)
        # Count discrete valid days. The calendar flag has no tangent.
        return end, (end, total.at[:2].divide((rows[:, -1] > 0).sum()))

    return jax.lax.scan(jax.checkpoint(month) if remat else month, initial, months)[1]
