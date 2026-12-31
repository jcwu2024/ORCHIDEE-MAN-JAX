"""D17 forward. The Compact-aligned retained carbon/establishment/clock calls match D16."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import bridge_cold_model as cold
from .. import compact_carbon, compact_water, large_model
from .. import daily_boundary as net
from .. import daily_reduced as base
from ..d16 import decline
from . import exchange, network


class State(NamedTuple):
    plant: compact_carbon.CompactCarbonState
    boundary: exchange.Boundary
    inundation: object
    clock: object


class Record(NamedTuple):
    obs: object
    clock: object
    balance: object
    active: object
    supplied: object
    root_support: object
    limited: object
    controls: object


def begin(start):
    """Project the actual Compact restart BEFORE annual firstcall, only once."""
    column = start.column
    f = column.fast
    soil = f.soil.soil
    boundary = exchange.Boundary(
        soil.mc,
        soil.roots,
        soil.us,
        f.soil.store,
        f.thermal.ptn[0, :, 1],
        f.ground_temperature,
        f.humrel,
        f.qsurf,
        start.liquid,
        start.frozen,
        start.snow,
    )
    return State(column.plant, boundary, column.inundation, column.clock)


def check_start(site, state, params):
    b = state.boundary
    checkify.check(compact_water.texture_matches(site.water, site.heat.njsc), "unverified texture")
    checkify.check(
        (state.clock >= 0)
        & (state.clock % 48 == 0)
        & jnp.all(jnp.isfinite(params))
        & (b.surface > 0)
        & (b.ptn.min() > 0)
        & jnp.all(jnp.isfinite(b.ptn))
        & (b.qsurf >= 0)
        & jnp.all(b.mc > 0)
        & jnp.all(b.us >= 0)
        & (jnp.abs(b.us.sum() - b.humrel) < 1e-10)
        & jnp.isfinite(state.inundation)
        & jnp.all((b.frozen >= 0) & (b.frozen <= 1))
        & jnp.all((b.liquid > 0) & (b.liquid <= b.mc + 1e-12))
        & (b.snow >= 0)
        & jnp.isfinite(b.snow),
        "restart, snow or clock",
    )
    for roots in (b.roots, site.initial_roots):
        checkify.check(
            (roots[0] == 0) & jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1.0) < 1e-8),
            "initial roots",
        )


def opening(site, old, day):
    """Compact firstcall retains previous q, h and us, even when resetting root support."""
    checkify.check(
        (old.clock + 48 == day.end_clock) & (day.new_year == (old.clock % 17520 == 0)) & (day.end_clock <= 876000),
        "nonconsecutive source at {clock}",
        clock=day.end_clock,
    )

    def annual(state):
        new = base.annual(site, state)
        return new._replace(boundary=new.boundary._replace(roots=site.initial_roots))

    return jax.lax.cond(day.new_year & (old.clock > 0), annual, lambda x: x, old)


def cpu_leaf_area(area):
    """Match the CPU teacher's underflow of SLA times residual leaf carbon.

    The CPU can flush an FP64 subnormal product, even when the *stock*
    remains normal. Apply this only to the derived, inactive LAI. Preserve
    biomass, all cohort checks and all non-subnormal values.
    """
    subnormal = (area > 0) & (area < jnp.finfo(area.dtype).tiny)
    return jnp.where(subnormal, jnp.zeros_like(area), area)


def advance(p, norm, site, old, params, seed, day):
    state = opening(site, old, day)
    x = exchange.exchange(p, norm, site, state, day)
    inlet = net.inlet(x.fields, state.boundary.humrel, state.boundary.qsurf)
    photo, forcing = large_model._forcing(site, state, day, inlet)

    def establish():
        cold.check_origin(state, day)
        checkify.check(~photo.assimilate.any(), "photosynthesis before establishment")
        return cold.establish(state.plant, seed, forcing, params, site.geometry)[:2]

    plant, c = jax.lax.cond(
        state.clock == 0,
        establish,
        lambda: decline.carbon_step(state.plant, forcing, params, site.geometry, project_lai=cpu_leaf_area),
    )
    checkify.check(c.valid & (jnp.abs(c.balance) < 1e-8), "carbon transition at {clock}", clock=day.end_clock)
    checkify.check(jnp.isfinite(state.inundation), "inundation")
    after = State(plant, x.end, state.inundation, day.end_clock)
    obs = jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth))
    record = Record(
        obs,
        day.end_clock,
        jnp.append(x.residuals, jnp.abs(c.balance)),
        photo.assimilate,
        inlet.humrel > 1e-8,
        x.end.roots > 0,
        x.limited,
        jnp.stack((state.inundation, inlet.humrel[0], inlet.qsurf[0], x.end.humrel, x.end.qsurf, plant.lai)),
    )
    return after, record, x


def integrate(p, norm, site, state, params, seed, days, *, states=False):
    """Independent forward simulation. Continue the returned state at any day boundary."""
    check_start(site, state, params)
    encoded = network.atmosphere(p, norm, days)

    def step(old, day):
        end, report, _ = advance(p, norm, site, old, params, seed, day)
        return end, (report, end) if states else report

    return jax.lax.scan(step, state, encoded)
