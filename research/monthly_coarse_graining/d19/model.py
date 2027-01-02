"""One autonomous D19 day. D17 opening, inlet, establishment and carbon semantics."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import bridge_cold_model as cold
from .. import daily_boundary as net
from .. import large_model
from ..d16 import decline
from ..d17.model import Record, State, cpu_leaf_area, opening
from . import exchange


def advance(p, norm, site, old, params, seed, day):
    state = opening(site, old, day)
    x = exchange.exchange(p, norm, site, state, day)
    return finish(site, state, day, params, seed, x)


def finish(site, state, day, params, seed, x):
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
