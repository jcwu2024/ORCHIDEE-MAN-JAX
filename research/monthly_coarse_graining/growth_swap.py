"""D4 process substitutions for the frozen cold-origin P3-M96 hybrid."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import bridge_cold_model as cold
from . import compact_carbon as carbon
from . import daily_boundary as boundary
from . import daily_reduced as base
from . import large_model, large_speed, negative_gpp, root_replay

ARMS = ("zero", "moisture", "moisture_roots", "supply", "qsurf", "temperature", "all")
PROCESS = (
    "humrel", "daylight_without_supply", "qsurf", "growth", "shumdiag_root",
    "stempdiag_root", "support", "active", "gs_sum", "limit_water", "limit_nitrogen",
    "resource", "live", "death", "turnover", "balance",
)


class Results(NamedTuple):
    record: base.Record
    process: object


def substitute(pred, truth, entering, arm):
    """Replace end fields and, for the routed arm, recompute root uptake."""
    use_moisture = (arm == 1) | (arm == 2) | (arm == 6)
    use_roots = (arm == 2) | (arm == 6)
    use_supply = (arm == 3) | (arm == 6)
    y = pred.end
    roots, h, growth = jax.lax.cond(
        use_roots,
        lambda: root_replay.day(entering, truth.shumdiag),
        lambda: (pred.roots, y.humrel, y.growth),
    )
    return roots, boundary.Fields(
        jnp.where(use_supply, truth.humrel, h),
        jnp.where((arm == 4) | (arm == 6), truth.qsurf, y.qsurf),
        jnp.where(use_supply, truth.growth, growth),
        jnp.where((arm == 5) | (arm == 6), truth.stempdiag, y.stempdiag),
        jnp.where(use_moisture, truth.shumdiag, y.shumdiag),
    )


def process(site, day, daily, fields, roots):
    c = daily.carbon
    return jnp.stack((
        jnp.mean(fields.humrel),
        jnp.sum((fields.humrel <= 1e-8) & (day.air.swdown > 1e-8)),
        jnp.mean(fields.qsurf),
        jnp.mean(fields.growth),
        jnp.mean(fields.shumdiag @ site.geometry.root_weights),
        jnp.mean(fields.stempdiag @ site.geometry.root_weights),
        jnp.sum(roots > 0),
        daily.active,
        daily.gs_sum,
        c.limit_w,
        c.limit_n,
        c.resource,
        c.live_carbon,
        c.death,
        c.turnover,
        c.balance,
    ))


def integrate(case, p, norm, teacher, arm, *, signed):
    """Same annual scan and first-day encoder shape as the independent forecast."""
    site, column, params, seed = case.site, case.column, case.params, case.seed
    warm_soil = jnp.all(site.heat.njsc == 2)
    for roots, tol in ((column.fast.soil.soil.roots, 1e-8), (site.initial_roots, 1e-10)):
        checkify.check(
            warm_soil & (roots[0] == 0) & jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1) < tol),
            "invalid initial or annual root geometry",
        )

    def advance(old, inputs, *, first=False):
        day, truth = inputs
        state = old if first else base.opening(site, old, day)
        entering = state.roots if first else jnp.where(day.new_year, site.initial_roots, state.roots)
        memory, pred, _ = large_model._forecast(site, state, entering, day, p, norm)
        checkify.check(
            large_model._valid_prediction(memory, entering, pred)
            & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in pred.end])),
            "invalid network boundary at {clock}", clock=day.end_clock,
        )
        roots, y = substitute(pred, truth, entering, arm)
        checkify.check(
            jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in y]))
            & jnp.all(y.qsurf >= 0) & jnp.all(y.humrel >= 0)
            & jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1) < 1e-8)
            & jnp.all((entering != 0) | (roots == 0)),
            "invalid substituted boundary at {clock}", clock=day.end_clock,
        )
        fields = boundary.inlet(y, state.humrel, state.qsurf)
        x, f = large_model._forcing(site, state, day, fields)
        if first:
            checkify.check(~jnp.any(x.assimilate), "no foliage on inaugural day")
            plant, c, _ = cold.establish(state.plant, seed, f, params, site.geometry)
        else:
            step = negative_gpp.carbon_step if signed else carbon.carbon_step
            plant, c = step(state.plant, f, params, site.geometry)
            checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
            checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance at {clock}", clock=day.end_clock)
        daily = large_model._record(state, day, fields, x, c)
        new = large_model.State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, roots)
        return new, Results(daily, process(site, day, daily, fields, roots))

    years = len(case.days.end_clock) // 365
    blocks, truth_blocks = jax.tree.map(
        lambda x: x.reshape((years, 365, *x.shape[1:])), (case.days, teacher)
    )
    first = jax.tree.map(lambda x: x[0, 0], blocks)
    cold.check_origin(column, first)
    code = boundary.encode(p, norm, boundary.atmosphere(first))
    encoded = base.Atmosphere(first.air, code, first.new_year, first.end_clock)
    state, inaugural = advance(
        large_model.begin(p, column), (encoded, jax.tree.map(lambda x: x[0, 0], truth_blocks)), first=True
    )
    first_suffix, first_truth = jax.tree.map(lambda x: x[0, 1:], (blocks, truth_blocks))
    state, tail = jax.lax.scan(advance, state, (large_model.encode(p, norm, first_suffix), first_truth))
    output = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), inaugural, tail)
    if years > 1:
        def year(previous, inputs):
            days, labels = inputs
            return jax.lax.scan(advance, previous, (large_model.encode(p, norm, days), labels))

        remainder = jax.tree.map(lambda x: x[1:], (blocks, truth_blocks))
        state, suffix = jax.lax.scan(year, state, remainder)
        output = jax.tree.map(
            lambda a, b: jnp.concatenate((a, b.reshape((-1, *b.shape[2:])))), output, suffix
        )
    large_speed._check_trajectory(case, state, output.record)
    return state, output
