"""Conditional and autonomous training from the empty 1961 PFT14 column."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import bridge_cold_model as cold
from . import daily_boundary as net
from . import projection_fit, rooted_boundary, rooted_model, signed_rooted


def conditional(p, norm, s, initial_roots, reset_roots, initial_h, year):
    """Prescribe the teacher canopy, retaining the cold-day root geometry.

    The inaugural day has the source year flag in s.plant but uses the roots
    from the empty physical column. Subsequent annual flags reset the roots
    to the ordinary year-start geometry. Humidity and hidden state carry
    through the entire trajectory.
    """
    if year.ndim != 1 or not year.size or initial_roots.shape != (11,) or reset_roots.shape != (11,):
        raise ValueError("expected root geometry and a nonempty year-flag sequence")
    checkify.check(year[0], "expected inaugural year flag")
    for roots, tolerance, name in (
        (initial_roots, 1e-8, "cold"),
        (reset_roots, 1e-10, "annual"),
    ):
        checkify.check(
            (roots[0] == 0.0) & jnp.all(roots >= 0.0) & (jnp.abs(roots.sum() - 1.0) < tolerance),
            name + " root geometry",
        )
    codes = net.encode(p, norm, s.weather)
    initial = (jnp.tanh(net.dense(p["initial"], s.initial)), initial_roots, initial_h)

    def step(state, rows):
        memory, roots, h = state
        plant, code, qair, reset = rows
        entering = jnp.where(reset, reset_roots, roots)
        new, pred = rooted_boundary.decode(p, norm, memory, entering, h, plant, code, qair)
        return (new, pred.roots, pred.end.humrel[-1]), pred

    # Skip the inaugural root reset, retaining the actual canopy features.
    reset = jnp.asarray(year).at[0].set(False)
    _, y = jax.lax.scan(jax.checkpoint(step), initial, (s.plant, codes, s.qair, reset))
    terms = rooted_boundary.losses(y, s.target, norm, s.moisture, s.roots)
    miss = jnp.sum((y.end.humrel > 1e-8) != (s.target.humrel > 1e-8))
    support = jnp.sum((y.roots > 0) != (s.roots > 0))
    return terms.mean(), (terms, jnp.stack((miss, support)))


def unroll(p, norm, site, column, params, seed, days, *, signed=True, trace=True, remat=True):
    """Evaluate the cold first day and the autonomous daily suffix.

    The first transition consumes the empty column and source-prescribed
    cohort. All following days consume the previous hybrid state, including
    across annual resets. Checkify the enclosing call before JIT.
    """
    if params.shape != (4,) or days.end_clock.ndim != 1 or not days.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    day = jax.tree.map(lambda x: x[0], days)
    state, daily, pred = cold.hybrid_first(site, column, params, seed, day, p, norm)
    one = jax.tree.map(lambda x: jnp.expand_dims(x, 0), (daily, pred) if trace else daily)
    if days.end_clock.size == 1:
        return state, one

    rest = jax.tree.map(lambda x: x[1:], days)
    model = signed_rooted if signed else rooted_model
    encoded = rooted_model.encode(p, norm, rest)
    end, suffix = model.scan(site, state, params, encoded, p, norm, trace=trace, remat=remat)
    if trace:
        suffix = suffix[:2]
    return end, jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), one, suffix)


def objective(p, norm, site, column, params, seed, days, target):
    """Retain the original five carbon and ten hydrometeorological terms."""
    _, (daily, pred) = unroll(p, norm, site, column, params, seed, days)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    return loss, (parts, summary)
