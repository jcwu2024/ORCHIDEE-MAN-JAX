"""D3 conditional and autonomous losses, preserving the original 10+5 terms."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import bridge_origin_loss as original
from . import daily_boundary as net
from . import large_boundary as decoder
from . import large_model, projection_fit, rooted_boundary


def conditional(p, norm, s, initial_roots, reset_roots, initial_h, year, njsc=None):
    """Train with prescribed canopy and prognostic roots and memory."""
    if njsc is not None and "soil" not in p:
        checkify.check(jnp.all(jnp.asarray(njsc) == 2), "requires USDA2")
    if decoder.is_original(p):
        return original.conditional(p, norm, s, initial_roots, reset_roots, initial_h, year)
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
    initial = (decoder.initial_memory(p, s.initial), initial_roots, initial_h)

    def step(state, rows):
        memory, roots, h = state
        plant, code, qair, reset = rows
        entering = jnp.where(reset, reset_roots, roots)
        new, pred = decoder.decode(p, norm, memory, entering, h, plant, code, qair, njsc=njsc)
        return (new, pred.roots, pred.end.humrel[-1]), pred

    # Cold roots on the first day, normal site root reset on later year starts.
    reset = jnp.asarray(year).at[0].set(False)
    _, y = jax.lax.scan(jax.checkpoint(step), initial, (s.plant, codes, s.qair, reset))
    terms = rooted_boundary.losses(y, s.target, norm, s.moisture, s.roots)
    miss = jnp.sum((y.end.humrel > 1e-8) != (s.target.humrel > 1e-8))
    support = jnp.sum((y.roots > 0) != (s.roots > 0))
    return terms.mean(), (terms, jnp.stack((miss, support)))


def unroll(p, norm, site, column, params, seed, days, *, signed=True, trace=True, remat=True):
    """From the empty column, carry all states through the original clock."""
    if decoder.is_original(p):
        return original.unroll(p, norm, site, column, params, seed, days, signed=signed, trace=trace, remat=remat)
    if params.shape != (4,) or days.end_clock.ndim != 1 or not days.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    day = jax.tree.map(lambda x: x[0], days)
    state, daily, pred = large_model.hybrid_first(site, column, params, seed, day, p, norm)
    one = jax.tree.map(lambda x: jnp.expand_dims(x, 0), (daily, pred) if trace else daily)
    if days.end_clock.size == 1:
        return state, one

    rest = jax.tree.map(lambda x: x[1:], days)
    end, suffix = large_model.hybrid_continue(
        site, state, params, rest, p, norm, signed=signed, trace=trace, remat=remat
    )
    if trace:
        suffix = suffix[:2]
    return end, jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), one, suffix)


def objective(p, norm, site, column, params, seed, days, target):
    if decoder.is_original(p):
        return original.objective(p, norm, site, column, params, seed, days, target)
    _, (daily, pred) = unroll(p, norm, site, column, params, seed, days)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8),
        "invalid daily plant or live carbon",
    )
    loss, (parts, stats) = projection_fit.original(daily, pred, target, norm)
    summary = jnp.concatenate((stats, (daily.obs[:, 0] < 0).sum()[None]))
    return loss, (parts, summary)
