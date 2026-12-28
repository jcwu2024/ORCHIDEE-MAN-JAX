"""D10 day encoder contrast and continuous, detachable state for the two training modes."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import daily_boundary as net
from . import daily_reduced as base
from . import forge_pool as spec
from . import large_boundary as decoder
from . import large_model as model
from . import projection_fit, rooted_boundary


def initialize(arm):
    if arm not in spec.ARMS:
        raise ValueError("unknown D10 network")
    p = decoder.initialize("m96_soil", spec.INIT)
    if arm == "intraday":
        d = p["stem"][1].size
        rng = np.random.default_rng(spec.INIT + 19531)
        qkv = rng.standard_normal((d, d * 3)) / np.sqrt(d)
        p = dict(p, intraday=(jnp.asarray(qkv), jnp.zeros((d, d), dtype=qkv.dtype)))
    return p


def residual(rows, block):
    """Within-day causal residual on decoder rows. The original whole-day summary is unchanged."""
    qkv, out = block
    q, k, v = jnp.split(rows @ qkv, 3, axis=-1)
    score = (q @ jnp.swapaxes(k, -1, -2)) / jnp.sqrt(jnp.asarray(q.shape[-1], q.dtype))
    lower = jnp.tril(jnp.ones(score.shape[-2:], dtype=bool))
    weights = jax.nn.softmax(jnp.where(lower, score, -jnp.inf), axis=-1)
    return rows + (weights @ v) @ out


def encode(p, norm, weather):
    code = net.encode(p, norm, weather)
    if "intraday" not in p:
        return code
    return code._replace(rows=residual(code.rows, p["intraday"]))


def conditional(p, norm, s, previous, reset_roots, new_year, njsc, cold):
    """Only the true cold start uses the encoded initial column. Keep the entering supply on Jan 1."""
    memory, roots, h = previous
    checkify.check(~cold | new_year[0], "inaugural year")
    for v, atol in ((roots, 1e-8), (reset_roots, 1e-10)):
        checkify.check((v[0] == 0) & jnp.all(v >= 0) & (jnp.abs(v.sum() - 1) < atol), "root geometry")
    initial = (jnp.where(cold, decoder.initial_memory(p, s.initial), memory), roots, h)
    reset = new_year.at[0].set(new_year[0] & ~cold)
    codes = encode(p, norm, s.weather)

    def step(state, rows):
        old, entering, prior = state
        plant, code, air, first = rows
        entering = jnp.where(first, reset_roots, entering)
        new, y = decoder.decode(p, norm, old, entering, prior, plant, code, air, njsc=njsc)
        return (new, y.roots, y.end.humrel[-1]), y

    end, y = jax.lax.scan(jax.checkpoint(step), initial, (s.plant, codes, s.qair, reset))
    terms = rooted_boundary.losses(y, s.target, norm, s.moisture, s.roots)
    stats = jnp.stack(
        (
            jnp.sum((y.end.humrel > 1e-8) != (s.target.humrel > 1e-8)),
            jnp.sum((y.roots > 0) != (s.roots > 0)),
        )
    )
    checkify.check(
        jnp.all(jnp.isfinite(end[0]))
        & jnp.all(jnp.abs(y.roots.sum(axis=-1) - 1) < 1e-8)
        & jnp.all(y.roots >= 0)
        & jnp.all(y.end.qsurf >= 0),
        "invalid conditional prediction",
    )
    return terms.mean(), (end, terms, stats)


def atmosphere(p, norm, days):
    return base.Atmosphere(days.air, encode(p, norm, net.atmosphere(days)), days.new_year, days.end_clock)


def inaugural(site, column, params, seed, day, p, norm):
    """Same cold.establish and checks as large_model.hybrid_first. Only the code rows may differ."""
    if "intraday" not in p:
        return model.hybrid_first(site, column, params, seed, day, p, norm)
    model.cold.check_origin(column, day)
    state = model.begin(p, column)
    roots = state.roots
    checkify.check(
        model._verified_texture(site, p) & (roots[0] == 0) & jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1) < 1e-8),
        "cold root geometry",
    )
    memory, pred, fields = model._forecast(site, state, roots, atmosphere(p, norm, day), p, norm)
    checkify.check(model._valid_prediction(memory, roots, pred), "cold root support or profile")
    x, f = model._forcing(site, state, day, fields)
    checkify.check(~jnp.any(x.assimilate), "no foliage on inaugural day")
    plant, c, _ = model.cold.establish(state.plant, seed, f, params, site.geometry)
    daily = model._record(state, day, fields, x, c)
    return model._continue_state(plant, memory, pred, state, day), daily, pred


def rollout(p, norm, site, previous, params, seed, days, *, cold, signed=True, remat=True):
    """Targets are absent. Occupied days and cold starts have different state types."""
    if cold:
        first = jax.tree.map(lambda a: a[0], days)
        state, record, pred = inaugural(site, previous, params, seed, first, p, norm)
        head = jax.tree.map(lambda a: a[None], (record, pred))
        if days.end_clock.size == 1:
            return state, head
        rest = jax.tree.map(lambda a: a[1:], days)
    else:
        checkify.check(days.end_clock[0] == previous.clock + 48, "nonconsecutive warm block")
        rest, state = days, previous
    final, (daily, pred, _) = model.scan(
        site, state, params, atmosphere(p, norm, rest), p, norm, signed=signed, trace=True, remat=remat
    )
    outputs = (daily, pred)
    if cold:
        outputs = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), head, outputs)
    return final, outputs


def joint(p, norm, site, previous, params, seed, days, target, *, cold):
    end, (daily, pred) = rollout(p, norm, site, previous, params, seed, days, cold=cold)
    checkify.check(
        jnp.all(daily.carbon.valid)
        & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8)
        & jnp.all(daily.clock == days.end_clock)
        & (end.clock == days.end_clock[-1]),
        "invalid daily plant, live carbon or clock",
    )
    loss, (terms, stats) = projection_fit.original(daily, pred, target, norm)
    return loss, (end, terms, jnp.append(stats, (daily.obs[:, 0] < 0).sum()))
