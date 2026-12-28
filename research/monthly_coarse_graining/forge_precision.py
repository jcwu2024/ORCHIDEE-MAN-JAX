"""Optional M96 network precision probe. Master weights, uptake, canopy and carbon stay double."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import daily_boundary as net
from . import daily_reduced as base
from . import large_boundary as decoder
from . import large_model as model
from . import multisoil_net, rooted_boundary


def cast(tree, dtype):
    return jax.tree.map(lambda a: jnp.asarray(a, dtype), tree)


def material(p, njsc, dtype):
    if "intraday" in p:
        raise ValueError("only the M96 precision contrast was registered")
    # Keep the USDA calculation and the static bias offsets double, then cast learned maps.
    return cast(multisoil_net.condition(p, njsc), dtype)


def emit(p, norm, old, roots, prior, plant, code, qair):
    """Mirror rooted_boundary.decode, restoring double precision before physical transforms."""
    dtype = old.dtype
    features = jnp.concatenate((plant, roots, (roots != 0).astype(plant.dtype), prior[None])).astype(dtype)
    new = net.remember(p, old, features, code.summary)
    shift = net.dense(p["decoder"], jnp.concatenate((old, new, features)))
    x = jnp.tanh(code.rows + shift[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))
    raw = net.dense(p["out"], x)
    if raw.dtype != dtype:
        raise ValueError("neural upcast")
    wet = raw[:, :11].astype(jnp.float64)
    amount = jax.nn.sigmoid(raw[:, 11:22]).astype(jnp.float64)
    end_roots, h, growth, gate, profile = rooted_boundary.uptake(roots, wet, amount)
    q = qair + norm.humidity.inverse(raw[:, 22].astype(jnp.float64))
    q = 0.001 * jax.nn.softplus(q / 0.001)
    temp = norm.temperature.inverse(raw[:, 23:].astype(jnp.float64))
    end = net.Fields(h, q, growth, temp, profile)
    moisture = jax.nn.sigmoid(net.dense(p["aux"], new)).astype(jnp.float64)
    return new, rooted_boundary.Prediction(end, gate, wet, amount, moisture, end_roots)


def conditional(master, norm, s, previous, reset_roots, new_year, njsc, cold, *, dtype):
    """Same terms as forge_method.conditional and the same physical gates."""
    memory, roots, h = previous
    checkify.check(~cold | new_year[0], "inaugural year")
    for v, atol in ((roots, 1e-8), (reset_roots, 1e-10)):
        checkify.check((v[0] == 0) & jnp.all(v >= 0) & (jnp.abs(v.sum() - 1) < atol), "root geometry")
    p = material(master, njsc, dtype)
    start = decoder.initial_memory(p, s.initial.astype(dtype))
    initial = (jnp.where(cold, start, memory.astype(dtype)), roots, h)
    reset = new_year.at[0].set(new_year[0] & ~cold)
    codes = net.encode(p, cast(norm, dtype), s.weather.astype(dtype))

    def step(state, rows):
        old, entering, prior = state
        plant, code, air, first = rows
        entering = jnp.where(first, reset_roots, entering)
        new, y = emit(p, norm, old, entering, prior, plant, code, air)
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
    return terms.mean(), (cast(end, jnp.float64), terms, stats)


def segment(dtype):
    single = checkify.checkify(partial(conditional, dtype=dtype))

    def batch(p, norm, inputs):
        error, (loss, aux) = jax.vmap(single, in_axes=(None, None) + (0,) * len(inputs))(p, norm, *inputs)
        return loss.mean(), (error, loss, aux)

    grad = jax.value_and_grad(batch, has_aux=True)

    @jax.jit
    def run(p, norm, inputs, acc):
        (mean, (error, losses, (end, terms, stats))), g = grad(p, norm, inputs)
        valid = jnp.isfinite(mean) & jnp.all(jnp.isfinite(terms)) & jnp.all(jnp.isfinite(stats))
        return error, valid, losses, end, terms, stats, jax.tree.map(jnp.add, acc, g)

    return run


def rollout(master, norm, site, previous, params, seed, days, *, cold, signed, remat, dtype):
    """Network-only cast on the original signed cold and occupied daily process calls."""
    if not signed or remat:
        raise ValueError("signed frozen diagnostics only")
    p = material(master, site.heat.njsc, dtype)
    codes = net.encode(p, cast(norm, dtype), net.atmosphere(days).astype(dtype))
    sequence = base.Atmosphere(days.air, codes, days.new_year, days.end_clock)
    checkify.check(
        model._verified_texture(site, master)
        & (site.initial_roots[0] == 0)
        & jnp.all(site.initial_roots >= 0)
        & (jnp.abs(site.initial_roots.sum() - 1) < 1e-10),
        "requires verified mineral root configuration",
    )

    def step(old, day, *, first=False):
        state = old if first else base.opening(site, old, day)
        roots = state.roots if first else jnp.where(day.new_year, site.initial_roots, state.roots)
        features = net.dawn(site, state.plant, state.inundation, day.new_year)
        memory, pred = emit(p, norm, state.memory, roots, state.humrel, features, day.code, day.air.qair)
        checkify.check(
            model._valid_prediction(memory, roots, pred),
            "invalid predicted profile or root support at {clock}",
            clock=day.end_clock,
        )
        fields = net.inlet(pred.end, state.humrel, state.qsurf)
        x, f = model._forcing(site, state, day, fields)
        if first:
            checkify.check(~jnp.any(x.assimilate), "no foliage on inaugural day")
            plant, c, _ = model.cold.establish(state.plant, seed, f, params, site.geometry)
        else:
            plant, c = model.negative_gpp.carbon_step(state.plant, f, params, site.geometry)
            checkify.check(c.valid, "unsupported plant transition at {clock} gpp={gpp}", clock=day.end_clock, gpp=c.gpp)
            checkify.check(jnp.abs(c.balance) < 1e-8, "live carbon balance")
        daily = model._record(state, day, fields, x, c)
        return model._continue_state(plant, memory, pred, state, day), (daily, pred)

    if not cold:
        return jax.lax.scan(step, previous, sequence)
    day = jax.tree.map(lambda x: x[0], sequence)
    model.cold.check_origin(previous, day)
    state = model.begin(master, previous)
    roots = state.roots
    checkify.check((roots[0] == 0) & jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1) < 1e-8), "cold root geometry")
    state = state._replace(memory=decoder.initial_memory(p, net.initial_vector(previous).astype(dtype)))
    state, first = step(state, day, first=True)
    state, rest = jax.lax.scan(step, state, jax.tree.map(lambda x: x[1:], sequence))
    return state, jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), first, rest)
