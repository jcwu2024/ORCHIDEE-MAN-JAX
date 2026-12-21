"""B14b: learn non-root increments, then switch their actual intraday feedback on or off."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_nodes as parent
from . import bridge_nodes_diagnostics as diagnostic
from . import bridge_soil_day as day
from . import bridge_soil_roll as roll
from . import daily_boundary as net
from . import root_replay
from .delivery_capture import verify
from .flux_replay import uptake as distribute

BASE = parent.BASE.parent / "flux"
PLAN = Path(__file__).with_name("BRIDGE_FLUX_TRAIN_PROTOCOL.md")
PROTOCOL = "f7e45974d6f3dd4175059f9c80046e5a1a0c7f21fdb3592a6c3f245d122d9f49"
MODES = ("aux", "coupled")
SEEDS, ARMS, HIDDEN = parent.SEEDS, parent.ARMS, parent.HIDDEN
PARAMETERS = parent.PARAMETERS + 81 * 48 + 49 * 48 + 49 * 23
STEPS = 2987
EPOCHS = len(roll.STAGES)
DAYS = EPOCHS * roll.N
RATE = 1e-4
OPT = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(RATE))
Q_SCALE = (0.015, 0.03, 0.04, 0.06, 0.08, 0.10, 0.10, 0.09, 0.08, 0.07, 0.04)
TERMS = parent.TERMS + tuple(
    k
    for name in ("q_proposal", "n_proposal", "uptake_sum", "uptake", "routed_node", "q_actual")
    for k in (name, "response_" + name)
)
STATS = (*parent.STATS, "mean_gain", "mean_abs_correction", "clipped_node_rate", "negative_demand_rate")
FIELDS = ("total", *TERMS, *STATS, "grad_norm", "update_norm")
grid = parent.grid


class State(NamedTuple):
    mc: object
    roots: object
    h: object
    memory: object
    us: object


class Inputs(NamedTuple):
    weather: object
    plant: object
    reset: object
    initial: State


class Target(NamedTuple):
    water: parent.Target
    u: object


class Code(NamedTuple):
    rows: object
    summary: object
    weather: object


class Output(NamedTuple):
    water: parent.Output
    q: object
    demand: object
    uptake: object
    gain: object
    anchor: object
    candidate: object


def initialize(previous, seed):
    verify(seed in SEEDS, "B14b training seed")
    rng = np.random.Generator(np.random.PCG64(seed + 80000))

    def layer(m, n, scale=1.0):
        return (rng.standard_normal((m, n)) * (scale / np.sqrt(m)), np.zeros(n))

    p = dict(previous, flux_in=layer(80, 48), flux_residual=layer(48, 48), flux_out=layer(48, 23, 0.02))
    verify(sum(x.size for x in jax.tree.leaves(p)) == PARAMETERS, "B14b parameter count")
    return jax.tree.map(jnp.asarray, p)


def schedule(seed):
    verify(seed in SEEDS, "B14b schedule seed")
    g = np.random.Generator(np.random.PCG64(seed + 90000))
    for length, batch in roll.STAGES:
        width, rest = divmod(day.FIT_DAYS, length)
        verify(not rest and 58 * width % batch == 0, "B14b complete windows")
        yield length, g.permutation(58 * width).astype(np.int32).reshape(-1, batch)


def extract(soil, nodes, labels, windows, length):
    """Restrict reads to the four training years; only the window's first us is an input."""
    old, truth = parent.extract(soil, nodes, windows, length)
    first = roll.indices(windows, length)[0, :, 0]
    starts = first % day.FIT_DAYS
    sites = first // (day.FIT_DAYS * len(ARMS))
    us = np.stack([labels["us"][i, :, t] for i, t in zip(sites, starts, strict=True)])
    np.testing.assert_allclose(us.sum(-1), old.initial.h, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(us.sum(-1) > 1e-8, old.initial.h > 1e-8)
    u = np.empty_like(truth.nodes)
    for k, (i, t) in enumerate(zip(sites, starts, strict=True)):
        verify(t + length <= day.FIT_DAYS, "B14b training cutoff")
        u[:, k] = np.swapaxes(labels["u"][i, :, t : t + length], 0, 1)
    return Inputs(old.weather, old.plant, old.reset, State(*old.initial, us)), Target(truth, u)


def widths(dz):
    return (dz + jnp.concatenate((dz[1:], jnp.zeros_like(dz[:1])))) / 2


def encode(p, norm, weather):
    old = net.encode(p, norm, weather)
    return Code(old.rows, old.summary, norm.weather(weather))


def proposal(p, code, plant, z0, x):
    daily = jnp.broadcast_to(jnp.concatenate((plant, z0)), (48, 19))
    raw = jnp.concatenate((x, code.rows, code.weather, daily), axis=-1)
    z = jax.nn.silu(net.dense(p["flux_in"], raw))
    z += jax.nn.silu(net.dense(p["flux_residual"], z))
    a = net.dense(p["flux_out"], z)
    q = jnp.asarray(Q_SCALE) * jnp.sinh(6.0 * jnp.tanh(a[:, :11] / 6.0))
    demand = 0.8 * jnp.tanh(a[:, 11] / 8.0)
    gain = jax.nn.sigmoid(a[:, 12:])
    return q, demand, gain


def route(old_mc, us, anchor, wet, q, demand, gain, w):
    """A measured, trainable blend; q is not assumed to equal the realized flux."""
    u = distribute(us, demand)
    value = (1.0 - gain) * anchor + gain * (old_mc + (q - u) / w)
    active = wet > 0.0
    limited = jnp.where(active, jnp.clip(value, day.WILT, day.SATURATION), day.WILT)
    candidate = jnp.where(jnp.any(active), limited, anchor)
    return candidate, u


def integrate(dz, roots, old_mc, old_us, anchor, node_wet, q, demand, gain, coupled):
    w = widths(dz)

    def step(inputs, row):
        before, prior, us = inputs
        a, wet, hint, v, t, g = row
        candidate, u = route(before, us, a, wet, v, t, g, w)
        mc = jnp.where(coupled, candidate, a)
        profile = diagnostic.profile(mc, dz)
        updated, (h, growth) = root_replay._step(prior, profile)
        gate = jnp.max(jnp.where(prior != 0, hint, -jnp.inf))
        stress = jnp.clip(profile / root_replay.PCENT, 0.0, 1.0).at[0].set(0.0)
        return (mc, updated, updated * stress), (mc, h, growth, profile, gate, u, candidate)

    return jax.lax.scan(step, (old_mc, roots, old_us), (anchor, node_wet, parent.neighbors(node_wet), q, demand, gain))


def decode(p, dz, code, plant, old, reset, coupled):
    # Same hidden activations as B13b. The prior us must survive the annual root reset.
    roots = jnp.where(plant[-1] > 0, reset, old.roots)
    z0 = day.transformed(old.mc)
    mem = net.remember(p, old.memory, plant, code.summary)
    context = jnp.concatenate((plant, roots, (roots != 0).astype(plant.dtype), jnp.atleast_1d(old.h), z0, code.summary))
    mix = jnp.concatenate((old.memory, mem)) @ p["mix"]
    hidden = jax.nn.silu(net.dense(p["context"], context) + mix)
    hidden += jax.nn.silu(net.dense(p["residual"], hidden))
    prior, _ = day.storage(p["storage"], hidden, z0)
    x = jnp.tanh(code.rows + net.dense(p["decoder"], hidden))
    x += jnp.tanh(net.dense(p["refine"], x))
    wet, raw = jnp.split(net.dense(p["out"], x), 2, axis=-1)
    amount = jax.nn.sigmoid(raw)
    direct = jnp.where(wet > 0, amount, 0.0)
    anchor, node_wet, amplitude = parent.trajectory(net.dense(p["nodes"], x), z0, prior)
    q, demand, gain = proposal(p, code, plant, z0, x)
    (end, updated, us), (mc, h, growth, profile, gate, u, candidate) = integrate(
        dz, roots, old.mc, old.us, anchor, node_wet, q, demand, gain, coupled
    )
    result = parent.Output(mc, updated, h, growth, profile, direct, wet, amount, node_wet, amplitude, gate)
    return State(end, updated, h[-1], mem, us), Output(result, q, demand, u, gain, anchor, candidate)


def predict(p, norm, dz, x, coupled):
    codes = encode(p, norm, x.weather)
    arm = jax.vmap(decode, in_axes=(None, None, None, 0, 0, None, None))
    batch = jax.vmap(arm, in_axes=(None, None, 0, 0, 0, 0, None))

    def step(state, items):
        code, plant = items
        return batch(p, dz, code, plant, state, x.reset, coupled)

    return jax.lax.scan(jax.checkpoint(step), x.initial, (codes, x.plant))[1]


def effective(mc, initial_mc, u, dz):
    """Shapes (days, ..., steps, layers) and (..., layers), no teacher forcing."""
    v = mc * widths(dz)
    dawn = jnp.concatenate(((initial_mc * widths(dz))[None], v[:-1, ..., -1, :]), axis=0)
    previous = jnp.concatenate((dawn[..., None, :], v[..., :-1, :]), axis=-2)
    return v - previous + u


def objective(pred, truth, dz, initial_mc):
    _, record = parent.objective(pred.water, truth.water)
    scale = jnp.asarray(Q_SCALE)
    target_q = effective(truth.water.nodes, initial_mc, truth.u, dz)
    realized = effective(pred.water.mc, initial_mc, pred.uptake, dz)
    target_z = jnp.arcsinh(target_q / scale)
    pairs = (
        (jnp.arcsinh(pred.q / scale), target_z),
        (jnp.arcsinh(pred.q.sum(-1) / 0.2), jnp.arcsinh(target_q.sum(-1) / 0.2)),
        (pred.uptake.sum(-1) / 0.1, truth.u.sum(-1) / 0.1),
        (pred.uptake / 0.01, truth.u / 0.01),
        (day.transformed(pred.candidate) / 0.25, day.transformed(truth.water.nodes) / 0.25),
        (jnp.arcsinh(realized / scale), target_z),
    )
    extra = jnp.stack([v for a, y in pairs for v in (optax.huber_loss(a - y).mean(), roll.contrasts(a, y, 1.0))])
    terms = jnp.concatenate((record[: len(parent.TERMS)], extra))
    clipped = (pred.water.node_wet > 0) & ((pred.candidate == day.WILT) | (pred.candidate == day.SATURATION))
    stats = jnp.stack(
        (
            pred.gain.mean(),
            jnp.abs(realized - pred.q).mean(),
            clipped.astype(jnp.float64).mean(),
            (pred.demand < 0).astype(jnp.float64).mean(),
        )
    )
    return terms.mean(), jnp.concatenate((terms, record[len(parent.TERMS) :], stats))


def loss(p, norm, dz, x, y, coupled):
    return objective(predict(p, norm, dz, x, coupled), y, dz, x.initial.mc)


def update(state, norm, dz, example, coupled):
    p, moments = state
    (score, terms), g = jax.value_and_grad(loss, has_aux=True)(p, norm, dz, *example, coupled)
    delta, moments = OPT.update(g, moments, p)
    record = jnp.concatenate((score[None], terms, jnp.stack((optax.tree.norm(g), optax.tree.norm(delta)))))
    return (optax.apply_updates(p, delta), moments), record
