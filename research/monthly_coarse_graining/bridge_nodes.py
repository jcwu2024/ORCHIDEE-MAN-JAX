"""B13b. Learn within-day soil nodes with a shared, physically diagnosed water state."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_budget as budget
from . import bridge_nodes_archive as archive
from . import bridge_nodes_diagnostics as diagnostic
from . import bridge_soil_day as day
from . import bridge_soil_roll as roll
from . import daily_boundary as net
from . import root_replay
from .delivery_capture import verify

BASE = archive.BASE
PLAN = Path(__file__).with_name("BRIDGE_NODES_PROTOCOL.md")
PROTOCOL = "7a70c6593e1d07142e65617066dc25aa578466822d51807615cf80ceffe789c0"
SEEDS = day.SEEDS
MODES = ("split", "linked")
ARMS = roll.ARMS
HIDDEN = 32
EPOCHS = budget.EPOCHS
STEPS = budget.STEPS
DAYS = budget.DAYS
TERMS = (
    "layer_gate",
    "layer_amplitude",
    "layer",
    "response_layer",
    "node_gate",
    "node_amplitude",
    "node",
    "response_node",
    "end",
    "diagnostic",
    "response_diagnostic",
    "supply_gate",
    "supply",
    "growth",
    "roots",
    "response_h",
)
STATS = ("gate_miss", "nonpositive", "oversaturated", "mixed", "low_spread", "root_sum")
FIELDS = ("total", *TERMS, *STATS, "grad_norm", "update_norm")
PARAMETERS = 16391 + (80 + 1 + 32 + 1) * 3 * HIDDEN + 2 * HIDDEN * 48 + 25 * 23


class State(NamedTuple):
    mc: object
    roots: object
    h: object
    memory: object


class Inputs(NamedTuple):
    weather: object
    plant: object
    reset: object
    initial: State


class Target(NamedTuple):
    water: day.Target
    nodes: object


class Output(NamedTuple):
    mc: object
    roots: object
    h: object
    growth: object
    profile: object
    direct: object
    wet: object
    amount: object
    node_wet: object
    amplitude: object
    gate: object


schedule = budget.schedule


def initialize(parent, seed):
    verify(seed in SEEDS, "B13b seed")
    rng = np.random.Generator(np.random.PCG64(seed + 70000))
    # Daily memory from plant and encoded weather. The zero projection preserves
    # the inherited direct water head before the first optimizer step.
    x = rng.standard_normal((80, 3 * HIDDEN)) / np.sqrt(80)
    bias = np.zeros(3 * HIDDEN)
    bias[:HIDDEN] = np.log(np.geomspace(1.1, 365.0, HIDDEN) - 1.0)
    h = rng.standard_normal((HIDDEN, 3 * HIDDEN)) * (0.8 / np.sqrt(HIDDEN))
    w = rng.standard_normal((24, 12)) * (0.02 / np.sqrt(24))
    node_w = np.hstack((w[:, :11], np.asarray(parent["out"][0])[:, :11], w[:, -1:]))
    node_b = np.r_[np.zeros(11), np.asarray(parent["out"][1])[:11], -8.0]
    p = dict(
        parent,
        input=(x, bias),
        hidden=(h, np.zeros(3 * HIDDEN)),
        mix=np.zeros((2 * HIDDEN, 48)),
        nodes=(node_w, node_b),
    )
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B13b parameter count")
    return jax.tree.map(jnp.asarray, p)


def grid(balance):
    grids = np.asarray([balance["receipts"][s]["dz"] for s in balance["sites"]])
    verify(
        grids.shape == (58, 11) and np.all(grids == grids[:1]) and grids[0, 0] == 0 and (grids[:, 1:] > 0).all(),
        "B13b common source grid",
    )
    return grids[0].copy()


def extract(soil, nodes, windows, length):
    old, water = roll.extract(soil, windows, length)
    index = roll.indices(windows, length)
    start = index[0, :, 0] % day.FIT_DAYS
    sites = index[0, :, 0] // (day.FIT_DAYS * len(ARMS))
    # Read each pre-cutoff contiguous slice once. Only the window's actual
    # incoming state can reach the scan. Nodes are exclusively a target.
    values = np.empty((*index.shape, 48, 11))
    for k, (i, t) in enumerate(zip(sites, start, strict=True)):
        for j in range(len(ARMS)):
            values[:, k, j] = nodes[i, j][t : t + length]
    initial = State(*(v[0] for v in old.truth), np.zeros((*index.shape[1:], HIDDEN)))
    return Inputs(old.weather, old.plant, old.reset, initial), Target(water, values)


def trajectory(raw, z0, z1):
    residual, score, u = jnp.split(raw, (11, 22), axis=-1)
    fraction = jnp.arange(1, 49, dtype=raw.dtype)[:, None] / 48
    estimate = (1 - fraction) * z0 + fraction * z1 + residual
    amplitude = jnp.minimum(day.UPPER, jax.nn.softplus(20 * estimate) / 20)
    wet = score > 0
    moist = day.WILT + day.INTERVAL * jnp.sinh(jnp.where(wet, amplitude, 0.0))
    under = day.WILT * jax.nn.sigmoid(-u)
    mc = jnp.where(jnp.any(wet, axis=-1, keepdims=True), jnp.minimum(moist, day.SATURATION), under)
    return mc, score, amplitude


def neighbors(score):
    """Auxiliary logits for the source layer stencil. Never used as root support."""
    left = jnp.concatenate((score[:, :1], score[:, :-1]), axis=1)
    right = jnp.concatenate((score[:, 1:], score[:, -1:]), axis=1)
    return jnp.maximum(score, jnp.maximum(left, right))


def uptake(entering, profile, scores):
    def step(roots, x):
        wet, logit = x
        end, (h, g) = root_replay._step(roots, wet)
        gate = jnp.max(jnp.where(roots != 0, logit, -jnp.inf))
        return end, (h, g, gate)

    return jax.lax.scan(step, entering, (profile, scores))


def decode(p, dz, code, plant, old, reset, linked):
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
    mc, node_wet, amplitude = trajectory(net.dense(p["nodes"], x), z0, prior)
    profile = diagnostic.profile(mc, dz)
    last, (h, g, gate) = uptake(roots, jnp.where(linked, profile, direct), jnp.where(linked, neighbors(node_wet), wet))
    return State(mc[-1], last, h[-1], mem), Output(
        mc, last, h, g, profile, direct, wet, amount, node_wet, amplitude, gate
    )


def predict(p, norm, dz, x, linked):
    codes = net.encode(p, norm, x.weather)
    arm = jax.vmap(decode, in_axes=(None, None, None, 0, 0, None, None))
    batch = jax.vmap(arm, in_axes=(None, None, 0, 0, 0, 0, None))

    def step(state, items):
        code, plant = items
        return batch(p, dz, code, plant, state, x.reset, linked)

    return jax.lax.scan(jax.checkpoint(step), x.initial, (codes, x.plant))[1]


def objective(pred, truth):
    def huber(delta, scale):
        return optax.huber_loss(delta / scale).mean()

    def gate(logit, active):
        return optax.sigmoid_binary_cross_entropy(logit, active.astype(logit.dtype)).mean()

    def positive(delta, mask, scale):
        return (optax.huber_loss(delta / scale) * mask).sum() / jnp.maximum(1, mask.sum())

    y = truth.water
    t = truth.nodes
    z = day.transformed(pred.mc)
    zt = day.transformed(t)
    terms = jnp.stack(
        (
            gate(pred.wet, y.profile > 0),
            positive(pred.amount - y.profile, y.profile > 0, 0.20),
            huber(pred.direct - y.profile, 0.20),
            roll.contrasts(pred.direct, y.profile, 0.20),
            gate(pred.node_wet, t > day.WILT),
            positive(pred.amplitude - zt, t > day.WILT, 0.25),
            huber(z - zt, 0.25),
            roll.contrasts(z, zt, 0.25),
            huber(z[..., -1, :] - day.transformed(y.mc), 0.25),
            huber(pred.profile - y.profile, 0.20),
            roll.contrasts(pred.profile, y.profile, 0.20),
            gate(pred.gate, y.h > 1e-8),
            huber(pred.h - y.h, 0.20),
            huber(pred.growth - y.growth, 0.20),
            huber(pred.roots - y.roots, 0.15),
            roll.contrasts(pred.h, y.h, 0.20),
        )
    )
    lo = pred.mc.min(-1)
    hi = pred.mc.max(-1)
    stats = jnp.stack(
        (
            jnp.mean(((pred.gate > 0) != (pred.h > 1e-8)).astype(jnp.float64)),
            (lo <= 0).sum(),
            (hi > day.SATURATION).sum(),
            ((lo < day.WILT) & (hi >= day.WILT)).sum(),
            jnp.where(hi < day.WILT, hi - lo, 0.0).max(),
            jnp.abs(pred.roots.sum(-1) - 1.0).max(),
        )
    )
    return terms.mean(), jnp.concatenate((terms, stats))


def loss(p, norm, dz, x, y, linked):
    return objective(predict(p, norm, dz, x, linked), y)


def update(state, norm, dz, example, linked):
    p, moments = state
    (score, terms), g = jax.value_and_grad(loss, has_aux=True)(p, norm, dz, *example, linked)
    delta, moments = roll.OPT.update(g, moments, p)
    record = jnp.concatenate((score[None], terms, jnp.stack((optax.tree.norm(g), optax.tree.norm(delta)))))
    return (optax.apply_updates(p, delta), moments), record
