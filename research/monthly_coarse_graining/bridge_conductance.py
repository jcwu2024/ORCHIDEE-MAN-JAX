"""B11 learned water/humidity corrections driven by the first physical C3 evaluation."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_objective, rooted_boundary
from . import daily_boundary as net
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_CONDUCTANCE_PROTOCOL.md")
PROTOCOL = "ca6ee19f88a482b26fb866d1647fb777b9117ff43550b0779feedcb4c01ddaa7"
MODES = {"plain": (False, False), "signal": (True, False), "response": (False, True), "joint": (True, True)}
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
SEEDS = (43, 71)
N_SITES, N_DAYS, FIT_DAYS = 58, 2190, 1460
HIDDEN, WIDTH, PARAMETERS = 32, 24, 19371
SPLIT = 8 * 58 * 4
STEPS = SPLIT + 8 * 58
TERMS = (
    "supply_gate",
    "layer_gate",
    "supply",
    "growth",
    "profile",
    "positive_profile",
    "roots",
    "duration",
    "dq",
    "transpir",
)
CHANGES = ("response_h", "response_profile", "response_dq", "response_transpir")
FIELDS = ("total", *TERMS, *CHANGES, "grad_norm", "update_norm", "support_disagreements")


class First(NamedTuple):
    wet: object
    amount: object
    h: object
    growth: object
    dq: object
    gs: object


class Inputs(NamedTuple):
    weather: object
    plant: object
    first: First
    reset: object


class Target(NamedTuple):
    h: object
    growth: object
    profile: object
    roots: object
    dq: object
    transpir: object


class State(NamedTuple):
    memory: object
    roots: object


class Output(NamedTuple):
    h: object
    growth: object
    profile: object
    roots: object
    dq: object
    transpir: object
    wet: object
    amount: object
    gate: object


def initialize(seed):
    rng = np.random.Generator(np.random.PCG64(seed))

    def layer(i, o, gain=1.0):
        return rng.standard_normal((i, o)) * (gain / np.sqrt(i)), np.zeros(o)

    p = dict(
        stem=layer(28, WIDTH),
        temporal=tuple(layer(2 * WIDTH, WIDTH, 0.65) for _ in net.LAGS),
        attention=layer(WIDTH, net.HEADS),
        input=layer(WIDTH * net.HEADS + 8, 3 * HIDDEN),
        hidden=layer(HIDDEN, 3 * HIDDEN, 0.8),
        decoder=layer(2 * HIDDEN + 8, WIDTH),
        refine=layer(WIDTH, WIDTH, 0.75),
        out=layer(WIDTH, 24, 0.2),
    )
    p["input"][1][:HIDDEN] = np.log(np.geomspace(1.1, 365.0, HIDDEN) - 1.0)
    p["out"][1][-2] = -2.0
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B11 parameter count")
    return p


def schedule(seed):
    rng = np.random.Generator(np.random.PCG64(seed + 40000))
    for epoch in range(1, 17):
        size = 365 if epoch <= 8 else FIT_DAYS
        windows = [(site, start) for site in range(N_SITES) for start in range(0, FIT_DAYS, size)]
        yield epoch, size, [windows[int(k)] for k in rng.permutation(len(windows))]


def extract(soil, cache, site, start, length):
    """Copy one station in [day,arm,...] order; weather and root reset occur once."""
    verify(
        0 <= site < N_SITES
        and start % 365 == 0
        and length in (365, FIT_DAYS, N_DAYS)
        and start >= 0
        and start + length <= (N_DAYS if length == N_DAYS else FIT_DAYS),
        "B11 scope",
    )
    cut = slice(start, start + length)

    def arm(a):
        return np.ascontiguousarray(np.swapaxes(a[site, :, cut], 0, 1))

    first = First(*(arm(cache[k]) for k in First._fields))
    x = Inputs(soil["weather"][site, cut].copy(), arm(soil["plant"]), first, soil["reset"][site].copy())
    y = Target(
        *(arm(soil[k]) for k in ("h", "growth", "profile", "roots")), arm(cache["target_dq"]), arm(cache["transpir"])
    )
    verify(
        np.array_equal(x.plant[..., -1], np.broadcast_to((np.arange(length) % 365 == 0)[:, None], (length, len(ARMS)))),
        "B11 calendar",
    )
    return x, y


def bounded(gs):
    return jnp.arctan(gs / 0.25)


def encode(p, norm, weather, first, use_gs):
    """Feature construction shared by conditional training and autonomous inference."""
    shape = first.h.shape
    verify(
        shape[-1] == 48 and first.wet.shape == (*shape, 11) and first.amount.shape == first.wet.shape,
        "B11 proposal shape",
    )
    wx = jnp.broadcast_to(norm.weather(weather), (*shape, 13))
    extra = jnp.stack(
        (first.h, first.growth, jnp.arcsinh(first.dq), jnp.where(use_gs, bounded(first.gs), 0.0)), axis=-1
    )
    x = jnp.concatenate((wx, jnp.where(first.wet > 0, first.amount, 0.0), extra), axis=-1)
    return net.encode(p, net.Norm(net.Scale(0.0, 1.0), None, None), x)


def odds_shift(amount, shift):
    """Numerically stable sigmoid(logit(amount) + shift), preserving exact 0 and 1."""
    # e**(-abs(shift)) may underflow. The denominator then vanishes only
    # at an exact boundary, where the frozen probability stays unchanged.
    pos = jnp.maximum(shift, 0.0)
    a = amount * jnp.exp(shift - pos)
    b = (1.0 - amount) * jnp.exp(-pos)
    total = a + b
    return jnp.where(total > 0, a / jnp.where(total > 0, total, 1.0), amount)


def correct(first, y, entering):
    """One arm and day. Only the root support is inherited from this correction branch."""
    wet = first.wet + y[:, :11]
    amount = odds_shift(first.amount, y[:, 11:22])
    roots, h, g, gate, profile = rooted_boundary.uptake(entering, wet, amount)
    return Output(h, g, profile, roots, jax.nn.softplus(y[:, 22]), 0.1 * y[:, 23], wet, amount, gate)


def step(p, norm, reset, old, weather, plant, first, use_gs):
    """A single 48-interval day with or without a leading arm dimension."""
    code = encode(p, norm, weather, first, use_gs)
    memory = net.remember(p, old.memory, plant, code.summary)
    ctx = jnp.concatenate((old.memory, memory, plant), axis=-1)
    hidden = jnp.tanh(code.rows + net.dense(p["decoder"], ctx)[..., None, :])
    hidden += jnp.tanh(net.dense(p["refine"], hidden))
    raw = net.dense(p["out"], hidden)
    entering = jnp.where(plant[..., -1:] > 0, reset, old.roots)
    emit = jax.vmap(correct) if plant.ndim == 2 else correct
    result = emit(first, raw, entering)
    return State(memory, result.roots), result


def predict(p, norm, x, use_gs):
    """Each arm is autonomous given its own supplied canopy and first-pass series."""
    n = x.plant.shape[1]
    initial = State(jnp.zeros((n, HIDDEN), x.plant.dtype), jnp.broadcast_to(x.reset, (n, 11)))

    def daily(old, inputs):
        return step(p, norm, x.reset, old, *inputs, use_gs)

    return jax.lax.scan(jax.checkpoint(daily), initial, (x.weather, x.plant, x.first))[1]


def losses(pred, y, reset):
    def huber(error, scale):
        return optax.huber_loss(error / scale).mean()

    def gate(logit, active):
        return optax.sigmoid_binary_cross_entropy(logit, active.astype(logit.dtype)).mean()

    def response(a, b, divisor):
        return huber((a[:, 1:] - a[:, :1]) - (b[:, 1:] - b[:, :1]), divisor)

    mask = y.profile > 0
    conditional = optax.huber_loss((pred.amount - y.profile) / 0.2)
    score, present = jax.vmap(bridge_objective.annual_support, in_axes=(1, 1, None), out_axes=1)(
        pred.wet, pred.gate, reset
    )
    eligible = reset > 0
    duration = optax.sigmoid_binary_cross_entropy(score, (y.roots == 0).astype(score.dtype))
    terms = jnp.stack(
        (
            gate(pred.gate, y.h > 1e-8),
            gate(pred.wet, mask),
            huber(pred.h - y.h, 0.2),
            huber(pred.growth - y.growth, 0.2),
            huber(pred.profile - y.profile, 0.2),
            (conditional * mask).sum() / jnp.maximum(1, mask.sum()),
            huber(pred.roots - y.roots, 0.15),
            (duration * eligible).sum() / (eligible.sum() * score.shape[0] * score.shape[1]),
            huber(pred.dq - y.dq, 1.0),
            huber(pred.transpir - y.transpir, 0.1),
        )
    )
    extra = jnp.stack(
        (
            response(pred.h, y.h, 0.2),
            response(pred.profile, y.profile, 0.2),
            response(pred.dq, y.dq, 1.0),
            response(pred.transpir, y.transpir, 0.1),
        )
    )
    return terms, extra, jnp.sum(present != (pred.roots > 0))


def loss(p, norm, x, y, use_gs, paired):
    terms, extra, miss = losses(predict(p, norm, x, use_gs), y, x.reset)
    value = terms.mean() + jnp.where(paired, extra.sum() / len(TERMS), 0.0)
    return value, (jnp.concatenate((terms, extra)), miss)


def rate(count):
    return jnp.where(count < SPLIT, 0.001, 0.00025)


OPT = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))


def state0(seed):
    p = initialize(seed)
    return p, OPT.init(p)


def update(state, norm, data, signal, paired):
    p, moments = state
    (value, (terms, miss)), grad = jax.value_and_grad(loss, has_aux=True)(p, norm, *data, signal, paired)
    updates, moments = OPT.update(grad, moments, p)
    report = jnp.concatenate((value[None], terms, jnp.stack((optax.tree.norm(grad), optax.tree.norm(updates), miss))))
    return (optax.apply_updates(p, updates), moments), report
