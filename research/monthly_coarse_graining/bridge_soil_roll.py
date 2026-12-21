"""B9 exact windows from the B8 domain, matched water rollouts and response loss."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_soil_day as day
from . import daily_boundary as net
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_SOIL_ROLL_PROTOCOL.md")
PROTOCOL = "d970b90704a7d41ca2f3a4e75f027d55e683964878bcf29088862c0d90c8696b"
MODES = ("daily", "roll", "paired")
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
STAGES = ((20, 2), (73, 2), (365, 1), (1460, 1))
EPOCHS = tuple(s for s in STAGES for _ in range(2))
RATE = 0.00025
TERMS = (*day.TERMS, "response_h", "response_profile", "response_z")
N = 58 * day.FIT_DAYS * len(ARMS)


class Water(NamedTuple):
    mc: object
    roots: object
    h: object


class Inputs(NamedTuple):
    weather: object
    plant: object
    truth: Water
    reset: object


def schedule(seed):
    verify(seed in day.SEEDS, "B9 seed")
    g = np.random.Generator(np.random.PCG64(seed + 20000))
    for length, count in EPOCHS:
        width, rest = divmod(day.FIT_DAYS, length)
        verify(rest == 0 and 58 * width % count == 0, "incomplete training windows")
        yield length, g.permutation(58 * width).astype(np.int32).reshape(-1, count)


def indices(windows, length):
    """Return day, window, arm indices, numbering days within the four-year training subset."""
    ids = np.asarray(windows)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (length, ids.size) not in STAGES:
        raise ValueError("unexpected training batch")
    width = day.FIT_DAYS // length
    if ids.min() < 0 or ids.max() >= 58 * width:
        raise ValueError("out of training period")
    s, pos = np.divmod(ids.astype(np.int64), width)
    t = length * pos + np.arange(length)[:, None]
    return ((s[:, None] * len(ARMS) + np.arange(len(ARMS))) * day.FIT_DAYS + t[:, :, None]).astype(np.int32)


def extract(arrays, windows, length):
    ids = indices(windows, length)
    dawn, target = day.extract(arrays, ids)
    sites = ids[0, :, 0] // (len(ARMS) * day.FIT_DAYS)
    verify(np.array_equal(dawn.plant[..., -1], (ids % 365 == 0)), "new year in window")
    # Five arms share the exact same weather. Encode one copy, not five copies.
    weather = np.ascontiguousarray(dawn.weather[:, :, 0])
    return Inputs(weather, dawn.plant, Water(dawn.mc, dawn.roots, dawn.h), arrays["reset"][sites]), target


def predict(p, norm, x, daily):
    """One state per window and arm. No current or future hydrology enters free forecasts."""
    code = net.encode(p, norm, x.weather)
    initial = jax.tree.map(lambda z: z[0], x.truth)
    arms = jax.vmap(day.decode, in_axes=(None, None, 0, 0, 0, 0, None))
    batch = jax.vmap(arms, in_axes=(None, 0, 0, 0, 0, 0, None))

    def step(state, inputs):
        met, plant, observed = inputs
        water = jax.tree.map(lambda a, b: jnp.where(daily, b, a), state, observed)
        roots = jnp.where(plant[..., -1:] > 0, x.reset[:, None, :], water.roots)
        y = batch(p, met, plant, water.mc, roots, water.h, True)
        return Water(y.mc, y.roots, y.h[..., -1]), y

    return jax.lax.scan(jax.checkpoint(step), initial, (code, x.plant, x.truth))[1]


def contrasts(predicted, target, scale):
    """Same-site, same-time difference of the four arm increments, with separate baselines."""
    if predicted.shape != target.shape or predicted.ndim < 4 or predicted.shape[2] != len(ARMS):
        raise ValueError("expected [day, window, five arms, ...]")

    def delta(a):
        return a[:, :, 1:] - a[:, :, :1]

    return optax.huber_loss((delta(predicted) - delta(target)) / scale).mean()


def loss(p, norm, x, y, daily, paired):
    pred = predict(p, norm, x, daily)
    original = day.losses(pred, y)
    extra = jnp.stack(
        (
            contrasts(pred.h, y.h, 0.20),
            contrasts(pred.profile, y.profile, 0.20),
            contrasts(pred.z, day.transformed(y.mc), 0.25),
        )
    )
    objective = original.mean() + jnp.where(paired, extra.sum() / len(day.TERMS), 0.0)
    return objective, jnp.concatenate((original, extra))


OPT = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(RATE))
FIELDS = ("total", *TERMS, "grad_norm", "update_norm")


def update(state, norm, examples, daily, paired):
    p, moments = state
    (cost, terms), g = jax.value_and_grad(loss, has_aux=True)(p, norm, *examples, daily, paired)
    u, moments = OPT.update(g, moments, p)
    record = jnp.concatenate((cost[None], terms, jnp.stack((optax.tree.norm(g), optax.tree.norm(u)))))
    return (optax.apply_updates(p, u), moments), record
