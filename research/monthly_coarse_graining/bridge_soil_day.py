"""B8: a controlled one-day map for the neural water boundary.

The 11 nodal water contents and the 11 layer diagnostics are different
quantities. Here we learn both, with no claim of a daily water balance.
The exact branch at the year boundary belongs to the caller.
"""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import daily_boundary as net
from . import rooted_boundary
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_SOIL_PROTOCOL.md")
PROTOCOL = "ee0fe8058f9946644d3040fb1e15661c065e85fcbb6035670aa32e057f387d69"
MODES = ("carry", "masked")
SEEDS = (43, 71)
FIT_DAYS = 1460
N_DAYS = 2190
WILT, INTERVAL, SATURATION = 0.057, 0.014, 0.41
LOWER = float(np.arcsinh(-WILT / INTERVAL))
UPPER = float(np.arcsinh((SATURATION - WILT) / INTERVAL))
TERMS = ("supply_gate", "layer_gate", "supply", "growth", "profile", "positive_profile", "moisture_z", "roots")


class Dawn(NamedTuple):
    weather: object
    plant: object
    mc: object
    roots: object
    h: object


class Target(NamedTuple):
    h: object
    growth: object
    profile: object
    mc: object
    roots: object


class Prediction(NamedTuple):
    h: object
    growth: object
    profile: object
    mc: object
    roots: object
    z: object
    gate: object
    wet: object
    amount: object


def normalization(r):
    center, scale = (np.asarray(r[k], dtype=np.float64) for k in ("weather_center", "weather_divisor"))
    verify(
        center.shape == scale.shape == (13,)
        and np.isfinite(center).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        "weather-only normalization",
    )
    return net.Norm(net.Scale(center, scale), None, None)


def initialize(seed):
    """Draw all weights independently of the condition or sample order."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def layer(i, o, gain=1.0):
        return rng.standard_normal((i, o)) * (gain / np.sqrt(i)), np.zeros(o)

    p = dict(
        stem=layer(13, 24),
        temporal=tuple(layer(48, 24, 0.65) for _ in net.LAGS),
        attention=layer(24, net.HEADS),
        context=layer(114, 48),
        residual=layer(48, 48),
        storage=layer(48, 22, 0.5),
        decoder=layer(48, 24),
        refine=layer(24, 24, 0.75),
        out=layer(24, 22, 0.20),
    )
    p["out"] = (p["out"][0], np.r_[np.full(11, 2.0), np.ones(11)])
    return jax.tree.map(jnp.asarray, p)


def transformed(mc):
    return jnp.arcsinh((mc - WILT) / INTERVAL)


def storage(head, hidden, prior_z):
    retain, candidate = jnp.split(net.dense(head, hidden), 2, axis=-1)
    alpha = jax.nn.sigmoid(retain)
    alternative = LOWER + (UPPER - LOWER) * jax.nn.sigmoid(candidate)
    z = alpha * prior_z + (1 - alpha) * alternative
    return z, WILT + INTERVAL * jnp.sinh(z)


def decode(p, code, plant, mc, roots, h, carry):
    """One day. Only previous water, dawn plant and encoded weather enter."""
    if plant.shape != (8,) or roots.shape != (11,) or mc.shape != (11,) or jnp.shape(h) != ():
        raise ValueError("expected a single dawn state with the annual root rule applied")
    if code.rows.shape != (48, 24) or code.summary.shape != (72,):
        raise ValueError("expected 48 weather codes and three summaries")
    z0 = jnp.where(carry, transformed(mc), 0.0)
    context = jnp.concatenate((plant, roots, (roots != 0).astype(plant.dtype), jnp.atleast_1d(h), z0, code.summary))
    hidden = jax.nn.silu(net.dense(p["context"], context))
    hidden = hidden + jax.nn.silu(net.dense(p["residual"], hidden))
    z, water = storage(p["storage"], hidden, z0)
    x = jnp.tanh(code.rows + net.dense(p["decoder"], hidden))
    x = x + jnp.tanh(net.dense(p["refine"], x))
    wet, raw = jnp.split(net.dense(p["out"], x), 2, axis=-1)
    amount = jax.nn.sigmoid(raw)
    last, supply, growth, gate, profile = rooted_boundary.uptake(roots, wet, amount)
    return Prediction(supply, growth, profile, water, last, z, gate, wet, amount)


def predict(p, norm, dawn, carry):
    code = net.encode(p, norm, dawn.weather)
    return jax.vmap(decode, in_axes=(None, 0, 0, 0, 0, 0, None))(
        p, code, dawn.plant, dawn.mc, dawn.roots, dawn.h, carry
    )


def losses(pred, target):
    """Equal per-batch mean of the two gates and six continuous losses."""

    def robust(x, scale):
        return optax.huber_loss(x / scale).mean()

    def gate(x, active):
        return optax.sigmoid_binary_cross_entropy(x, active.astype(x.dtype)).mean()

    mask = target.profile > 0
    conditional = optax.huber_loss((pred.amount - target.profile) / 0.20)
    return jnp.stack(
        (
            gate(pred.gate, target.h > 1e-8),
            gate(pred.wet, mask),
            robust(pred.h - target.h, 0.20),
            robust(pred.growth - target.growth, 0.20),
            robust(pred.profile - target.profile, 0.20),
            (conditional * mask).sum() / jnp.maximum(1, mask.sum()),
            robust(pred.z - transformed(target.mc), 0.25),
            robust(pred.roots - target.roots, 0.15),
        )
    )


def extract(x, indices):
    """A batch of strictly pre-cutoff days. Index order is site, arm, day."""
    ids = np.asarray(indices)
    if ids.ndim < 1 or ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0 or ids.max() >= 58 * 5 * FIT_DAYS:
        raise ValueError("training index outside first four years")
    series, t = np.divmod(ids, FIT_DAYS)
    s, a = np.divmod(series, 5)
    prior = t > 0
    prior_roots = t % 365 != 0
    idx = (s, a, t)
    target = Target(*(x[k][idx] for k in ("h", "growth", "profile", "mc", "roots")))
    mc = x["initial_mc"][s].copy()
    roots = x["reset"][s].copy()
    h = x["initial_h"][s].copy()
    mc[prior] = x["mc"][s[prior], a[prior], t[prior] - 1]
    roots[prior_roots] = x["roots"][s[prior_roots], a[prior_roots], t[prior_roots] - 1]
    h[prior] = x["h"][s[prior], a[prior], t[prior] - 1, -1]
    return Dawn(x["weather"][s, t], x["plant"][idx], mc, roots, h), target
