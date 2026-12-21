"""B7 humidity head. The deployable branch accepts forecast fields only."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

PLAN = Path(__file__).with_name("BRIDGE_EXCESS_PROTOCOL.md")
PROTOCOL = "81b5a1ed98ba3950e0ea219ef1ce297d14a0959a73ecdc1d6af876f32d0452ce"
SEEDS = (43, 71)
VARIANTS = ("weather", "canopy", "coupled", "physical", "direct")
N_DAYS = 6 * 365
FIT_DAYS = 4 * 365
SAMPLE_SEED = 7241
DIM = 46
WIDTH = 24
THRESHOLD = 1e-9  # g/kg, equivalent to 1e-12 kg/kg
PARAMETERS = (DIM + 1) * WIDTH + (WIDTH + 1) * 2


def slots(sites):
    if len(set(sites)) != len(sites):
        raise ValueError("duplicate sampling site")
    rng = np.random.Generator(np.random.PCG64(SAMPLE_SEED))
    first = rng.integers(0, 24, size=(len(sites), N_DAYS))
    return dict(zip(sorted(sites), np.stack((first, first + 24), axis=-1), strict=True))


def predictors(weather, canopy, entering_h, end, norm):
    """Assemble the same final feature axis for cache extraction and live inference.

    The time axes may be all 48 intervals or the two selected training intervals.
    'end' contains the 11-layer predictions. Its humidity field is never used.
    """
    parts = (
        norm.weather(weather),
        jnp.broadcast_to(canopy[..., None, :], (*weather.shape[:-1], 8)),
        entering_h[..., None],
        end.humrel[..., None],
        end.growth[..., None],
        end.shumdiag,
        norm.temperature(end.stempdiag),
    )
    x = jnp.concatenate(parts, axis=-1)
    if x.shape[-1] != DIM:
        raise ValueError("invalid features")
    return x


def initialize(seed):
    rng = np.random.Generator(np.random.PCG64(seed))

    def layer(a, b):
        return rng.standard_normal((a, b)) / np.sqrt(a), np.zeros(b, dtype=np.float64)

    return jax.tree.map(jnp.asarray, (layer(DIM, WIDTH), layer(WIDTH, 2)))


def evaluate(p, inputs, variant):
    """Return excess in g/kg, event score, and positive conditional magnitude."""
    if variant not in VARIANTS or inputs.shape[-1] != DIM:
        raise ValueError("invalid humidity head")
    if variant in ("weather", "canopy"):
        keep = 13 if variant == "weather" else 21
        inputs = inputs.at[..., keep:].set(0.0)
    (wi, bi), (wo, bo) = p
    hidden = jax.nn.silu(inputs @ wi + bi)
    raw = hidden @ wo + bo
    logit, amount = raw[..., 0], jax.nn.softplus(raw[..., 1])
    excess = amount if variant == "direct" else jax.nn.sigmoid(logit) * amount
    return excess, logit, amount


def objective(p, inputs, target, variant):
    """Only the physical-control run uses physical predictors. All targets are g/kg."""
    if target.shape != inputs.shape[:-1]:
        raise ValueError("unaligned inputs and target")
    excess, logit, amount = evaluate(p, inputs, variant)
    event = target > THRESHOLD
    bce = optax.sigmoid_binary_cross_entropy(logit, event.astype(target.dtype)).mean()
    magnitude = jnp.where(event, optax.huber_loss(amount - target), 0).sum() / jnp.maximum(event.sum(), 1)
    level = optax.huber_loss(excess - target).mean()
    total = level if variant == "direct" else level + bce + magnitude
    return total, jnp.stack((level, bce, magnitude, event.mean(dtype=target.dtype)))


def emit(p, weather, canopy, entering_h, end, norm, qair):
    """Replace only step-end qsurf. First uptake and the previous q remain the caller's."""
    x = predictors(weather, canopy, entering_h, end, norm)
    delta, _, _ = evaluate(p, x, "coupled")
    if delta.shape != qair.shape:
        raise ValueError("humidity forcing shape")
    return end._replace(qsurf=qair + 1e-3 * delta)
