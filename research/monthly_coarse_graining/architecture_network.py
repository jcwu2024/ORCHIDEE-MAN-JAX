"""Equal-width daily encoder and recurrent-memory comparisons.

All variants start with the existing rooted 24/48 network. The new layers
consume only the original normalized same-day weather and daily features.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import daily_boundary as net
from . import rooted_boundary

VARIANTS = ("control", "attention", "timescale")
WIDTH = 24
MEMORY = 48
HEADS = 3
HEAD_WIDTH = WIDTH // HEADS
DAYS_PER_BLOCK = 365
EPSILON = 1e-5


def check_variant(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown architecture variant: {variant}")


def initialize(variant, seed=17, width=WIDTH, memory=MEMORY):
    check_variant(variant)
    if (width, memory) != (WIDTH, MEMORY):
        raise ValueError("architecture comparison requires width 24 and memory 48")
    p = rooted_boundary.initialize(seed, width, memory)
    if variant == "timescale":
        w, bias = p["input"]
        fast, slow = jnp.split(jax.nn.sigmoid(bias[:memory]), 2)
        # Preserve the old paired retention probabilities at zero input/state.
        fraction = (slow - fast) / (1.0 - fast)
        slow_bias = jnp.log(fraction) - jnp.log1p(-fraction)
        p["input"] = w, bias.at[memory // 2 : memory].set(slow_bias)
    elif variant == "attention":
        del p["temporal"]
        rng = np.random.default_rng(seed + 2026)

        def layer(fan_in, fan_out):
            w = rng.standard_normal((fan_in, fan_out)) / np.sqrt(fan_in)
            return jnp.asarray(w), jnp.asarray(np.zeros(fan_out))

        def normalization():
            return jnp.asarray(np.ones(width)), jnp.asarray(np.zeros(width))

        p["transformer"] = dict(
            qkv=layer(width, 3 * width),
            projection=layer(width, width),
            ff_in=layer(width, 2 * width),
            ff_out=layer(2 * width, width),
            norm1=normalization(),
            norm2=normalization(),
        )
    return p


def _position(dtype):
    positions = jnp.arange(48, dtype=dtype)[:, None]
    frequencies = 10000.0 ** (-jnp.arange(0, WIDTH, 2, dtype=dtype) / WIDTH)
    phase = positions * frequencies
    return 0.1 * jnp.stack((jnp.sin(phase), jnp.cos(phase)), axis=-1).reshape(48, WIDTH)


def _layer_norm(pair, x):
    gain, bias = pair
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    return gain * centered * jax.lax.rsqrt(variance + EPSILON) + bias


def _transformer(p, x):
    """A single pre-normalization transformer block, independently on each day."""
    q, k, v = jnp.split(net.dense(p["qkv"], _layer_norm(p["norm1"], x)), 3, axis=-1)

    def split_heads(a):
        return jnp.swapaxes(a.reshape((*a.shape[:-1], HEADS, HEAD_WIDTH)), -3, -2)

    q, k, v = map(split_heads, (q, k, v))
    weights = jax.nn.softmax((q @ jnp.swapaxes(k, -1, -2)) / np.sqrt(HEAD_WIDTH), axis=-1)
    attended = jnp.swapaxes(weights @ v, -3, -2).reshape(x.shape)
    x = x + net.dense(p["projection"], attended)
    hidden = jax.nn.gelu(net.dense(p["ff_in"], _layer_norm(p["norm2"], x)), approximate=False)
    return x + net.dense(p["ff_out"], hidden)


def _attention_encode(p, norm, weather):
    x = jnp.tanh(net.dense(p["stem"], norm.weather(weather)))
    x = _transformer(p["transformer"], x + _position(x.dtype))
    attention = jax.nn.softmax(net.dense(p["attention"], x), axis=-2)
    summary = jnp.swapaxes(attention, -1, -2) @ x
    return net.Code(x, summary.reshape((*x.shape[:-2], -1)))


def encode(p, norm, weather, *, variant):
    check_variant(variant)
    if weather.ndim not in (2, 3) or weather.shape[-2:] != (48, 13):
        raise ValueError("expected (48, 13) or (days, 48, 13) weather")
    if variant != "attention":
        return net.encode(p, norm, weather)
    # Bound the transformer's intermediate attention matrices for complete
    # years. Rematerialization keeps reverse AD across the same day blocks.
    if weather.ndim == 3 and len(weather) >= DAYS_PER_BLOCK and len(weather) % DAYS_PER_BLOCK == 0:
        blocks = weather.reshape((-1, DAYS_PER_BLOCK, 48, 13))

        def block(day_weather):
            return _attention_encode(p, norm, day_weather)

        code = jax.lax.map(jax.checkpoint(block), blocks)
        return net.Code(code.rows.reshape((-1, 48, WIDTH)), code.summary.reshape((-1, HEADS * WIDTH)))
    return _attention_encode(p, norm, weather)


def remember(p, old, features, descriptor, *, variant):
    check_variant(variant)
    if variant != "timescale":
        return net.remember(p, old, features, descriptor)
    context = jnp.concatenate((features, descriptor), axis=-1)
    a, b, c = jnp.split(net.dense(p["input"], context), 3, axis=-1)
    d, e, f = jnp.split(net.dense(p["hidden"], old), 3, axis=-1)
    fast, additional = jnp.split(jax.nn.sigmoid(a + d), 2, axis=-1)
    slow = fast + (1.0 - fast) * additional
    keep = jnp.concatenate((fast, slow), axis=-1)
    reset = jax.nn.sigmoid(b + e)
    return keep * old + (1.0 - keep) * jnp.tanh(c + reset * f)
