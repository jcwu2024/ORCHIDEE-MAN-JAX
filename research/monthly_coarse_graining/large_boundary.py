"""D3 daily boundary networks with the same physical outputs as rooted_boundary."""

import jax
import jax.numpy as jnp
import numpy as np

from . import daily_boundary as net
from . import multisoil_net
from . import rooted_boundary as rooted

# Original D3 comparison set, kept separate from the new mineral experiment.
ARCHITECTURES = ("m48", "m96", "wide", "lstm")


def initialize(architecture, seed=43):
    """Build the complete differentiable weight tree for one network.

    The original M48/M96 initializations are unchanged. The wide network adds
    a shared daily decoder residual layer. The LSTM network has two daily
    layers and three output heads, with the original temporal encoder.
    """
    if architecture == "m48":
        return rooted.initialize(seed=seed, width=24, memory=48)
    if architecture == "m96":
        return rooted.initialize(seed=seed, width=24, memory=96)
    if architecture == "m96_soil":
        return multisoil_net.initialize(initialize("m96", seed), seed)
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture}")

    rng = np.random.default_rng(seed + 15937)

    def layer(i, o, gain=1.0):
        return rng.standard_normal((i, o)) * (gain / np.sqrt(i)), np.zeros(o)

    width = 64
    if architecture == "wide":
        p = rooted.initialize(seed=seed, width=width, memory=160)
        p["refine_extra"] = jax.tree.map(jnp.asarray, layer(width, width, 0.75))
        return p

    hidden = 112
    encoder = net.initialize(seed=seed, width=width, memory=hidden)
    p = {key: encoder[key] for key in ("stem", "temporal", "attention")}

    def lstm_layer(i):
        w, bias = layer(i, 4 * hidden)
        recurrent, _ = layer(hidden, 4 * hidden, 0.8)
        # A conventional unit forget bias in each layer.
        bias[hidden : 2 * hidden] = 1.0
        return w, recurrent, bias

    p.update(
        initial=layer(47, 4 * hidden),
        lstm=(lstm_layer(3 * width + 31), lstm_layer(hidden)),
        decoder=layer(2 * hidden + 31, width),
        refine=layer(width, width, 0.75),
        profile=(layer(width, width, 0.75), layer(width, 22, 0.20)),
        humidity=(layer(width, width, 0.75), layer(width, 1, 0.20)),
        temperature=(layer(width, width, 0.75), layer(width, 11, 0.20)),
        aux=layer(hidden, 11, 0.3),
    )
    # Match the original positive wet-gate and conditional amount biases.
    p["profile"][1][1][:11] = 2.0
    p["profile"][1][1][11:] = 1.0
    return jax.tree.map(jnp.asarray, p)


def is_original(p):
    return "refine_extra" not in p and "lstm" not in p and "soil" not in p


def initial_memory(p, initial):
    """Encode a 47-vector into a flat recurrent state.

    For an LSTM the flat state is [h1, c1, h2, c2].
    """
    return jnp.tanh(net.dense(p["initial"], initial))


def _lstm_step(layer, hidden, cell, x):
    wx, wh, bias = layer
    gate_i, gate_f, candidate, gate_o = jnp.split(x @ wx + hidden @ wh + bias, 4)
    cell = jax.nn.sigmoid(gate_f) * cell + jax.nn.sigmoid(gate_i) * jnp.tanh(candidate)
    hidden = jax.nn.sigmoid(gate_o) * jnp.tanh(cell)
    return hidden, cell


def _lstm_decode(p, old, features, code):
    old_h1, old_c1, old_h2, old_c2 = jnp.split(old, 4)
    h1, c1 = _lstm_step(p["lstm"][0], old_h1, old_c1, jnp.concatenate((features, code.summary)))
    h2, c2 = _lstm_step(p["lstm"][1], old_h2, old_c2, h1)
    memory = jnp.concatenate((h1, c1, h2, c2))
    offset = net.dense(p["decoder"], jnp.concatenate((old_h2, h2, features)))
    x = jnp.tanh(code.rows + offset[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))

    def task(head):
        hidden, output = head
        return net.dense(output, jnp.tanh(net.dense(hidden, x)))

    values = jnp.concatenate((task(p["profile"]), task(p["humidity"]), task(p["temperature"])), axis=-1)
    return memory, values, h2


def _wide_decode(p, old, features, code):
    memory = net.remember(p, old, features, code.summary)
    offset = net.dense(p["decoder"], jnp.concatenate((old, memory, features)))
    x = jnp.tanh(code.rows + offset[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))
    x = x + jnp.tanh(net.dense(p["refine_extra"], x))
    return memory, net.dense(p["out"], x), memory


def decode(p, norm, memory, entering, prior_h, plant, code, qair, *, njsc=None):
    """Emit the existing physically linked boundary fields for one day."""
    if "soil" in p:
        p = multisoil_net.condition(p, njsc)
        return rooted.decode(p, norm, memory, entering, prior_h, plant, code, qair)
    if is_original(p):
        return rooted.decode(p, norm, memory, entering, prior_h, plant, code, qair)
    features = jnp.concatenate((plant, entering, (entering != 0.0).astype(plant.dtype), prior_h[None]))
    if "lstm" in p:
        new, raw, auxiliary_state = _lstm_decode(p, memory, features, code)
    else:
        new, raw, auxiliary_state = _wide_decode(p, memory, features, code)
    wet = raw[:, :11]
    amount = jax.nn.sigmoid(raw[:, 11:22])
    roots, h, g, gate, profile = rooted.uptake(entering, wet, amount)
    q = qair + norm.humidity.inverse(raw[:, 22])
    q = 0.001 * jax.nn.softplus(q / 0.001)
    end = net.Fields(h, q, g, norm.temperature.inverse(raw[:, 23:]), profile)
    moisture = jax.nn.sigmoid(net.dense(p["aux"], auxiliary_state))
    return new, rooted.Prediction(end, gate, wet, amount, moisture, roots)
