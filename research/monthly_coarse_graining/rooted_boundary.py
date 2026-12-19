"""A daily weather decoder with the warm USDA2 root recurrence inside the forecast.

All 48 rows are emitted by a shared head. A small ordered physical scan
uses the actual layer support, including its full-year memory. This branch
does not simulate vertical water transport or conserve a full water balance.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import daily_boundary as net
from . import root_replay
from .delivery_capture import sha, verify

TERMS = (
    "root_supply_gate",
    "soil_gate",
    "supply",
    "growth",
    "humidity",
    "temperature",
    "profile",
    "positive_profile",
    "moisture",
    "roots",
)
CONTEXT = 23


class Prediction(NamedTuple):
    end: net.Fields
    logit: object
    wet: object
    amount: object
    moisture: object
    roots: object


def initialize(seed=17, width=24, memory=48):
    p = net.initialize(seed, width, memory)
    rng = np.random.default_rng(seed + 9451)

    # Keep the same ordered meteorological encoder. The recurrent input is
    # [plant, roots, support, last supply, pooled atmosphere].
    def extend(layer, at):
        w, b = layer
        extra = 0.25 * rng.normal(size=(CONTEXT, w.shape[1])) / np.sqrt(w.shape[0] + CONTEXT)
        return jnp.concatenate((w[:at], extra, w[at:])), b

    p["input"] = extend(p["input"], 8)
    p["decoder"] = extend(p["decoder"], 2 * memory + 8)
    # Wet logits and positive conditional amounts for each of 11 layers,
    # a near-surface humidity residual and eleven temperatures.
    p["out"] = (
        jnp.asarray(rng.normal(size=(width, 34)) * (0.20 / np.sqrt(width))),
        jnp.asarray(np.r_[np.full(11, 2.0), np.ones(11), np.zeros(12)]),
    )
    p["aux"] = tuple(v[..., :11] for v in p["aux"])
    return p


def uptake(entering, wet, amount):
    """Signed logits mark nonzero layer moisture. Predict joint supply from the physical support."""
    profile = jnp.where(wet > 0, amount, 0.0)

    def step(roots, inputs):
        values, logit = inputs
        new, (h, g) = root_replay._step(roots, values)
        # The largest logit over surviving layers is positive exactly when
        # at least one entering root sees a positive profile in this step.
        gate = jnp.max(jnp.where(roots != 0, logit, -jnp.inf))
        return new, (h, g, gate)

    last, (h, g, gate) = jax.lax.scan(step, entering, (profile, wet))
    return last, h, g, gate, profile


def decode(p, norm, memory, entering, prior_h, plant, code, qair):
    features = jnp.concatenate((plant, entering, (entering != 0.0).astype(plant.dtype), prior_h[None]))
    new = net.remember(p, memory, features, code.summary)
    offset = net.dense(p["decoder"], jnp.concatenate((memory, new, features)))
    x = jnp.tanh(code.rows + offset[None, :])
    x = x + jnp.tanh(net.dense(p["refine"], x))
    y = net.dense(p["out"], x)
    wet = y[:, :11]
    amount = jax.nn.sigmoid(y[:, 11:22])
    roots, h, g, gate, profile = uptake(entering, wet, amount)
    q = qair + norm.humidity.inverse(y[:, 22])
    # Positive decoder parameterization, near the identity at ordinary humidity.
    q = 0.001 * jax.nn.softplus(q / 0.001)
    end = net.Fields(h, q, g, norm.temperature.inverse(y[:, 23:]), profile)
    moisture = jax.nn.sigmoid(net.dense(p["aux"], new))
    return new, Prediction(end, gate, wet, amount, moisture, roots)


def prescribed(p, norm, sample, reset_roots, initial_h, year):
    """Prescribe only the teacher canopy. Root weights and fast state are always self-generated."""
    codes = net.encode(p, norm, sample.weather)
    initial = (jnp.tanh(net.dense(p["initial"], sample.initial)), reset_roots, initial_h)

    def step(state, rows):
        memory, roots, h = state
        plant, code, qair, reset = rows
        entering = jnp.where(reset, reset_roots, roots)
        new, pred = decode(p, norm, memory, entering, h, plant, code, qair)
        return (new, pred.roots, pred.end.humrel[-1]), pred

    return jax.lax.scan(jax.checkpoint(step), initial, (sample.plant, codes, sample.qair, year))[1]


def losses(pred, target, norm, moisture, roots):
    import optax

    def mean(x):
        return optax.huber_loss(x).mean()

    def gate(logits, mask):
        return optax.sigmoid_binary_cross_entropy(logits, mask.astype(logits.dtype)).mean()

    y = pred.end
    mask = target.shumdiag > 0
    conditional = optax.huber_loss((pred.amount - target.shumdiag) / 0.20)
    return jnp.stack(
        (
            gate(pred.logit, target.humrel > 1.0e-8),
            gate(pred.wet, mask),
            mean((y.humrel - target.humrel) / 0.20),
            mean((y.growth - target.growth) / 0.20),
            mean((y.qsurf - target.qsurf) / norm.humidity.divisor),
            mean((y.stempdiag - target.stempdiag) / norm.temperature.divisor),
            mean((y.shumdiag - target.shumdiag) / 0.20),
            (conditional * mask).sum() / jnp.maximum(1, mask.sum()),
            mean((pred.moisture - moisture) / 0.08),
            mean((pred.roots - roots) / 0.15),
        )
    )


def restore(path, digest, config):
    from .shared_fit import load_tree

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    template = (initialize(**config), net.Norm(scale(13), scale(()), scale(11)))
    p, norm = load_tree(path, digest, template)
    verify(all(np.all(s.divisor > 0) for s in norm), "normalizer")
    return p, norm


def load_fit(folder, which=None):
    import json

    from .fit_water import scripts

    raw = (folder / "run.json").read_bytes()
    record = json.loads(raw)
    for name, digest in scripts(("daily_boundary", "root_replay", "rooted_boundary")).items():
        verify(record["source"][name] == digest, "root decoder version")
    step = record["completed"] if which is None else which
    ck = record["checkpoints"][str(step)]
    p, norm = restore(folder / ck["file"], ck["sha"], record["network"])
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=record["network"])
