"""Learn daily water release subject to a nonnegative outflow and column capacity.

This learned relationship does not claim to solve the 11-node CWRR equation.
The soil state here is an integral (mm). The high-frequency diagnostic
profiles used by carbon remain learned and are not a vertical redistribution.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol

from . import daily_boundary as net
from . import flux_boundary
from .delivery_capture import sha, verify
from .water_ledger import weights

KNOTS = 33
CHANNELS = 16
# The same profile and grid are required by the physical warm column.
MCS = hydrol.USDA_MCS[1]


def capacity(site):
    return MCS * weights(site.water.dz).sum()


def storage(site, mc):
    return jnp.asarray(mc) @ weights(site.water.dz)


def extend(original, seed, logits):
    """All couplings into the former predictor are initially zero."""
    rng = np.random.default_rng(seed + 4603)
    p = dict(original)
    p["soil_embed"] = (jnp.asarray(rng.normal(size=(1, CHANNELS)) * 2.0), jnp.linspace(-1.0, 1.0, CHANNELS))
    for key in ("input", "decoder", "surface_day", "out", "surface_out"):
        p["column_" + key] = jnp.zeros((CHANNELS, p[key][1].size))
    # Context includes the resulting memory and the four actual signed
    # contributions: ground, tile evaporation, transpiration, and wet loss.
    p["release"] = (jnp.zeros((p["initial"][1].size + 4, KNOTS + 1)), jnp.asarray(logits))
    return p


def condition(p, water, full):
    """Feed only the preceding column amount into the original day decoder."""
    x = jnp.atleast_1d(2.0 * water / full - 1.0)
    h = jnp.tanh(net.dense(p["soil_embed"], x))
    conditioned = dict(p)
    for name in ("input", "decoder", "surface_day", "out", "surface_out"):
        w, b = p[name]
        conditioned[name] = (w, b + h @ p["column_" + name])
    return conditioned


def partition(available, full, scores):
    """Convex mixture of linear hinges for total discharge and its split.

    At fixed conditioning, each component keeps min(available, knot).
    Thus if available is nonnegative the resulting end store is in [0,full],
    and at most the available water can be released. For negative input the
    exact deficit stays in the result and must fail the forecast domain.
    """
    if scores.shape != (KNOTS + 1,):
        raise ValueError("release scores")
    knots = jnp.linspace(0.0, 1.0, KNOTS) * full
    discharge = jax.nn.softmax(scores[:-1]) @ jax.nn.relu(available - knots)
    runoff = discharge * jax.nn.sigmoid(scores[-1])
    return available - discharge, runoff, discharge - runoff


def release(p, available, full, memory, flow):
    context = jnp.concatenate((memory, jnp.arcsinh(flow)))
    return partition(available, full, net.dense(p["release"], context))


def restore(path, digest, config):
    from .shared_fit import load_tree

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    seed = config["seed"]
    p = extend(flux_boundary.extend(net.initialize(**config), seed), seed, jnp.zeros(KNOTS + 1))
    p, norm = load_tree(path, digest, (p, net.Norm(scale(13), scale(()), scale(11))))
    verify(all(np.all(s.divisor > 0) for s in norm), "normalizer")
    return p, norm


def load_fit(folder, which=None):
    from .fit_water import scripts
    from .ledger_fit import SOURCES

    raw = (folder / "run.json").read_bytes()
    record = json.loads(raw)
    verify(record["kind"] == "column_joint" and record["source"] == scripts(SOURCES), "column model provenance")
    step = record["completed"] if which is None else which
    ck = record["checkpoints"][str(step)]
    p, norm = restore(folder / ck["file"], ck["sha"], record["network"])
    if not record["experiment"]["feedback"]:
        verify(all(np.all(np.asarray(v) == 0) for k, v in p.items() if k.startswith("column_")), "control feedback")
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=record["network"])
