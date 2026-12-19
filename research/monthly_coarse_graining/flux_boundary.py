"""Add a surface-temperature and bare-limit decoder to the daily network.

The initial coupling matrix is exactly zero. Only the forecast's own signed
fluxes can enter the following day. Meteorological forcing stays cacheable.
"""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import daily_boundary as net
from .delivery_capture import sha, verify


class Atmosphere(NamedTuple):
    air: object
    code: net.Code
    standardized: object
    new_year: object
    end_clock: object


class Boundary(NamedTuple):
    prediction: net.DecoderOutput
    temperature: object
    limit: object


def extend(original, seed=17):
    """Copy the shared network exactly. New controls do not alter its initial outputs."""
    rng = np.random.default_rng(seed + 7109)
    width = original["stem"][1].size
    memory = original["initial"][1].size
    hidden = 2 * width

    def layer(n, m, gain=1.0):
        return jnp.asarray(rng.normal(size=(n, m)) * (gain / np.sqrt(n))), jnp.zeros(m)

    p = dict(original)
    p["water_context"] = jnp.zeros((4, net.HEADS * width), dtype=p["stem"][0].dtype)
    p["surface_met"] = layer(width + 13, hidden)
    p["surface_day"] = layer(2 * memory + 8, hidden)
    p["surface_out"] = layer(hidden, 2, 0.05)
    p["surface_out"] = p["surface_out"][0], jnp.asarray([0.0, -3.5])
    return p


def encode(p, norm, days):
    if days.met.ndim != 3 or days.met.shape[1:] != (48, 13):
        raise ValueError("expected 48 DIM2 intervals per day")
    rows = net.atmosphere(days)
    return Atmosphere(days.air, net.encode(p, norm, rows), norm.weather(rows), days.new_year, days.end_clock)


def emit_surface(p, entering, exiting, plant, code, weather, air_temp):
    context = net.dense(p["surface_day"], jnp.concatenate((entering, exiting, plant)))
    x = net.dense(p["surface_met"], jnp.concatenate((code.rows, weather), axis=-1))
    raw = net.dense(p["surface_out"], jnp.tanh(x + context[None]))
    # The surface temperature residual is measured in units of four K.
    # hydrol.f90 hydrol_soil 7110-7163 bounds the evaporation limit in [0,1].
    return air_temp + 4.0 * raw[:, 0], jax.nn.sigmoid(raw[:, 1])


def decode(p, norm, memory, plant, previous, day):
    connection = jnp.arcsinh(previous) @ p["water_context"]
    new = net.remember(p, memory, plant, day.code.summary + connection)
    pred = net.emit(p, norm, memory, new, plant, day.code.rows, day.air.qair)
    temperature, limit = emit_surface(p, memory, new, plant, day.code, day.standardized, day.air.temp_air)
    return new, Boundary(pred, temperature, limit)


def restore(path, digest, config):
    from .shared_fit import load_tree

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    p = extend(net.initialize(**config), config["seed"])
    template = (p, net.Norm(scale(13), scale(()), scale(11)))
    p, norm = load_tree(path, digest, template)
    verify(all(np.all(s.divisor > 0) for s in norm), "normalizer")
    return p, norm


def load_fit(folder, which=None):
    from .fit_water import scripts

    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    for name, digest in scripts(("daily_boundary", "flux_boundary", "flux_day", "flux_model", "canopy_bridge")).items():
        verify(r["source"].get(name) == digest, "flux model version")
    step = r["completed"] if which is None else which
    ck = r["checkpoints"][str(step)]
    p, norm = restore(folder / ck["file"], ck["sha"], r["network"])
    if not r["experiment"]["feedback"]:
        verify(np.all(np.asarray(p["water_context"]) == 0.0), "control connection changed")
    return p, norm, dict(report=sha(raw), step=step, weights=ck["sha"], network=r["network"])
