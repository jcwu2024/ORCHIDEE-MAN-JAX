"""Causal 13-channel soil-water decoders. Exchange is supplied by the caller.

The daily predictor has no access to the time series of supervised targets.
Only the soil state and the evaporation limit cross a day boundary here.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .causal_water import Soil
from .flux_replay import uptake
from .network_cost import dense, encode, initialize
from .water_ledger import settle


class Dawn(NamedTuple):
    soil: Soil
    limit: object


class Day(NamedTuple):
    weather: object
    net: object
    demand: object
    potential: object
    bare: object
    area: object


class Scale(NamedTuple):
    offset: object
    divisor: object

    def __call__(self, x):
        return (x - self.offset) / self.divisor


class Scaling(NamedTuple):
    weather: Scale
    state: Scale
    local: Scale
    channels: object


def init(seed, feedback):
    """Same shared weights for both arms. No reference offset or pretraining."""
    p = initialize("diagonal", 32, "online" if feedback else "direct", 16, seed)
    # This soil-only comparison carries 33 physical soil variables and beta.
    # Use the same fan-in scaling as initialize(), but no synthetic extras.
    matrix, bias = p["state"]
    p["state"] = matrix[:34] * np.sqrt(len(matrix) / 34), bias
    w, b = p["out"]
    b[11] = -4.0  # small positive initial drainage in units of its training RMS
    p["out"] = 0.05 * w, b
    if feedback:
        p["read"] *= 0.05
    return p


def weather_code(p, norm, inputs):
    """Batch of days x 48 x 13. Cacheable only with fixed parameters and inputs."""
    zero = jnp.zeros((inputs.shape[0], 34), dtype=inputs.dtype)
    return encode("diagonal", p, norm.weather(inputs), zero)


def physical(raw, scale):
    """Signed redistributions and virtual evaporation, bounded acceptance, nonnegative drain."""
    return jnp.concatenate(
        (
            jax.nn.sigmoid(raw[..., :1]),
            raw[..., 1:11] * scale[1:11],
            jax.nn.softplus(raw[..., 11:12]) * scale[11],
            raw[..., 12:] * scale[12],
        ),
        axis=-1,
    )


def plan(p, norm, state, code):
    x = jnp.concatenate((*state.soil, jnp.atleast_1d(state.limit)))
    hidden = jnp.tanh(code + norm.state(x) @ p["state"][0])
    y = dense(hidden, p["out"])
    if "local" in p:
        return y, dense(hidden, p["ctx"])
    return y, None


def adjust(p, norm, soil, net, demand, potential, y, context):
    if context is None:
        return y
    x = jnp.concatenate((soil.mc, uptake(soil.us, demand), jnp.stack((net, potential))))
    return y + jnp.tanh(context + norm.local(x) @ p["local"]) @ p["read"]


def day_step(p, norm, dz, dawn, day, code, *, paper_ledger=False):
    """One day. The planned rows cannot inspect future weather or exchanges."""
    y, context = plan(p, norm, dawn, code)

    def step(soil, row):
        raw, ctx, net, demand, potential, bare, area = row
        raw = adjust(p, norm, soil, net, demand, potential, raw, ctx)
        q = physical(raw, norm.channels)
        out = settle(
            dz,
            soil,
            net,
            demand,
            q,
            potential,
            bare,
            area,
            exact_floor=paper_ledger,
            ok_freeze_cwrr=paper_ledger,
        )
        return out.soil, (q, out)

    final, (proposal, out) = jax.lax.scan(step, dawn.soil, (y, context, *day[1:]))
    return Dawn(final, out.limit[-1]), (proposal, out)


def rollout(p, norm, dz, initial, days, *, paper_ledger=False):
    """Forward trajectory [days,48,...] with one initial state. No resets or gradient stops."""
    code = weather_code(p, norm, days.weather)

    def advance(state, row):
        return day_step(p, norm, dz, state, *row, paper_ledger=paper_ledger)

    return jax.lax.scan(advance, initial, (days, code))


def batch(p, norm, dz, initial, days, *, paper_ledger=False):
    """Independent windows [batch,days,48,...] with intact recurrent gradients."""

    def window(dawn, inputs):
        return rollout(p, norm, dz, dawn, inputs, paper_ledger=paper_ledger)

    return jax.vmap(window)(initial, days)[1]
