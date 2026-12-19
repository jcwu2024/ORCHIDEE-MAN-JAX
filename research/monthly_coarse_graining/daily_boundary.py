"""A daily recurrent emulator of the fast boundary seen by C3 and STOMATE.

The encoder reads ordered DIM2 intervals. Its shared causal temporal filters
and learned attention pools provide a day-level descriptor. Memory is updated
once a day. The emission head predicts interval *ends*. The previous emission,
not the current one, is the h/q value received by the current C3 calculation.
These predictions are not a prognostic water or energy balance.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

LAGS = (1, 3, 8, 16)
HEADS = 3


class Scale(NamedTuple):
    offset: object
    divisor: object

    def __call__(self, x):
        return (x - self.offset) / self.divisor

    def inverse(self, x):
        return self.offset + self.divisor * x


class Norm(NamedTuple):
    weather: Scale
    humidity: Scale
    temperature: Scale


class Fields(NamedTuple):
    humrel: object
    qsurf: object
    growth: object
    stempdiag: object
    shumdiag: object


class DecoderOutput(NamedTuple):
    end: Fields
    logit: object
    amount: object
    moisture: object
    roots: object


class Code(NamedTuple):
    rows: object
    summary: object


def atmosphere(days):
    """Eleven forcing/clock channels plus log-scaled rain and annual CO2."""
    met = days.met
    rain = jnp.log1p(1800.0 * met[..., 7:8])
    # The constantly zero snow channel is checked at package admission.
    return jnp.concatenate((met[..., :7], rain, met[..., 9:], days.air.ccanopy[..., None]), axis=-1)


def canopy(lai, veget, vcmax, growth, arjv, salt, inundation, new_year):
    """Only the current plant and effective site conditions. No site identifier."""
    return jnp.stack(
        jnp.broadcast_arrays(
            lai / 4.0,
            veget,
            vcmax / 60.0,
            (growth - 25.0) / 10.0,
            arjv / 2.0,
            salt,
            inundation,
            new_year.astype(jnp.float64),
        ),
        axis=-1,
    )


def dawn(site, plant, inundation, new_year):
    return canopy(plant.lai, plant.veget, plant.vcmax, plant.temp_growth, site.arjv, site.salt, inundation, new_year)


def initial_vector(state):
    f = state.fast
    s = f.soil.soil
    return jnp.concatenate(
        (
            s.mc,
            s.roots,
            s.us,
            (f.thermal.stempdiag[0] - 298.15) / 10.0,
            jnp.stack((f.soil.store, f.humrel, f.qsurf / 0.02)),
        )
    )


def initialize(seed=17, width=24, memory=48):
    rng = np.random.default_rng(seed)

    def layer(i, o, gain=1.0):
        return (rng.standard_normal((i, o)) * (gain / np.sqrt(i)), np.zeros(o))

    p = dict(
        stem=layer(13, width),
        temporal=tuple(layer(2 * width, width, 0.65) for _ in LAGS),
        attention=layer(width, HEADS),
        initial=layer(47, memory),
        input=layer(HEADS * width + 8, 3 * memory),
        hidden=layer(memory, 3 * memory, 0.8),
        decoder=layer(2 * memory + 8, width),
        refine=layer(width, width, 0.75),
        out=layer(width, 26, 0.20),
        aux=layer(memory, 22, 0.3),
    )
    # Different initial retention times let gradient descent adjust slow and
    # fast memories. No time constant is imposed on the trained recurrence.
    tau = np.geomspace(1.1, 365.0, memory)
    p["input"][1][:memory] = np.log(tau - 1.0)
    p["out"][1][0:2] = 1.0
    return jax.tree.map(jnp.asarray, p)


def dense(pair, x):
    w, b = pair
    return x @ w + b


def begin(p, state):
    return jnp.tanh(dense(p["initial"], initial_vector(state)))


def encode(p, norm, weather):
    """[..., 48, 13] -> half-hour embeddings and learned temporal pooling."""
    x = jnp.tanh(dense(p["stem"], norm.weather(weather)))
    for lag, pair in zip(LAGS, p["temporal"], strict=True):
        past = jnp.concatenate((jnp.zeros_like(x[..., :lag, :]), x[..., :-lag, :]), axis=-2)
        x = (x + jnp.tanh(dense(pair, jnp.concatenate((x, past), axis=-1)))) * (0.5**0.5)
    attention = jax.nn.softmax(dense(p["attention"], x), axis=-2)
    summary = jnp.swapaxes(attention, -1, -2) @ x
    return Code(x, summary.reshape((*x.shape[:-2], -1)))


def remember(p, old, plant, descriptor):
    context = jnp.concatenate((plant, descriptor), axis=-1)
    a, b, c = jnp.split(dense(p["input"], context), 3, axis=-1)
    d, e, f = jnp.split(dense(p["hidden"], old), 3, axis=-1)
    keep = jax.nn.sigmoid(a + d)
    reset = jax.nn.sigmoid(b + e)
    return keep * old + (1.0 - keep) * jnp.tanh(c + reset * f)


def emit(p, norm, old, new, plant, rows, qair):
    offset = dense(p["decoder"], jnp.concatenate((old, new, plant), axis=-1))
    x = jnp.tanh(rows + offset[..., None, :])
    x = x + jnp.tanh(dense(p["refine"], x))
    y = dense(p["out"], x)
    logit = y[..., 0]
    amount = jax.nn.sigmoid(y[..., 1])
    h = jnp.where(logit > 0.0, amount, 0.0)
    q = qair + norm.humidity.inverse(y[..., 2])
    end = Fields(h, q, jax.nn.sigmoid(y[..., 3]), norm.temperature.inverse(y[..., 4:15]), jax.nn.sigmoid(y[..., 15:]))
    water, roots = jnp.split(dense(p["aux"], new), 2, axis=-1)
    return DecoderOutput(end, logit, amount, jax.nn.sigmoid(water), jax.nn.softmax(roots, axis=-1))


def decode(p, norm, memory, plant, code, qair):
    next_memory = remember(p, memory, plant, code.summary)
    return next_memory, emit(p, norm, memory, next_memory, plant, code.rows, qair)


def inlet(fields, previous_h, previous_q):
    """Shift only the two previous-step inputs. Growth and soil follow HYDROL."""

    def shift(first, x):
        return jnp.concatenate((first[..., None], x[..., :-1]), axis=-1)

    return fields._replace(humrel=shift(previous_h, fields.humrel), qsurf=shift(previous_q, fields.qsurf))


def prescribed(p, norm, initial, weather, qair, plant):
    """Conditional pretraining only. Plant rows in this call are supervised."""
    code = encode(p, norm, weather)

    def advance(m, x):
        new = remember(p, m, *x)
        return new, (m, new)

    _, (old, new) = jax.lax.scan(advance, jnp.tanh(dense(p["initial"], initial)), (plant, code.summary))
    return emit(p, norm, old, new, plant, code.rows, qair)
