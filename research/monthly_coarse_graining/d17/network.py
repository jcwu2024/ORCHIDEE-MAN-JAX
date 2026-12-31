"""D17: one day of forcing, an explicit start state and three concurrent decoders.

Weights are shared across stations. No neural stream is carried across midnight.
"""

from typing import NamedTuple

import numpy as np


class Encoded(NamedTuple):
    air: object
    code: object
    new_year: object
    end_clock: object
    snowfall: object


def initialize(seed=101):
    """Deterministic float64 initializer, including the low-gain output layers."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def layer(n, m, gain=1.0):
        return rng.normal(size=(n, m)) * (gain / np.sqrt(n)), np.zeros(m)

    def decoder(n):
        return layer(96, 64), layer(64, n, 0.12)

    return dict(
        temporal=layer(3 * 13, 64),
        qkv=layer(64, 192),
        attention=layer(64, 64, 0.4),
        pool=layer(64, 4),
        water=layer(5 * 11 + 2, 64),
        thermal=layer(32 + 1, 64),
        canopy=layer(8 + 9 + 3, 64),
        fuse=layer(256, 256),
        residual=tuple((layer(256, 192), layer(192, 256, 0.45)) for _ in range(2)),
        condition=layer(256, 96),
        local=layer(64, 96),
        hydrology=decoder(13),
        exchange=decoder(5),
        heat=decoder(11),
        daily=layer(256, 64, 0.15),
    )


def atmosphere(p, norm, days):
    """48 x 13, 3-tap same convolution then 4-head within-day attention.

    Rain and snow are two distinct channels. CO2 enters the environment path.
    No mixing of different days, windows or batch members.
    """
    import jax
    import jax.numpy as jnp

    from ..daily_boundary import Code, dense

    met = days.met
    mm = 1800.0 * met[..., 7:9]
    x = norm.weather(jnp.concatenate((met[..., :7], jnp.log1p(mm), met[..., 9:]), axis=-1))
    zero = jnp.zeros_like(x[..., :1, :])
    padded = jnp.concatenate((zero, x, zero), axis=-2)
    triples = jnp.concatenate([padded[..., i : i + 48, :] for i in range(3)], axis=-1)
    h = jnp.tanh(dense(p["temporal"], triples))
    q, k, v = (u.reshape((*h.shape[:-1], 4, 16)) for u in jnp.split(dense(p["qkv"], h), 3, axis=-1))
    scores = jnp.einsum("...ihd,...jhd->...hij", q, k) * 0.25
    attended = jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(scores, axis=-1), v)
    rows = h + dense(p["attention"], attended.reshape(h.shape))
    weights = jax.nn.softmax(dense(p["pool"], rows), axis=-2)
    summary = jnp.einsum("...ih,...ihd->...hd", weights, rows.reshape(v.shape)).reshape((*h.shape[:-2], 64))
    return Encoded(days.air, Code(rows, summary), days.new_year, days.end_clock, mm[..., 1])


def decode(p, site, state, day):
    import jax.numpy as jnp

    from .. import daily_boundary as net
    from .. import multisoil_net
    from ..daily_boundary import dense

    b = state.boundary
    water = jnp.concatenate((b.mc, b.liquid, b.frozen, b.roots, b.us, jnp.stack((b.store, jnp.log1p(b.snow)))))
    heat = (jnp.append(b.ptn, b.surface) - 298.15) / 10.0
    environment = jnp.concatenate(
        (
            net.dawn(site, state.plant, state.inundation, day.new_year),
            multisoil_net.features(site.heat.njsc),
            jnp.stack((b.humrel, b.qsurf / 0.02, (day.air.ccanopy[0] - 350.0) / 50.0)),
        )
    )
    features = (jnp.tanh(dense(p[k], x)) for k, x in (("water", water), ("thermal", heat), ("canopy", environment)))
    x = jnp.tanh(dense(p["fuse"], jnp.concatenate((day.code.summary, *features))))
    for down, up in p["residual"]:
        x = x + dense(up, jnp.tanh(dense(down, x)))
    rows = jnp.tanh(dense(p["condition"], x) + dense(p["local"], day.code.rows))

    def decode_rows(name):
        hidden, out = p[name]
        return dense(out, jnp.tanh(dense(hidden, rows)))

    water = decode_rows("hydrology")  # runoff, drainage, eleven redistributions
    surface = decode_rows("exchange")  # temperature, humidity, interception, demand and transpiration
    thermal = decode_rows("heat")
    ordered = jnp.concatenate((surface[:, :3], water[:, :2], surface[:, 3:], water[:, 2:], thermal), axis=-1)
    return dense(p["daily"], x), ordered
