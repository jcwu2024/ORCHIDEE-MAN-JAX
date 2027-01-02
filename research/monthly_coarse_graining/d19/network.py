"""One zero-output correction. The old named layers retain the r15 decoding order."""

import numpy as np

from ..d17 import network as inherited
from ..d17.split import require
from . import spec


def head():
    rng = np.random.Generator(np.random.PCG64(spec.NETWORK["seed"]))
    n, m, out = spec.NETWORK["correction_sizes"]
    return ((rng.normal(0.0, 1.0 / np.sqrt(n), (n, m)), np.zeros(m)), (np.zeros((m, out)), np.zeros(out)))


def mapped(vector):
    """Unpack according to the signed old PyTree, then insert the extra key by name."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree

    from ..d17 import engine

    require(
        jax.config.jax_enable_x64
        and vector.shape == (spec.OLD,)
        and vector.dtype == np.float64
        and np.isfinite(vector).all(),
        "D18 vector",
    )
    example = inherited.initialize(engine.SEED)
    _, unpack = ravel_pytree(example)
    old = unpack(jax.device_put(vector))
    params = {**old, "correction": head()}
    flat, restore = ravel_pytree(params)
    restored = restore(flat)
    np.testing.assert_array_equal(ravel_pytree({k: restored[k] for k in example})[0], vector)
    mask = {
        key: jax.tree.map(lambda x: np.full(x.shape, key == "correction", dtype=bool), value)
        for key, value in params.items()
    }
    new = ravel_pytree(mask)[0]
    decay = ravel_pytree(
        jax.tree.map(lambda x: np.full(x.shape, engine.DECAY if x.ndim == 2 else 0.0, dtype=np.float64), params)
    )[0]
    require(
        flat.shape == (spec.WIDTH,)
        and int(new.sum()) == spec.NEW
        and flat.dtype == jnp.float64
        and engine.DECAY == spec.PILOT["weight_decay_matrices"],
        "mapped weights",
    )
    return flat, restore, new, decay


# Frozen r15 network.decode with the existing rows exposed before the decoders.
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
    return dense(p["daily"], x), ordered, rows
