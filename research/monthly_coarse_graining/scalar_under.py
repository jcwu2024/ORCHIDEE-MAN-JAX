"""Total-water under-residual test for the fixed warm mineral column.

This is a real-arithmetic diagnostic, not a replacement for source floating
point branch decisions. Inputs must have dz[0]=0, 11 nodes, one active USDA2
tile, no ice, and the source 2 m redistribution depth.
"""

import jax.numpy as jnp

from jax_orchidee.sechiba.hydrol import USDA_MCR


def flag(total_mm, dz, *, after=False):
    """Test source excess_top > 1e-8 from water before/after smoothing.

    ``total_mm`` may be a scalar or array. The non-negative soil threshold
    is not imposed on total_mm. For ``after=True`` include the source's
    thickness/2000 factor; grids and single-tile assumptions are caller duties.
    """
    dz = jnp.asarray(dz, dtype=jnp.float64)
    if dz.shape != (11,):
        raise ValueError("expected 11 source grid thicknesses")
    w = (dz + jnp.concatenate((dz[1:], jnp.zeros_like(dz[:1])))) / 2.0
    water = jnp.asarray(total_mm, dtype=jnp.float64)
    residual = jnp.asarray(USDA_MCR[1], dtype=water.dtype) * jnp.sum(w)
    threshold = (dz[1] / 2.0) * 1e-8
    if after:
        threshold *= jnp.sum(w) / 2000.0
    return residual - water > threshold
