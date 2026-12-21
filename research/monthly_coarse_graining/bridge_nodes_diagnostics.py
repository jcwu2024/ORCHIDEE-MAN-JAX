"""B13a post-HYDROL node-to-profile diagnostic and ordered root replay."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol

from . import root_replay


class Replay(NamedTuple):
    profile: object
    roots: object
    h: object
    growth: object


def profile(mc, dz):
    """Compute post-HYDROL shumdiag for warm, ice-free, single-tile USDA2.

    The last dimension must be the 11 source nodes. Leading dimensions are
    independent diagnostics. The source-smoothed, whole-column under-residual
    case is recognized by the strict all-node comparison. The upper clipping,
    liquid reconstruction and diagnostic-layer weighting use HYDROL itself.
    """
    mc = jnp.asarray(mc, dtype=jnp.float64)
    dz = jnp.asarray(dz, dtype=jnp.float64)
    if mc.ndim < 1 or mc.shape[-1] != 11 or dz.shape != (11,):
        raise ValueError("expected node moisture [...,11] and 11 source distances")
    nodes = mc.reshape(-1, 11)
    n = nodes.shape[0]
    njsc = jnp.full((n,), 2, dtype=jnp.int32)
    mcr = hydrol.USDA_MCR[1]
    liquid = hydrol.hydrol_mc_to_mcl(nodes, jnp.zeros_like(nodes), mcr)
    layers = hydrol.hydrol_soil_layer_diagnostics(mc=nodes, mcl=liquid, dz_mm=dz, njsc=njsc)
    under = jnp.all(nodes < mcr, axis=-1)
    # hydrol_water_stress_diagnostics masks soil_wet_ns using the full-column
    # under-MCR flag. There is no additional diagnostic-layer root dependence.
    wet = jnp.where(under[:, None], 0.0, layers.soil_wet_ns)
    one = jnp.ones((n, 1), dtype=nodes.dtype)
    widths = (dz + jnp.concatenate((dz[1:], jnp.zeros_like(dz[:1])))) / 2
    # In the single mineral tile, layer smt is the aggregate soilmoist, which
    # is consumed only by HYDROL's companion permafrost diagnostic here.
    output = hydrol.hydrol_shumdiag(
        mc=nodes[:, :, None],
        soil_wet_ns=wet[:, :, None],
        soilmoist=layers.smt,
        soiltile=one,
        dh_mm=widths,
        dz_mm=dz,
        njsc=njsc,
    )
    return output.shumdiag.reshape(mc.shape)


def replay(mc, dz, initial_roots, annual):
    """Replay successive post-HYDROL nodes, resetting roots at source year starts."""
    mc = jnp.asarray(mc, dtype=jnp.float64)
    initial_roots = jnp.asarray(initial_roots, dtype=jnp.float64)
    annual = jnp.asarray(annual)
    if (
        mc.ndim != 3
        or mc.shape[1:] != (48, 11)
        or initial_roots.shape != (11,)
        or annual.shape != (mc.shape[0],)
        or annual.dtype != jnp.bool_
    ):
        raise ValueError("expected [days,48,11] nodes, 11 initial roots and a boolean source-year mask")
    wet = profile(mc, dz)

    def daily(roots, inputs):
        rows, year = inputs
        entering = jnp.where(year, initial_roots, roots)
        end, h, growth = root_replay.day(entering, rows)
        return end, (end, h, growth)

    _, (roots, h, growth) = jax.lax.scan(daily, initial_roots, (wet, annual))
    return Replay(wet, roots, h, growth)
