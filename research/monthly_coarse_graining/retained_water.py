"""Isolate the benefit of retaining the native soil diffusion and bottom drainage.

This is a post-training intervention under prescribed canopy/energy exchanges.
All branches use current state, including after a learned infiltration step.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol as hy

from .causal_water import Soil, column
from .flux_replay import uptake
from .water_decoder import Dawn, adjust, day_step, physical, plan
from .water_ledger import _bare_limit, _infiltration, weights


class Outputs(NamedTuple):
    soil: Soil
    limit: object
    runoff: object
    drain: object
    growth: object
    balance: object
    under: object


def virtual_evaporation(tile, root_k, tables, dz, potential, penm, bare):
    """Original second solve, hydrol.f90 hydrol_soil 6863-7174. Single ice-free mineral tile."""
    one = jnp.ones((1, 1), dtype=dz.dtype)
    alt = hy.hydrol_alt_residual_all_tiles_from_results(
        (tile,),
        profil_froz=jnp.zeros((1, 11, 1), dtype=dz.dtype),
        kfact_root=root_k[..., None],
        mineral_tables=tables,
        mcr=one[:, 0] * hy.USDA_MCR[1],
        mcs=one[:, 0] * hy.USDA_MCS[1],
        dz_mm=dz,
        dt_days=1 / 48,
        free_drain_coef=one,
        resolv=one.astype(bool),
        mask_soiltile=one,
        evapot=potential[None],
        evapot_penm=penm[None],
        frac_bare_ns=bare.reshape(1, 1),
        ok_freeze_cwrr=True,
    )
    total = hy.hydrol_total_moisture_content(tile.solve.mc_final, dz)[0]
    budget = total - alt.tmc[0, 0] - alt.flux_bottom[0, 0]
    return budget / jnp.where(potential > 1e-8, potential, 1.0)


def build(mode, dz_mm, zz_mm):
    """Return one day, with optional precomputed weather code. No recorded soil trajectory."""
    if mode not in ("physical", "learned", "alpha_b", "b_only"):
        raise ValueError(mode)
    native = column(dz_mm, zz_mm, with_tile=True)
    dz = jnp.asarray(dz_mm)
    w = weights(dz)

    def run(p, norm, dawn, day, code, penm):
        if mode == "learned":
            final, (_, out) = day_step(p, norm, dz, dawn, day, code)
            return final, Outputs(*(getattr(out, key) for key in Outputs._fields))
        planned = (None, None) if mode == "physical" else plan(p, norm, dawn, code)

        def step(soil, row):
            y, ctx, net, demand, potential, bare, area, pen = row
            extra = jnp.zeros_like(net)
            entry, boundary = soil, net
            if mode != "physical":
                proposal = physical(adjust(p, norm, soil, net, demand, potential, y, ctx), norm.channels)
                b = proposal[-1]
                if mode == "alpha_b":
                    # The accepted portion has already been placed. Pass only any
                    # outstanding evaporation to the unmodified original column.
                    mc, extra = _infiltration(soil.mc, w, jnp.maximum(net, 0.0), proposal[0])
                    entry, boundary = soil._replace(mc=mc), jnp.minimum(net, 0.0)
            updated, growth, tile, root_k, tables = native(entry, boundary, demand)
            if mode == "physical":
                b = virtual_evaporation(tile, root_k, tables, dz, potential, pen, bare)
            x = tile.solve
            under = x.under_mcr.is_under_mcr[0]
            limit = _bare_limit(updated.mc, dz, b, potential, bare, area, under, do_rsoil=False)
            runoff, drain = extra + x.ru_ns_final[0], x.dr_ns_final[0]
            balance = w @ (updated.mc - soil.mc) - net + uptake(soil.us, demand).sum() + runoff + drain
            return updated, Outputs(updated, limit, runoff, drain, growth, balance, under)

        final, out = jax.lax.scan(step, dawn.soil, (*planned, *day[1:], penm))
        return Dawn(final, out.limit[-1]), out

    return run
