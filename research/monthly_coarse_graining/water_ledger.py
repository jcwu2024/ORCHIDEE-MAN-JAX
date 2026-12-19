"""Conservative half-hour water ledger for the single active mineral tile.

The WATER_BOUNDARY.md interface covers texture 2, area 1, 11 nodes, 2 m,
no freezing, runoff reinfiltration, irrigation, or forced water table, and
free drainage. Fluxes and storage changes are in mm per step.
"""

from typing import NamedTuple

import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol as hy

from .causal_water import Soil, support
from .flux_replay import Flux, uptake
from .flux_replay import decode as decode_flux
from .flux_replay import encode as encode_flux


class Labels(NamedTuple):
    proposal: object
    alpha_mask: object
    b_mask: object
    balance: object


class Output(NamedTuple):
    soil: Soil
    growth: object
    under: object
    runoff: object
    drain: object
    limit: object
    after_infilt: object
    before_corrections: object
    sink: object
    drain_used: object
    feasible: object
    balance: object


def weights(dz):
    """Nodal storage weights from the column integral (hydrol.f90 6302-6314)."""
    dz = jnp.asarray(dz)
    return (dz + jnp.concatenate((dz[1:], jnp.zeros_like(dz[:1])))) / 2.0


def _capacity(mc, w):
    return jnp.maximum((hy.USDA_MCS[1] - mc) * w, 0.0)


def encode(dz, before, net, sink, after_infilt, before_corrections, drain, virtual_budget, evapot):
    """Encode resolved physical stages into [alpha, F1..F10, D, b].

    The diffusion interfaces are effective nodal fluxes. Encoded from the
    teacher's post-infiltration profile, they exclude the infiltration stage.
    The balance records the source's remaining error after drainage correction
    (hydrol.f90 6027-6047). A directly measured virtual budget identifies b
    even if subsequent moisture and bare-fraction gates zero or clip beta.
    """
    w = weights(dz)
    incoming = jnp.maximum(net, 0.0)
    first = jnp.minimum(incoming, _capacity(before, w)[0])
    remaining = incoming - first
    accepted = jnp.sum((after_infilt[1:-1] - before[1:-1]) * w[1:-1])
    alpha_mask = (remaining > 0.0) & jnp.isfinite(remaining) & jnp.isfinite(accepted)
    alpha = jnp.where(alpha_mask, accepted, 0.0) / jnp.where(alpha_mask, remaining, 1.0)
    alpha = jnp.clip(alpha, 0.0, 1.0)

    top = jnp.minimum(net, 0.0)
    flux = encode_flux(w, after_infilt, before_corrections, top, sink, jnp.zeros_like(top), drain)
    balance = jnp.dot(w, before_corrections - after_infilt) - top + sink.sum() + drain

    b_mask = (evapot > 1.0e-8) & jnp.isfinite(evapot) & jnp.isfinite(virtual_budget)
    b = jnp.where(b_mask, virtual_budget, 0.0) / jnp.where(b_mask, evapot, 1.0)
    proposal = jnp.concatenate((jnp.atleast_1d(alpha), flux.interfaces, jnp.atleast_1d(drain), jnp.atleast_1d(b)))
    return Labels(proposal, alpha_mask, b_mask, balance)


def _infiltration(mc, w, incoming, alpha):
    """Approximate the ordered infiltration front (hydrol.f90 7485-7566)."""
    room = _capacity(mc, w)
    first = jnp.minimum(incoming, room[0])
    remaining = incoming - first
    accepted = jnp.clip(alpha, 0.0, 1.0) * remaining
    middle_room = room[1:-1]
    previous_room = jnp.concatenate((jnp.zeros_like(room[:1]), jnp.cumsum(middle_room[:-1])))
    middle = jnp.clip(accepted - previous_room, 0.0, middle_room)
    increment = jnp.concatenate((first[None], middle, jnp.zeros_like(room[:1])))
    return mc + increment / w, incoming - increment.sum()


def _bare_limit(mc, dz, b, evapot, frac_bare, vegtot, under, *, do_rsoil):
    """Compute next-step beta from corrected moisture and virtual evaporation.

    Fortran hydrol_soil 6438-6448, 7110-7174, 7349-7355. The virtual budget
    is used only here. It has no contribution to the prognostic water ledger.
    """
    litter = hy.hydrol_layer_moisture_content(mc, dz)[0, :4].sum()
    wilt = hy.hydrol_layer_moisture_content(jnp.full_like(mc, hy.USDA_MCW[1]), dz)[0, :4].sum()
    residual = hy.hydrol_layer_moisture_content(jnp.full_like(mc, hy.USDA_MCR[1]), dz)[0, :4].sum()
    one = jnp.ones((1, 1), dtype=mc.dtype)
    zero = jnp.zeros_like(one)
    # Pass the reconstructed net budget directly to the diagnostic. The
    # individual dummy integration quantities are unnecessary for beta.
    budget = jnp.where(evapot > 1.0e-8, b * evapot, 0.0)
    result = hy.hydrol_evap_bare_limit_diagnostic(
        tmcint=jnp.asarray(budget),
        tmc_dummy=zero,
        flux_bottom=zero,
        mask_soiltile=one,
        frac_bare_ns=jnp.asarray(frac_bare).reshape(1, 1),
        vegtot=jnp.atleast_1d(vegtot),
        evapot=jnp.atleast_1d(evapot),
        tmc_litter=litter.reshape(1, 1),
        tmc_litter_wilt=wilt.reshape(1, 1),
        tmc_litter_res=residual.reshape(1, 1),
        is_under_mcr=under.reshape(1, 1),
        do_rsoil=do_rsoil,
    )
    return result.evap_bare_lim[0]


def _exact_floor(mc, dz):
    """Mineral tile, 2 m. hydrol_soil_smooth_under_mcr, hydrol.f90:7663–7746.

    Compute x + max(r-x,0) as max(x,r) at each donor transfer. This leaves
    algebra, routing, the strict low-water threshold and final redistribution
    intact, but a corrected node lands exactly on r even after cancellation.
    """
    values = list(mc)
    r = jnp.asarray(hy.USDA_MCR[1], dtype=mc.dtype)
    spans = dz + jnp.concatenate([dz[1:], jnp.zeros_like(dz[:1])])
    for direction, indices in ((1, range(10)), (-1, range(10, 0, -1))):
        for i in indices:
            k = i + direction
            deficit = jnp.maximum(r - values[i], 0.0)
            values[i] = jnp.maximum(values[i], r)
            values[k] = values[k] - deficit * (spans[i] / spans[k])
    remaining = jnp.maximum(r - values[0], 0.0)
    values[0] = jnp.maximum(values[0], r)
    return jnp.stack(values) - remaining * dz[1] / 4000.0, remaining > 1.0e-8


def settle(
    dz,
    soil,
    net,
    demand,
    proposal,
    evapot,
    frac_bare,
    vegtot=1.0,
    *,
    do_rsoil=False,
    exact_floor=False,
    ok_freeze_cwrr=False,
):
    """Settle one candidate on its actual entry state, with original diagnostics.

    Net supply is P + W - E, demand is actual tile transpiration, and the
    decoded proposal is length 13. Both are measured in the native tile units
    (tile area equals one). The returned balance is delta storage minus all
    actual fluxes. An infeasible step preserves its attempted withdrawals and
    records failure for coupled energy/water handling.
    """
    dz = jnp.asarray(dz)
    w = weights(dz)
    alpha, drain, b = proposal[0], proposal[-2], proposal[-1]
    after_infilt, runoff = _infiltration(soil.mc, w, jnp.maximum(net, 0.0), alpha)
    top = jnp.minimum(net, 0.0)
    sink = uptake(soil.us, demand)
    available = jnp.dot(w, soil.mc) + net - runoff - sink.sum()
    drain_used = jnp.clip(drain, 0.0, jnp.maximum(available, 0.0))
    flux = Flux(proposal[1:-2], jnp.zeros_like(top), drain_used)
    raw = decode_flux(w, after_infilt, top, sink, flux)

    one = jnp.ones(1, dtype=raw.dtype)
    # Original post-solve sequence, hydrol.f90 6076-6114, 7663-7746,
    # 7976-8008. The routing switch is the configured OK_FREEZE_CWRR,
    # independent of the actual ice fraction. Earlier probes used False.
    routed = hy.hydrol_route_over_mcs2(
        mc=raw[None],
        mcs=one * hy.USDA_MCS[1],
        dz_mm=dz,
        ru_ns=runoff[None],
        dr_ns=drain_used[None],
        free_drain_coef=one,
        ok_freeze_cwrr=ok_freeze_cwrr,
    )
    outflow = hy.hydrol_correct_negative_runoff(routed.ru_ns, routed.dr_ns)
    if exact_floor:
        mc, under = _exact_floor(routed.mc[0], dz)
    else:
        corrected = hy.hydrol_soil_smooth_under_mcr(
            mc=routed.mc,
            mcr=one * hy.USDA_MCR[1],
            dz_mm=dz,
            zmaxh_m=2.0,
            mask_soiltile=one,
            soil_tile_index=4,
        )
        mc, under = corrected.mc[0], corrected.is_under_mcr[0]
    new, growth = support(mc, soil.roots, dz, under)
    limit = _bare_limit(new.mc, dz, b, evapot, frac_bare, vegtot, under, do_rsoil=do_rsoil)
    runoff, drain_final = outflow.ru_ns[0], outflow.dr_ns[0]
    balance = jnp.dot(w, new.mc - soil.mc) - net + sink.sum() + runoff + drain_final
    feasible = (
        (available >= 0.0)
        & jnp.all(jnp.isfinite(proposal))
        & jnp.all(jnp.isfinite(new.mc) & (new.mc > 0.0))
        & jnp.isfinite(limit)
    )
    return Output(
        new,
        growth,
        under,
        runoff,
        drain_final,
        limit,
        after_infilt,
        raw,
        sink,
        drain_used,
        feasible,
        balance,
    )
