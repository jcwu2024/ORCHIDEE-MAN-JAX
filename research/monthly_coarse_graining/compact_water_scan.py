"""Warm active mineral CWRR column with structured vertical recurrences.

The interface matches compact_water._physical; both the prognostic solve
and its diagnostic virtual evaporation solve use the live incoming column.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol as hy

DT_DAYS = 1.0 / 48.0
MIN_SECHIBA = 1e-8


class Coefficients(NamedTuple):
    a: object
    b: object
    d: object
    k: object


class Equations(NamedTuple):
    e: object
    f: object
    g: object
    rhs: object


def _coefficients(config, mc, mcr, mcs):
    """Source frozen-coordinate lookup with zero ice and original INT rounding."""
    tables = config.tables
    used, bin_real = hy._frozen_cwrr_coordinates(mc, jnp.zeros_like(mc), mcr, mcs, tables.imin, tables.imax)
    bin_i = jnp.maximum(tables.imin, jnp.minimum(tables.imax - 1, bin_real.astype(jnp.int32)))
    row = bin_i - tables.imin
    depth = jnp.arange(mc.shape[0], dtype=jnp.int32)
    a = tables.a_lin[row, depth, 0]
    b = tables.b_lin[row, depth, 0]
    d = tables.d_lin[row, depth, 0]
    k = jnp.maximum(tables.k_lin[1, :, 0], a * used + b)
    root = config.root_k[0]
    return Coefficients(a * root, b * root, d * root, k)


def _infiltrate(config, mc, flux, mcr, mcs, *, unroll):
    """Infiltrate source water into successive nodes, with a strict top-only gate.

    The top gate only skips the deeper calculation if the available top
    storage strictly exceeds the incoming flux. A tie still evaluates the
    full algorithm and retains its selected derivative at the boundary.
    """
    dz = config.dz
    room = jnp.maximum((mcs - mc[0]) * dz[1] / 2.0, 0.0)
    first = jnp.minimum(room, flux)
    top = mc[0] + first * 2.0 / dz[1]

    def top_only(_):
        return jnp.concatenate((top[None], mc[1:])), flux - first

    def deeper(_):
        coeff = _coefficients(config, mc, mcr, mcs)
        # The saturated conductivity in the source table equals ks * kfact.
        # It remains a separate seed from the local unsaturated conductivity.
        saturated = config.tables.k_lin[-1, :, 0]
        km = (coeff.k[1:-1] + saturated[:-2] * config.root_k[0, 1:-1]) / 2.0
        flux_rate = (flux - first) / DT_DAYS
        rate = km * (1.0 - jnp.exp(-flux_rate / km))
        span = dz[1:-1] + dz[2:]
        available = jnp.maximum((mcs - mc[1:-1]) * span / 2.0, 0.0)

        def deposit(carry, row):
            remaining, accepted = carry
            capacity, infiltration, thickness = row
            active = infiltration > MIN_SECHIBA
            safe = jnp.where(active, infiltration, 1.0)
            duration = jnp.where(active, jnp.minimum(capacity / safe, remaining), remaining)
            overshoot = duration * infiltration > flux - accepted
            duration = jnp.where(active & overshoot, jnp.maximum(flux - accepted, 0.0) / safe, duration)
            water = duration * infiltration
            return (remaining - duration, accepted + infiltration * duration), water * 2.0 / thickness

        zero = jnp.asarray(DT_DAYS, dtype=mc.dtype)
        (_, accepted), increment = jax.lax.scan(deposit, (zero, first), (available, rate, span), unroll=unroll)
        return jnp.concatenate((top[None], mc[1:-1] + increment, mc[-1:])), flux - accepted

    return jax.lax.cond(flux < room, top_only, deeper, None)


def _equations(config, coeff, liquid, extraction, sink):
    """Source HYDROL setup/RHS for w_time=1 and unit free drainage (mm/day)."""
    dz = config.dz
    a, b, d, _ = coeff
    interface = (d[1:] + d[:-1]) / dz[1:]
    temp3 = DT_DAYS / 2.0
    edge = dz[1:] / 8.0
    mid = 3.0 * (dz[1:-1] + dz[2:]) / 8.0
    top = 3.0 * dz[1] / 8.0
    bottom = 3.0 * dz[-1] / 8.0
    zero = jnp.zeros_like(edge[:1])
    lower = edge - temp3 * (interface + a[:-1])
    upper = edge - temp3 * (interface - a[1:])
    diagonal = jnp.concatenate(
        (
            (top + temp3 * (interface[0] + a[0]))[None],
            mid + temp3 * (interface[:-1] + interface[1:]),
            (bottom + temp3 * (interface[-1] - a[-1] * (1.0 - 2.0)))[None],
        )
    )
    rhs0 = top * liquid[0] + edge[0] * liquid[1] - extraction - (b[0] + b[1]) * DT_DAYS / 2.0 - sink[0]
    rhs_mid = (
        edge[:-1] * liquid[:-2]
        + mid * liquid[1:-1]
        + edge[1:] * liquid[2:]
        + (b[:-2] - b[2:]) * DT_DAYS / 2.0
        - sink[1:-1]
    )
    rhs_last = edge[-1] * liquid[-2] + bottom * liquid[-1] + (b[-2] + b[-1] * (1.0 - 2.0)) * DT_DAYS / 2.0 - sink[-1]
    return Equations(
        jnp.concatenate((zero, lower)),
        diagonal,
        jnp.concatenate((upper, zero)),
        jnp.concatenate((rhs0[None], rhs_mid, rhs_last[None])),
    )


def tridiagonal(equations, *, unroll=1):
    """Fortran forward elimination and backward substitution on one active column."""
    e, f, g, rhs = equations
    first = rhs[0] / f[0]

    def forward(carry, row):
        bet, water = carry
        lower, diag, previous_upper, amount = row
        gam = previous_upper / bet
        bet = diag - lower * gam
        water = (amount - lower * water) / bet
        return (bet, water), (gam, water)

    _, (gam, provisional) = jax.lax.scan(forward, (f[0], first), (e[1:], f[1:], g[:-1], rhs[1:]), unroll=unroll)
    forward_water = jnp.concatenate((first[None], provisional))

    def backward(next_water, row):
        water, gain = row
        corrected = water - gain * next_water
        return corrected, corrected

    _, corrected = jax.lax.scan(backward, forward_water[-1], (forward_water[:-1], gam), reverse=True, unroll=unroll)
    return jnp.concatenate((corrected, forward_water[-1:]))


def _liquid(mc, mcr):
    # Keep the native assigned liquid moisture (including roundoff), despite
    # the zero ice content on the admitted warm branch.
    return hy.hydrol_mc_to_mcl(mc, jnp.zeros_like(mc), mcr)[0]


def _total(mc, dz):
    return hy.hydrol_total_moisture_content(mc, dz)[0]


def _under(config, mc, mcr):
    """Skip unchanged residual smoothing only on the strict interior arm."""

    def smooth(_):
        result = hy.hydrol_soil_smooth_under_mcr(
            mc=mc[None],
            mcr=jnp.atleast_1d(mcr),
            dz_mm=config.dz,
            zmaxh_m=config.zz[-1] / 1000.0,
            mask_soiltile=jnp.ones(1, dtype=mc.dtype),
            soil_tile_index=4,
        )
        return result.mc[0], result.is_under_mcr[0]

    return jax.lax.cond(jnp.all(mc > mcr), lambda _: (mc, jnp.asarray(False)), smooth, None)


def _physical(config, state, exchange, ae, ground, sink, frac_bare, *, unroll):
    dz = config.dz
    start = state.soil.mc
    # Tables retain the exact assigned texture-specific residual and
    # saturation values. This avoids another texture-2 assumption here.
    mcr = config.tables.mc_lin[0, 0]
    mcs = config.tables.mc_lin[-1, 0]
    surface = hy.hydrol_soil_surface_water_setup(
        water2infilt=jnp.zeros(1, dtype=start.dtype),
        ae_ns_tile=jnp.atleast_1d(ae),
        subsinksoil=jnp.zeros(1, dtype=start.dtype),
        precisol_ns_tile=jnp.atleast_1d(ground),
        reinfiltration_soil=jnp.zeros(1, dtype=start.dtype),
        is_crop_soil=False,
    )
    wet, runoff = _infiltrate(config, start, surface.flux_infilt[0], mcr, mcs, unroll=unroll)
    liquid = _liquid(wet, mcr)
    coef = _coefficients(config, wet, mcr, mcs)
    equations = _equations(config, coef, liquid, surface.flux_top[0], sink)
    normal = tridiagonal(equations, unroll=unroll)
    dr_before = coef.k[-1] * DT_DAYS
    residual = hy.hydrol_liquid_redistribution_check(
        tmci=jnp.atleast_1d(_total(liquid, dz)),
        tmcf=jnp.atleast_1d(_total(normal, dz)),
        flux_top=surface.flux_top,
        dr_ns=jnp.atleast_1d(dr_before),
        rootsink=sink[None],
    )
    corrected = hy.drainage_correction(jnp.atleast_1d(dr_before), residual)
    one = jnp.ones(1, dtype=start.dtype)
    # The active paper domain has zero ice, so mcl->mc reconstruction is exact.
    over = hy.hydrol_route_over_mcs2(
        mc=normal[None],
        mcs=jnp.atleast_1d(mcs),
        dz_mm=dz,
        ru_ns=jnp.atleast_1d(runoff),
        dr_ns=corrected.dr_after,
        free_drain_coef=one,
        ok_freeze_cwrr=True,
    )
    outflow = hy.hydrol_correct_negative_runoff(over.ru_ns, over.dr_ns)
    mc, under = _under(config, over.mc[0], mcr)
    tmc = _total(mc, dz)

    # The virtual solve reconstructs its current liquid profile and queries
    # fresh hydraulic coefficients on the settled prognostic water state.
    dummy_coef = _coefficients(config, mc, mcr, mcs)
    dummy_liquid = _liquid(mc, mcr)
    bare_mask = jnp.floor(frac_bare + jnp.asarray(1.0 - MIN_SECHIBA, dtype=start.dtype))
    extraction = exchange.penman * bare_mask
    dummy_eq = _equations(config, dummy_coef, dummy_liquid, extraction, jnp.zeros_like(sink))
    dummy_first = tridiagonal(dummy_eq, unroll=unroll)

    def retry(_):
        residual_eq = Equations(
            dummy_eq.e,
            jnp.concatenate((jnp.ones_like(dummy_eq.f[:1]), dummy_eq.f[1:])),
            jnp.concatenate((jnp.zeros_like(dummy_eq.g[:1]), dummy_eq.g[1:])),
            jnp.concatenate((jnp.atleast_1d(mcr), dummy_eq.rhs[1:])),
        )
        return tridiagonal(residual_eq, unroll=unroll)

    dummy = jax.lax.cond((dummy_first[0] < mcr) & (extraction > MIN_SECHIBA), retry, lambda _: dummy_first, None)
    return mc, outflow.ru_ns[0], outflow.dr_ns[0], under, tmc, _total(dummy, dz), dummy_coef.k[-1] * DT_DAYS


def physical(config, state, exchange, ae, ground, sink, frac_bare):
    """A pure drop-in replacement for compact_water._physical in the warm domain."""
    return _physical(config, state, exchange, ae, ground, sink, frac_bare, unroll=1)
