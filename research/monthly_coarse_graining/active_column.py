"""Exact active mineral-column optimization for the paper PFT14 driver.

Preserve the complete all-tile assembly and native active main/dummy solves.
Inactive tiles supply only fields consumed by the runtime and daily flux
diagnostics. Their unexecuted solver intermediates are deliberately absent.
This hook is for independent tracing scopes in one process.
"""

from contextlib import contextmanager
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.sechiba import hydrol as hy

from .delivery_capture import verify

TILE = 3
NSTM = 6


class InactiveSolve(NamedTuple):
    mc_final: object
    ru_ns_final: object
    dr_ns_final: object
    water_table_depth: object
    under_mcr: object


class InactiveTile(NamedTuple):
    """Exact inactive fields consumed by the all-tile assembly."""

    surface: object
    infilt: object
    solve: InactiveSolve
    mclint_for_flux: object
    ru_ns_after_reinf: object
    water2infilt_after_reinf: object


class ActiveDummy(NamedTuple):
    """The source active solve and full-axis consumed dummy diagnostics."""

    active: object
    resolv_alt: object
    mc_after: object
    flux_bottom: object
    tmc: object


def require(ok, name):
    checkify.check(jnp.all(jnp.asarray(ok)), "active column domain: " + name)


def domain(kw):
    """Validate the exact inactive-column identities before skipping solves."""
    required = (
        "mc",
        "mcl",
        "mask_soiltile",
        "soiltile",
        "resolv",
        "njsc",
        "mcr",
        "mcs",
        "dz_mm",
        "zz_mm",
        "zmaxh_m",
        "dt_days",
        "mineral_tables",
        "rootsink",
        "profil_froz",
        "ae_ns",
        "precisol_ns",
        "tmc",
        "frac_bare_ns",
        "water2infilt",
        "reinfiltration_soil",
        "irrigation_soil",
        "reinf_slope",
        "subsinksoil",
        "zwt_force",
        "free_drain_coef",
        "evapot",
        "evapot_corr",
        "kfact_root",
        "ks",
        "kfact",
    )
    verify(all(kw.get(name) is not None for name in required), "active column domain: missing explicit input")
    mc, mask = jnp.asarray(kw["mc"]), jnp.asarray(kw["mask_soiltile"])
    verify(mc.shape == (1, 11, NSTM) and mask.shape == (1, NSTM), "PFT14 column shape")
    verify(
        not kw.get("check_cwrr", True) and not any(kw.get(k, False) for k in ("peat_hydro", "doponds", "tides")),
        "active column domain: unsupported static hydrology branch",
    )
    verify(
        kw["mineral_tables"] is not None and kw.get("peat_tables") is None,
        "active column domain: explicit mineral CWRR tables required",
    )
    verify(kw["kfact_layout"] == "point", "active column domain: point conductivity layout")
    expected = jnp.zeros_like(mask).at[0, TILE].set(1.0)
    inactive = 1.0 - expected
    require(mask == expected, "mask")
    require(kw["soiltile"] == expected, "area")
    require(kw["resolv"] == expected.astype(bool), "resolv")
    require(kw["njsc"] == 2, "USDA texture")
    require(jnp.abs(jnp.asarray(kw["mcr"]) - hy.USDA_MCR[1]) < 1e-14, "residual")
    require(jnp.abs(jnp.asarray(kw["mcs"]) - hy.USDA_MCS[1]) < 1e-14, "saturation")
    require(jnp.abs(jnp.asarray(kw["dt_days"]) - 1 / 48) < 1e-14, "half hour")
    require(jnp.asarray(kw["zmaxh_m"]) == 2.0, "depth")
    require(jnp.asarray(kw.get("min_sechiba", 1e-8)) == 1e-8, "minimum")
    require(jnp.asarray(kw["zz_mm"])[-1] == 2000.0, "bottom depth")
    require(jnp.asarray(kw["dz_mm"])[1:] > 0, "node spacing")
    require(jnp.isfinite(kw["dz_mm"]), "node spacing finite")
    for name in ("mc", "mcl", "rootsink"):
        require(jnp.asarray(kw[name]) * inactive[:, None, :] == 0, "inactive " + name)
    require(kw["profil_froz"] == 0, "entry ice")
    require(jnp.abs(jnp.asarray(kw["mcl"]) - mc) < 1e-12, "liquid entry")
    for name in ("ae_ns", "precisol_ns", "tmc", "frac_bare_ns"):
        require(jnp.asarray(kw[name]) * inactive == 0, "inactive " + name)
    for name in ("water2infilt", "reinfiltration_soil", "irrigation_soil", "reinf_slope", "subsinksoil"):
        require(jnp.asarray(kw[name]) == 0, name)
    require(kw["zwt_force"] > kw["zmaxh_m"], "forced water table")
    require(jnp.asarray(kw["free_drain_coef"])[:, TILE] == 1, "free drainage")
    free_drain = jnp.asarray(kw["free_drain_coef"])
    require(jnp.isfinite(free_drain) & (free_drain >= 0), "free drainage finite")
    require(jnp.asarray(kw["evapot"]) >= 0, "evaporation potential")
    require(jnp.isfinite(kw["evapot"]), "potential finite")
    require(jnp.isfinite(kw["evapot_corr"]), "corrected potential finite")
    require(jnp.asarray(kw["kfact_root"]) * inactive[:, None, :] == inactive[:, None, :], "inactive root conductivity")
    require(jnp.isfinite(kw["kfact_root"]), "root conductivity finite")
    # The original inactive infiltration loop evaluates exp(-flux/k_m).
    # With zero flux and positive denominator it gives exactly zero at every
    # node. Confirm the actual lower-bin conductivity, not a guessed value.
    ks = jnp.asarray(kw["ks"])
    kfact = jnp.asarray(kw["kfact"])
    verify(ks.size == 1 and kfact.shape == (1, 11), "active column domain: conductivity dimensions")
    require(jnp.isfinite(ks) & (ks > 0), "positive saturated conductivity")
    require(jnp.isfinite(kfact) & (kfact > 0), "positive conductivity factor")
    zero_mc = jnp.zeros_like(mc[:, :, TILE])
    coeff = hy.hydrol_soil_coef_mineral_profile_from_tables(
        mc=zero_mc,
        profil_froz=zero_mc,
        kfact_root=jnp.ones_like(zero_mc),
        tables=kw["mineral_tables"],
        mcr=kw["mcr"],
        mcs=kw["mcs"],
        ok_freeze_cwrr=kw.get("ok_freeze_cwrr", False),
    )
    require(jnp.isfinite(coeff.k) & (coeff.k >= 0), "inactive hydraulic conductivity")
    for name in ("a", "b", "d"):
        require(jnp.isfinite(getattr(coeff, name)), "inactive coefficient " + name)
    if kw.get("ok_freeze_cwrr", False):
        # Under actual freezing the infiltration branch uses k alone rather
        # than the mixed positive denominator. Existing wet/dry paper
        # windows are ice free; enforce the positive denominator either way.
        cold = jnp.asarray(kw["temp_hydro"])[:, 1:-1] < 273.15
        require(jnp.where(cold, coeff.k[:, 1:-1] > 0, True), "cold inactive conductivity")
    else:
        require(coeff.k >= 0, "nonnegative inactive conductivity")


def module_domain(kw):
    """Validate the vegetation/PFT restriction before the native flux split."""
    veget = jnp.asarray(kw["veget_max"])
    verify(veget.shape == (1, 14), "active column domain: PFT axis")
    require(veget == jnp.zeros_like(veget).at[0, 13].set(1.0), "PFT14 area")
    require(kw["vegtot"] == 1.0, "vegetated area")
    require(kw["tot_melt"] == 0, "snow melt")


def inactive_tile(kw, under):
    """Closed inactive path of the native tile assembly.

    Zero surface supply/extraction, no infiltrating water, the tridiagonal
    solver's resolv=False preserve branch, no ice, zero drainage mask, no
    forced water table, no over-saturation, and the final under-residual
    mask together give an exactly absent water column.
    """
    surface = hy.hydrol_soil_surface_water_setup(
        water2infilt=kw["water2infilt"],
        ae_ns_tile=kw["ae_ns_tile"],
        subsinksoil=kw["subsinksoil"],
        precisol_ns_tile=kw["precisol_ns_tile"],
        reinfiltration_soil=kw["reinfiltration_soil"],
        is_crop_soil=kw["is_crop_soil"],
        irrigation_soil_tile=kw["irrigation_soil_tile"],
    )
    zero = jnp.zeros_like(surface.flux_infilt)
    mc = jnp.zeros_like(kw["mc"])
    # The zero-flux native loop sets dt_remaining to zero at its first
    # middle node, because infilt_tmp=0 and dt_inf=dt_tmp.
    infilt = hy.HydrolSoilInfiltResult(mc, zero, zero, zero, zero, zero, None)
    wtd = hy.HydrolWaterTableDepthResult(jnp.full_like(zero, kw["undef_sechiba"]))
    solve = InactiveSolve(under.mc, zero, zero, wtd, under)
    return InactiveTile(surface, infilt, solve, mc, zero, zero)


def active_dummy(original, tiles, kw):
    """Run the native alternate residual and virtual evaporation on tile 4."""
    verify(len(tiles) == NSTM, "active column dummy tile count")
    require(kw["profil_froz"] == 0, "final ice")
    # Peat is disabled, so the native helper's local tile index does not
    # affect either the hydraulic table or residual-threshold selection.
    args = dict(kw)
    for name in ("profil_froz", "kfact_root"):
        args[name] = kw[name][:, :, TILE : TILE + 1]
    for name in ("free_drain_coef", "resolv", "mask_soiltile", "frac_bare_ns"):
        args[name] = kw[name][:, TILE : TILE + 1]
    penman = jnp.asarray(kw["evapot_penm"])
    args["evapot_penm"] = penman[:, TILE : TILE + 1] if penman.ndim == 2 else penman
    active = original((tiles[TILE],), **args)
    # Dummy starts from the final zero inactive profile. Its top flux is
    # evapot_penm * floor(0 + 1 - min_sechiba) = 0; neither conditional
    # tridiagonal sweep resolves the inactive point. Bottom flux has
    # mask=0. Its reconstructed water and integrated TMC are therefore zero.
    grid = jnp.zeros_like(kw["mask_soiltile"])
    # Retain native signed-zero reconstruction from the shared inactive
    # under-MCR result, including at the upper residual node.
    empty = tiles[0].solve.mc_final
    frozen = kw["profil_froz"][:, :, 0]
    liquid = hy.hydrol_mc_to_mcl(empty, frozen, kw["mcr"])
    first = hy.hydrol_mcl_to_mc_after_solve(liquid, empty, frozen, kw["mcr"]) if kw["ok_freeze_cwrr"] else liquid
    empty_after = hy.hydrol_mcl_to_mc_after_solve(liquid, first, frozen, kw["mcr"])
    empty_tmc = hy.hydrol_total_moisture_content(empty_after, kw["dz_mm"])
    mc = jnp.broadcast_to(empty_after[:, :, None], kw["profil_froz"].shape)
    tmc = jnp.broadcast_to(empty_tmc[:, None], grid.shape)
    return ActiveDummy(
        active,
        jnp.zeros_like(grid, dtype=bool).at[:, TILE].set(active.resolv_alt[:, 0]),
        mc.at[:, :, TILE].set(active.mc_after[:, :, 0]),
        grid.at[:, TILE].set(active.flux_bottom[:, 0]),
        tmc.at[:, TILE].set(active.tmc[:, 0]),
    )


@contextmanager
def installed():
    """Temporary exact optimization for a fresh physical JAX trace.

    Native all-tile assembly remains the owner of final liquid, freezing,
    moisture integration, routing, qflux and all exported field shapes.
    The fresh checked core avoids reusing a JIT traced before installation.
    The physical and optimized driver scan caches are kept distinct and the
    prior cache contents and Python bindings are restored on all exits.
    """
    original_module = hy.hydrol_module_explicit_step
    original_all = hy.hydrol_soil_all_tiles_explicit_step
    original_tile = hy.hydrol_soil_tile_explicit_step
    original_alt = hy.hydrol_alt_residual_all_tiles_from_results
    original_core = hy._hydrol_module_closure_core_jit
    scan_cache = driver._COMPILED_SECHIBA_SCAN_CACHE
    block_cache = driver._COMPILED_LATER_DAY_BLOCK_CACHE
    saved_scan, saved_block = dict(scan_cache), dict(block_cache)
    active_scope = False
    shared_under = None
    # Count Python tracing, *not* simulated steps. A stale JIT must not
    # silently turn an optimized comparison into another full control.
    traces = dict(module=0, active=0, inactive=0, dummy=0)

    def module(**kw):
        traces["module"] += 1
        module_domain(kw)
        return original_module(**kw)

    def all_tiles(**kw):
        nonlocal active_scope, shared_under
        verify(not active_scope, "nested active-column soil call")
        domain(kw)
        # All five inactive columns have the same zero profile, mineral
        # residual, depths and mask. Execute this inexpensive native
        # final correction once to retain signed zero in restart leaves.
        shared_under = hy.hydrol_soil_smooth_under_mcr(
            mc=jnp.zeros_like(kw["mc"][:, :, 0]),
            mcr=kw["mcr"],
            dz_mm=kw["dz_mm"],
            zmaxh_m=kw["zmaxh_m"],
            mask_soiltile=jnp.zeros_like(kw["mask_soiltile"][:, 0]),
            peat_hydro=False,
            soil_tile_index=1,
        )
        active_scope = True
        try:
            return original_all(**kw)
        finally:
            active_scope = False
            shared_under = None

    def tile(**kw):
        if active_scope:
            traces["active" if kw["soil_tile_index"] == TILE + 1 else "inactive"] += 1
        if not active_scope or kw["soil_tile_index"] == TILE + 1:
            return original_tile(**kw)
        return inactive_tile(kw, shared_under)

    def dummy(tiles, **kw):
        if not active_scope:
            return original_alt(tiles, **kw)
        traces["dummy"] += 1
        return active_dummy(original_alt, tiles, kw)

    def core(**kw):
        return hy._hydrol_module_closure_core(**kw)

    compiled_core = jax.jit(checkify.checkify(core), static_argnames=hy.HYDROL_MODULE_CLOSURE_JIT_STATIC_ARGNAMES)

    def dispatch(**kw):
        error, result = compiled_core(**kw)
        checkify.check_error(error)
        return result

    scan_cache.clear()
    block_cache.clear()
    hy.hydrol_module_explicit_step = module
    hy.hydrol_soil_all_tiles_explicit_step = all_tiles
    hy.hydrol_soil_tile_explicit_step = tile
    hy.hydrol_alt_residual_all_tiles_from_results = dummy
    hy._hydrol_module_closure_core_jit = dispatch
    try:
        yield traces
    finally:
        hy.hydrol_module_explicit_step = original_module
        hy.hydrol_soil_all_tiles_explicit_step = original_all
        hy.hydrol_soil_tile_explicit_step = original_tile
        hy.hydrol_alt_residual_all_tiles_from_results = original_alt
        hy._hydrol_module_closure_core_jit = original_core
        scan_cache.clear()
        scan_cache.update(saved_scan)
        block_cache.clear()
        block_cache.update(saved_block)
