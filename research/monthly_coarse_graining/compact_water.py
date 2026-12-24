"""Live half-hour water boundary for the warm, unponded PFT14 paper column."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol as hy

from .causal_water import Soil
from .flux_replay import uptake
from .water_ledger import settle, weights


class WaterState(NamedTuple):
    soil: Soil
    store: object  # intercepted canopy water, mm
    limit: object  # previous bare-soil evaporation beta, grid = tile
    ae: object  # previous tile evaporation, mm/step (signed)


class WaterExchange(NamedTuple):
    rain: object
    wet: object
    bare: object
    transpir: object
    potential: object
    penman: object  # HYDROL evapot_corr
    veget: object
    lai: object


class WaterConfig(NamedTuple):
    dz: object
    zz: object
    dh: object
    tables: object
    root_k: object
    throughfall: float
    interception_capacity: float


class WaterOutput(NamedTuple):
    ground: object
    intercepted: object
    ae: object
    sink: object
    transpiration: object
    runoff: object
    drain: object
    humrel: object
    growth: object
    litter: object
    soil_wet_litter: object
    mc_layh: object
    mcl_layh: object
    soilmoist: object
    shumdiag: object
    shumdiag_perma: object
    under: object
    feasible: object
    virtual_budget: object
    balance: object
    canopy_balance: object


class StaticUSDA2(WaterConfig):
    """Water thresholds compiled as in D2. Only created by a verified CPU binder."""

    __slots__ = ()


TEXTURES = (1, 2, 3, 4, 5, 7)


def _texture(njsc):
    value = np.asarray(njsc)
    if value.shape != (1,) or value.dtype.kind not in "iu" or value.item() not in TEXTURES:
        raise ValueError("expected one admitted USDA mineral texture code in 1, 2, 3, 4, 5 or 7")
    return jnp.asarray(value, dtype=jnp.int32)


def _threshold(table, njsc, dtype):
    if njsc is None:
        return table[1]
    return jnp.asarray(table, dtype=dtype)[njsc[0] - 1]


def texture_matches(config, njsc):
    """Guard dynamic site packets too. JAX clamps out-of-range table lookups."""
    if njsc.shape != (1,) or njsc.dtype.kind not in "iu":
        raise ValueError("expected one integral USDA mineral texture")
    admitted = jnp.any(njsc[0] == jnp.asarray(TEXTURES))
    mcr = _threshold(hy.USDA_MCR, njsc, config.dz.dtype)
    mcs = _threshold(hy.USDA_MCS, njsc, config.dz.dtype)
    return admitted & (config.tables.mc_lin[0, 0] == mcr) & (config.tables.mc_lin[-1, 0] == mcs)


def build_config(dz_mm, zz_mm, dh_mm=None, *, njsc=(2,), throughfall=0.3, interception_capacity=0.1):
    """Paper grid and the PFT14 mineral conductivity, once outside the scan."""
    dz, zz = (jnp.asarray(v, dtype=jnp.float64) for v in (dz_mm, zz_mm))
    if dz.shape != (11,) or zz.shape != (11,) or not np.isclose(float(dz.sum()), 2000.0):
        raise ValueError("Expected the paper's 11-node, 2 m HYDROL grid")
    dh = weights(dz) if dh_mm is None else jnp.asarray(dh_mm, dtype=dz.dtype)
    if dh.shape != dz.shape:
        raise ValueError("Hydrology layer thickness must match the nodal grid")
    njsc = _texture(njsc)
    one = jnp.ones(1, dtype=dz.dtype)
    tables = hy.build_mineral_cwrr_tables(njsc, one * _threshold(hy.USDA_MCS, njsc, dz.dtype), zz / 1000.0)
    root_k = hy._hydrol_vegupd_kfact_root_jit(
        veget=jnp.array([[0.0, 1.0]]),
        veget_max=jnp.array([[0.0, 1.0]]),
        soiltile=one[:, None],
        vegtot=one,
        humcste=jnp.array([0.0, 0.8]),
        zz_mm=zz,
        njsc=njsc,
        pref_indices=(0, 0),
        peat_hydro=False,
    )[-1][:, :, 0]
    return WaterConfig(dz, zz, dh, tables, root_k, throughfall, interception_capacity)


def interception(config, state, exchange):
    """Active tree branch of hydrol_canop (hydrol.f90 4992–5117)."""
    rain, veget = exchange.rain, exchange.veget
    capacity = config.interception_capacity * veget * exchange.lai
    work = state.store - exchange.wet
    intercepted = veget * (1.0 - config.throughfall) * rain
    work = work + intercepted
    store = jnp.minimum(work, capacity)
    gap = (1.0 - veget) * rain
    ground = veget * config.throughfall * rain + work - store + gap
    return store, intercepted, ground


def split_evaporation(state, bare, frac_bare):
    """Single active tile split with previous ae and grid/tile beta gates."""
    old_active = state.ae > 1.0e-8
    limit_active = state.limit > 1.0e-8
    has_gap = frac_bare > 1.0e-8
    scaled_old = jnp.where(
        state.ae > 1000.0 * state.ae,
        0.0,
        state.ae * bare / jnp.where(old_active, state.ae, 1.0),
    )
    scaled_limit = bare * state.limit / jnp.where(limit_active, state.limit, 1.0)
    scaled_gap = jnp.where(has_gap, bare * frac_bare / jnp.where(has_gap, frac_bare, 1.0), 0.0)
    return jnp.where(
        old_active,
        jnp.where(limit_active, scaled_limit, scaled_old),
        jnp.where(has_gap, jnp.where(limit_active, scaled_limit, scaled_gap), state.ae),
    )


def moisture_diagnostics(config, mc, last_roots, under, njsc=(2,)):
    """Post-solve thermal and stomatal moisture, with liquid reconstruction."""
    if isinstance(config, StaticUSDA2):
        njsc = jnp.array([2])
        mcr = hy.USDA_MCR[1]
    else:
        mcr = _threshold(hy.USDA_MCR, njsc, mc.dtype)
    mcl = hy.hydrol_mc_to_mcl(mc, jnp.zeros_like(mc), mcr)[0]
    layer = hy.hydrol_soil_layer_diagnostics(mc=mc, mcl=mcl, dz_mm=config.dz, njsc=njsc)
    roots = jnp.stack((jnp.zeros_like(last_roots), last_roots))[None]
    stress = hy.hydrol_water_stress_diagnostics(
        layer=layer,
        nroot=roots,
        vegetmax_soil_tile=jnp.array([[0.0, 1.0]], dtype=mc.dtype),
        is_under_mcr=jnp.atleast_1d(under),
        njsc=njsc,
        soil_tile_index=4,
        dyn_nroot_larix=True,
        is_tree=jnp.array([False, True]),
        znt=config.zz / 1000.0,
    )
    one = jnp.ones((1, 1), dtype=mc.dtype)
    aggregate = hy.hydrol_soilmoist_aggregates(
        mc=mc[None, :, None], mcl=mcl[None, :, None], soiltile=one, vegtot=one[:, 0], dz_mm=config.dz
    )
    shum = hy.hydrol_shumdiag(
        mc=mc[None, :, None],
        soil_wet_ns=stress.soil_wet_ns[..., None],
        soilmoist=aggregate.soilmoist,
        soiltile=one,
        dh_mm=config.dh,
        dz_mm=config.dz,
        njsc=njsc,
    )
    new = Soil(mc, stress.nroot[0, 1], stress.us[0, 1])
    return new, stress.humrelv[0, 1], stress.vegstressv[0, 1], aggregate, shum


def _litter(config, mc, njsc=(2,)):
    return tuple(
        hy._hydrol_top_partial_moisture(profile, config.dz, 4)[0]
        for profile in (
            mc,
            jnp.full_like(mc, _threshold(hy.USDA_MCW, njsc, mc.dtype)),
            jnp.full_like(mc, _threshold(hy.USDA_MCR, njsc, mc.dtype)),
            jnp.full_like(mc, _threshold(hy.USDA_MCF, njsc, mc.dtype)),
        )
    )


def _bare_limit(tmc, dummy, bottom, potential, frac_bare, litter, wilt, residual, under):
    """Native grid/tile beta, including the strict litter and 1e-3 gates."""

    def matrix(x):
        return jnp.reshape(x, (1, 1))

    one = jnp.ones((1, 1), dtype=jnp.asarray(tmc).dtype)
    return hy.hydrol_evap_bare_limit_diagnostic(
        tmcint=matrix(tmc),
        tmc_dummy=matrix(dummy),
        flux_bottom=matrix(bottom),
        mask_soiltile=one,
        frac_bare_ns=matrix(frac_bare),
        vegtot=one[:, 0],
        evapot=jnp.atleast_1d(potential),
        tmc_litter=matrix(litter),
        tmc_litter_wilt=matrix(wilt),
        tmc_litter_res=matrix(residual),
        is_under_mcr=matrix(under),
    ).evap_bare_lim[0]


def _physical(config, state, exchange, ae, ground, sink, frac_bare, njsc):
    mc = state.soil.mc[None]
    one = jnp.ones(1, dtype=mc.dtype)
    zero = jnp.zeros_like(one)
    mcr, mcs = one * _threshold(hy.USDA_MCR, njsc, mc.dtype), one * _threshold(hy.USDA_MCS, njsc, mc.dtype)
    ice = jnp.zeros_like(mc)
    # Warm case contract. In the native kernel temperature affects only the
    # below-freezing infiltration gate. Keep OK_FREEZE_CWRR for post-solve routing.
    tile = hy.hydrol_soil_tile_explicit_step(
        water2infilt=zero,
        ae_ns_tile=jnp.atleast_1d(ae),
        subsinksoil=zero,
        precisol_ns_tile=jnp.atleast_1d(ground),
        reinfiltration_soil=zero,
        is_crop_soil=False,
        mc=mc,
        mcl=hy.hydrol_mc_to_mcl(mc, ice, mcr),
        profil_froz=ice,
        mcr=mcr,
        mcs=mcs,
        dz_mm=config.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one,
        rootsink=sink[None],
        resolv=one.astype(bool),
        mask_soiltile=one,
        kfact_root=config.root_k,
        ks=hy.USDA_KS,
        kfact=config.tables.kfact.T,
        kfact_layout="point",
        njsc=jnp.array([2]) if njsc is None else njsc,
        mineral_tables=config.tables,
        reinf_slope=zero,
        soil_tile_index=4,
        ok_freeze_cwrr=True,
        temp_hydro=jnp.full_like(mc, 273.15),
        route_over_mcs=True,
        correct_negative_runoff=True,
        zz_mm=config.zz,
        zmaxh_m=2.0,
        smooth_under_mcr=True,
    )
    dummy = hy.hydrol_alt_residual_all_tiles_from_results(
        (tile,),
        profil_froz=ice[..., None],
        kfact_root=config.root_k[..., None],
        mineral_tables=config.tables,
        mcr=mcr,
        mcs=mcs,
        dz_mm=config.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one[:, None],
        resolv=one[:, None].astype(bool),
        mask_soiltile=one[:, None],
        evapot=jnp.atleast_1d(exchange.potential),
        evapot_penm=jnp.atleast_1d(exchange.penman),
        frac_bare_ns=jnp.reshape(frac_bare, (1, 1)),
        ok_freeze_cwrr=True,
    )
    solve = tile.solve
    tmc = hy.hydrol_total_moisture_content(solve.mc_final, config.dz)[0]
    return (
        solve.mc_final[0],
        solve.ru_ns_final[0],
        solve.dr_ns_final[0],
        solve.under_mcr.is_under_mcr[0],
        tmc,
        dummy.tmc[0, 0],
        dummy.flux_bottom[0, 0],
    )


def step(config, state, exchange, proposal=None, *, njsc=(2,)):
    """Advance the current canopy and soil. A proposal replaces both CWRR solves.

    Flux inputs and outputs are signed mm per half-hour. The physical branch
    is static when proposal is None. The learned branch settles the 13 physical
    proposals on its own entering soil using the paper ledger switches.
    All state and moisture output leaves are compatible with a JAX scan.
    """
    store, intercepted, ground = interception(config, state, exchange)
    frac_bare = 1.0 - exchange.veget
    ae = split_evaporation(state, exchange.bare, frac_bare)
    if isinstance(config, StaticUSDA2):
        njsc = None
    sink = uptake(state.soil.us, exchange.transpir)
    net = ground - ae
    if proposal is None:
        mc, runoff, drain, under, tmc, dummy, bottom = _physical(
            config, state, exchange, ae, ground, sink, frac_bare, njsc
        )
        feasible = jnp.all(jnp.isfinite(mc) & (mc > 0.0))
    else:
        out = settle(
            config.dz,
            state.soil,
            net,
            exchange.transpir,
            proposal,
            exchange.potential,
            frac_bare,
            exact_floor=True,
            ok_freeze_cwrr=True,
        )
        mc, runoff, drain, under, feasible = out.soil.mc, out.runoff, out.drain, out.under, out.feasible
        tmc = jnp.where(exchange.potential > 1.0e-8, proposal[-1] * exchange.potential, 0.0)
        dummy = bottom = jnp.zeros_like(tmc)

    soil, humrel, growth, aggregate, shum = moisture_diagnostics(config, mc, state.soil.roots, under, njsc)
    litter, wilt, residual, field = _litter(config, mc, njsc)
    # The decoder ledger already evaluated the native beta diagnostic.
    # A second top-layer reduction in a different order can change the
    # strict litter > residual test by one ulp even when nodes 1–5 are
    # all exactly MCR (109, source step 718415). Never alter the threshold.
    limit = (
        _bare_limit(tmc, dummy, bottom, exchange.potential, frac_bare, litter, wilt, residual, under)
        if proposal is None
        else out.limit
    )
    wet_litter = jnp.clip((litter - wilt) / (field - wilt), 0.0, 1.0)
    transpiration = sink.sum()
    balance = jnp.dot(weights(config.dz), mc - state.soil.mc) - net + transpiration + runoff + drain
    canopy_balance = store - state.store + exchange.wet + ground - exchange.rain
    return WaterState(soil, store, limit, ae), WaterOutput(
        ground=ground,
        intercepted=intercepted,
        ae=ae,
        sink=sink,
        transpiration=transpiration,
        runoff=runoff,
        drain=drain,
        humrel=humrel,
        growth=growth,
        litter=litter,
        soil_wet_litter=wet_litter,
        mc_layh=aggregate.mc_layh[0],
        mcl_layh=aggregate.mcl_layh[0],
        soilmoist=aggregate.soilmoist[0],
        shumdiag=shum.shumdiag[0],
        shumdiag_perma=shum.shumdiag_perma[0],
        under=under,
        feasible=feasible & jnp.isfinite(limit),
        virtual_budget=tmc - dummy - bottom,
        balance=balance,
        canopy_balance=canopy_balance,
    )
