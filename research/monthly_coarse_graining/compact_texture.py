"""Warm single active-column physical driver for USDA mineral textures 1–4.

The numeric packets remain those of compact_prepare and compact_model.
The authoritative Fortran one-based texture is Site.heat.njsc; the water
configuration is built from that same source code at admission.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver import restart_state
from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th

from . import compact_carbon as c
from . import compact_exchange as x
from . import compact_fast, compact_water_scan
from . import compact_heat as t
from . import compact_heat_scan as heat
from . import compact_surface as s
from . import compact_water as w
from .causal_water import Soil
from .compact_model import Daily
from .compact_prepare import Column, Fast, Site, moisture
from .delivery_capture import SLOW, verify
from .native_carbon_inputs import validate_deck

TEXTURES = (1, 2, 3, 4)


def _texture(njsc):
    value = np.asarray(njsc)
    if value.shape != (1,) or value.dtype.kind not in "iu" or value.item() not in TEXTURES:
        raise ValueError("expected one admitted USDA mineral texture code in 1–4")
    return jnp.asarray(value, dtype=jnp.int32)


def _threshold(table, njsc, dtype):
    return jnp.asarray(table, dtype=dtype)[njsc[0] - 1]


def build_config(njsc, dz_mm, zz_mm, dh_mm=None, *, throughfall=0.3, interception_capacity=0.1):
    """Paper grid and the PFT14 mineral conductivity, once outside the scan."""
    dz, zz = (jnp.asarray(v, dtype=jnp.float64) for v in (dz_mm, zz_mm))
    if dz.shape != (11,) or zz.shape != (11,) or not np.isclose(float(dz.sum()), 2000.0):
        raise ValueError("Expected the paper's 11-node, 2 m HYDROL grid")
    dh = w.weights(dz) if dh_mm is None else jnp.asarray(dh_mm, dtype=dz.dtype)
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
    return w.WaterConfig(dz, zz, dh, tables, root_k, throughfall, interception_capacity)


def moisture_diagnostics(config, mc, last_roots, under, njsc):
    """Post-solve thermal and stomatal moisture, with liquid reconstruction."""
    mcl = hy.hydrol_mc_to_mcl(mc, jnp.zeros_like(mc), _threshold(hy.USDA_MCR, njsc, mc.dtype))[0]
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


def _litter(config, mc, njsc):
    return tuple(
        hy._hydrol_top_partial_moisture(profile, config.dz, 4)[0]
        for profile in (
            mc,
            jnp.full_like(mc, _threshold(hy.USDA_MCW, njsc, mc.dtype)),
            jnp.full_like(mc, _threshold(hy.USDA_MCR, njsc, mc.dtype)),
            jnp.full_like(mc, _threshold(hy.USDA_MCF, njsc, mc.dtype)),
        )
    )


def check_domain(ctx, packet):
    """Positive branch admission. Flags alone do not imply an active peat tile."""
    verify(ctx.dt_sechiba == 1800 and ctx.runtime.dt_stomate == 86400, "time steps")
    verify(ctx.forcing_split == 12 and ctx.forcing_nb_spread == 6, "forcing preparation")
    verify(ctx.ok_freeze_cwrr and ctx.hydrol_dyn_nroot_larix and ctx.hydrol_ok_leak, "hydrol switches")
    verify(
        not any(
            (
                ctx.hydrol_do_ponds,
                ctx.hydrol_tides,
                ctx.hydrol_soil_peat_hydro,
                ctx.thermosoil_satsoil,
                ctx.stomate_ok_dgvm,
                ctx.peat_occur,
                ctx.hydrol_agri_peat,
                ctx.dyn_peat,
                *ctx.ok_laidev,
            )
        ),
        "domain",
    )
    verify(ctx.fire_disable and ctx.rough_dyn and ctx.ok_explicitsnow, "surface or fire")
    verify(ctx.sechiba_qsint == 0.1 and ctx.hydrol_throughfall_by_pft[13] == 30, "interception")
    verify(ctx.ext_coeff_vegetfrac[13] == 1 and ctx.hydrol_humcste[13] == 0.8, "canopy or roots")
    verify(restart_state.restart_thermosoil_initialization_supported(ctx), "restart physics")
    from jax_orchidee.driver.init import parse_run_def_bool

    verify(int(ctx.run_def_values["BEDROCK_FLAG"]) == 0, "bedrock")
    verify(parse_run_def_bool(ctx.run_def_values["OK_FREEZE_THERMIX"]), "freeze configuration")
    np.testing.assert_array_equal(ctx.first_step_bundle.vegetation.soiltile, [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    h = packet.fields_by_component["hydrol_previous_step_state"]
    for k in (
        "water2infilt",
        "profil_froz_hydro_ns",
        "snow",
        "snowdz",
        "snow_nobio",
        "wt_ab",
        "wt_ab_tide",
        "flood_res",
    ):
        np.testing.assert_array_equal(h[k], 0, err_msg=k)
    _texture(h["njsc"])
    source_texture = ctx.first_step_bundle.static_trace_fields.njsc
    if source_texture is not None:
        np.testing.assert_array_equal(h["njsc"], source_texture)
    np.testing.assert_array_equal(h["free_drain_coef"], 1.0)
    np.testing.assert_array_equal(h["snowrho"], 50.0)
    np.testing.assert_array_equal(h["snowtemp"], 273.15)
    verify(np.min(np.asarray(h["zwt_force"])) >= 1e19, "imposed water table")
    ptn = np.asarray(packet.fields_by_component["thermosoil_previous_step_state"]["ptn"])[..., [0, 13]]
    verify(np.all(ptn > th.ZERO_CELSIUS + th.FR_DT / 2.0), "warm soil at restart")
    verify(np.asarray(packet.fields_by_component[SLOW]["altmax"])[0, 13] > ctx.hydrol_depth_max_h, "root depth")


def initialize(ctx, packet, start, salinity, tide):
    """Materialize the pre-firstcall state once. No future simulated fields enter."""
    check_domain(ctx, packet)
    params = validate_deck(ctx.run_def_values, start)
    fields = packet.fields_by_component
    d, h = fields["diffuco_previous_step_state"], fields["hydrol_previous_step_state"]
    slow = fields[SLOW]
    grid = ctx.cwrr_grid
    heat = t.CompactHeatStatic(
        *map(
            jnp.asarray,
            (
                h["njsc"],
                fields["thermosoil_previous_step_state"]["refSOC"],
                [[0.0, 1.0]],
                grid.dlt,
                grid.dz1,
                grid.zlt,
                grid.znt,
                grid.dz5,
                ctx.dt_sechiba,
            ),
        )
    )
    # hydrol_var_init 4097–4143. In this fully thawed branch the active
    # layer contains every node. Reconstruct nroot, never carry last year's.
    roots = hy.hydrol_nroot_from_humcste(
        humcste=ctx.hydrol_humcste,
        dz_mm=ctx.hydrol_dz_mm,
        zz_mm=ctx.hydrol_zz_mm,
        altmax=slow["altmax"],
        ok_pc=ctx.hydrol_ok_pc,
        ok_leak=ctx.hydrol_ok_leak,
    )[0, 13]
    salt = df.assemble_pft14_control_salinity_first_step(
        salinity=salinity,
        control_salinity_min=ctx.control_salinity_min,
    ).payload["control_salinity"]
    tree = ctx.diffuco_inundation_static.payload
    site = Site(
        build_config(
            h["njsc"],
            ctx.hydrol_dz_mm,
            ctx.hydrol_zz_mm,
            ctx.hydrol_dh_mm,
            throughfall=float(ctx.hydrol_throughfall_by_pft[13]) / 100.0,
            interception_capacity=ctx.sechiba_qsint,
        ),
        heat,
        s.build_static(packet, ctx.run_def_values),
        x.template_from_run_def(ctx.run_def_values),
        c.geometry_from_diaglev(ctx.diaglev),
        roots,
        float(ctx.run_def_values["ARJV__00014"]),
        jnp.asarray(salt).reshape(()),
        jnp.asarray(tide),
        jnp.asarray(tree["z_soil"]),
        jnp.asarray(tree["rprof"]),
        {
            k: getattr(ctx, k)
            for k in ("control_inudate_min", "agb_agr_ven_all_st", "agb_agr_ven_all_pn", "h_agr_max_st", "h_agr_max_pn")
        },
        {k: jnp.asarray(h[k]) for k in ("snowdz", "snowtemp", "snowrho")},
    )
    # hydrol_init 2821–2832,3040–3050. No exceptional whole layer may be
    # present at admission. Future finite single-tile US cannot be exceptional
    # simultaneously in all 14 PFTs and six tiles (inactive entries are zero).
    us = hy.hydrol_init_us_state(us=fields["sechiba_finalize_state"]["us"], run_def_values=ctx.run_def_values).us
    np.testing.assert_array_equal(us, h["us"])
    for k in ("qsintveg", "humrel", "evap_bare_lim"):
        np.testing.assert_array_equal(h[k], d[k])
    water = w.WaterState(
        Soil(h["mc"][0, :, 3], roots, us[0, 13, 3]), h["qsintveg"][0, 13], d["evap_bare_lim"][0], h["ae_ns"][0, 3]
    )
    fast = Fast(
        water,
        t.compact_heat_state_from_packet(packet),
        s.compact_surface_state_from_packet(packet),
        d["temp_sol"][0],
        d["qsurf"][0],
        d["rstruct"][0, 13],
        d["humrel"][0, 13],
    )
    state = Column(fast, c.from_native_packet(packet), d["control_inudate"][0], start["initial_clock"])
    verify(all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(state)), "non-finite compact state")
    return site, jax.tree.map(jnp.asarray, state), jnp.asarray(params)


def reset(site, state, pb):
    """Annual source firstcall with live carbon, roots, liquid water and heat."""
    fast, plant = state.fast, state.plant
    carbon = plant.carbon[:12]
    # diffuco_main 470–622. Keep the full biomass part axis to use the
    # source ventilation equations and their derivatives at every restart.
    biomass = jnp.zeros((1, 14, 12, 1), dtype=carbon.dtype).at[0, 13, :, 0].set(carbon)
    control = df.mangrove_control_inundation(
        df.ControlInundateInputs(
            z_soil=site.z_soil, rprof=site.rprof, tide_height=site.tide, biomass=biomass, pft_index=13
        ),
        **site.aeration,
    ).control_inudate[0]
    soil = fast.soil.soil._replace(roots=site.initial_roots)
    water = fast.soil._replace(soil=soil)
    # Rebuild only the two non-persisted thermal diagnostics and the initial
    # temperature. The saved linear-system coefficients stay intact.
    _, _, _, agg, sh = moisture_diagnostics(site.water, soil.mc, soil.roots, jnp.asarray(False), site.heat.njsc)
    water_to_heat = moisture(sh.shumdiag_perma[0], agg.mc_layh[0], agg.mcl_layh[0], agg.soilmoist[0])
    static = site.heat
    thermal = fast.thermal
    cap, diag = restart_state._restart_thermal_properties(
        moisture=water_to_heat._asdict(),
        ptn=thermal.ptn,
        njsc=static.njsc,
        veget_max=static.veget_max,
        shum_ngrnd_permalong=thermal.shum_ngrnd_permalong,
        refsoc=static.refsoc,
        pb=pb[None],
        znt=static.znt,
        zlt=static.zlt,
        dz5=static.dz5,
        dlt=static.dlt,
        ok_laidev=(False, False),
        satsoil=False,
        freeze_thermix=True,
        brk_flag=0,
        nslm=11,
        nvm=2,
        **site.snow,
    )
    thermal = thermal._replace(pcapa_en=cap, stempdiag=diag, temp_sol_beg=fast.ground_temperature[None])
    checkify.check(jnp.isfinite(control) & jnp.all(jnp.isfinite(cap)), "annual firstcall")
    return state._replace(
        fast=fast._replace(soil=water, thermal=thermal),
        plant=plant._replace(firstcall_season=jnp.asarray(True)),
        inundation=control,
    )


def water_step(config, state, exchange, njsc, *, physical=compact_water_scan.physical):
    """Physical arm of compact_water.step using native texture thresholds."""
    store, intercepted, ground = w.interception(config, state, exchange)
    frac_bare = 1.0 - exchange.veget
    ae = w.split_evaporation(state, exchange.bare, frac_bare)
    sink = w.uptake(state.soil.us, exchange.transpir)
    net = ground - ae
    mc, runoff, drain, under, tmc, dummy, bottom = physical(config, state, exchange, ae, ground, sink, frac_bare)
    feasible = jnp.all(jnp.isfinite(mc) & (mc > 0.0))
    soil, humrel, growth, aggregate, shum = moisture_diagnostics(config, mc, state.soil.roots, under, njsc)
    litter, wilt, residual, field = _litter(config, mc, njsc)
    limit = w._bare_limit(tmc, dummy, bottom, exchange.potential, frac_bare, litter, wilt, residual, under)
    wet_litter = jnp.clip((litter - wilt) / (field - wilt), 0.0, 1.0)
    transpiration = sink.sum()
    balance = jnp.dot(w.weights(config.dz), mc - state.soil.mc) - net + transpiration + runoff + drain
    canopy_balance = store - state.store + exchange.wet + ground - exchange.rain
    return w.WaterState(soil, store, limit, ae), w.WaterOutput(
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


def _advance(site, state, params, day, factors, *, trace=False):
    """The compact_model.advance physical daily arm and source checks."""
    checkify.check(state.clock + 48 == day.end_clock, "non-consecutive source clock")
    state = jax.lax.cond(day.new_year, lambda q: reset(site, q, day.air.pb[0]), lambda q: q, state)

    def selected(config, column, exchange):
        return water_step(config, column, exchange, site.heat.njsc)

    def step(fast, air):
        return compact_fast._half_hour(site, state.plant, fast, air, state.inundation, factors, selected, trace=trace)

    fast, (forcing, ledger, detail) = jax.lax.scan(step, state.fast, day.air)
    plant, result = c.carbon_step(state.plant, forcing, params, site.geometry)
    checkify.check(result.valid, "unsupported daily plant transition")
    checkify.check(jnp.abs(result.balance) < 1e-8, "live carbon balance")
    obs = jnp.stack((result.gpp, result.npp, result.agb, result.bgb, result.resp_maint, result.resp_growth))
    peaks = jax.tree.map(lambda x: jnp.max(jnp.abs(x)), ledger)
    summary = peaks._replace(
        heat_min=jnp.min(ledger.heat_min),
        water_available=jnp.sum(ledger.water_available),
        active_roots=ledger.active_roots[-1],
        runoff=jnp.sum(ledger.runoff),
        drainage=jnp.sum(ledger.drainage),
    )
    checkify.check(
        (summary.soil < 1e-8) & (summary.canopy < 1e-8) & (summary.evaporation < 1e-8) & (summary.energy < 1e-7),
        "water or energy imbalance",
    )
    daily = Daily(
        obs,
        result,
        summary,
        fast.soil.soil.roots,
        fast.soil.soil.mc,
        fast.thermal.ptn[0, :, 1],
        state.inundation,
        day.end_clock,
    )
    return Column(fast, plant, state.inundation, day.end_clock), (daily, detail) if trace else daily


def integrate(site, initial, params, days, *, remat=False, trace=False):
    """Advance a prepared physical column. Call with jax.jit(checkify.checkify(...))."""
    if params.shape != (4,) or days.met.shape[1:] != (48, 13):
        raise ValueError("expected four physical parameters and 48 intervals")
    njsc = site.heat.njsc
    checkify.check(jnp.all((njsc >= 1) & (njsc <= 4)), "unsupported USDA mineral texture")
    mcr = _threshold(hy.USDA_MCR, njsc, site.water.dz.dtype)
    mcs = _threshold(hy.USDA_MCS, njsc, site.water.dz.dtype)
    checkify.check(
        (site.water.tables.mc_lin[0, 0] == mcr) & (site.water.tables.mc_lin[-1, 0] == mcs),
        "hydraulic/thermal texture mismatch",
    )
    factors = heat.prepare_factors(site.heat)

    def step(state, day):
        return _advance(site, state, params, day, factors, trace=trace)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, days)
