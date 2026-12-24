"""Source-admitted initial state and JAX annual transitions of the compact column."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver import restart_state
from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import hydrol as hy

from . import compact_carbon as c
from . import compact_exchange as x
from . import compact_heat as t
from . import compact_surface as s
from . import compact_water as w
from .causal_water import Soil
from .delivery_capture import SLOW, verify
from .native_carbon_inputs import validate_deck


class Fast(NamedTuple):
    soil: w.WaterState
    thermal: t.CompactHeatState
    surface: s.CompactSurfaceState
    ground_temperature: object
    qsurf: object
    rstruct: object
    humrel: object


class Column(NamedTuple):
    fast: Fast
    plant: c.CompactCarbonState
    inundation: object
    clock: object


class Site(NamedTuple):
    water: w.WaterConfig
    heat: t.CompactHeatStatic
    surface: s.CompactSurfaceStatic
    exchange: x.ExchangeTemplate
    geometry: c.CarbonGeometry
    initial_roots: object
    arjv: object
    salt: object
    tide: object
    z_soil: object
    rprof: object
    aeration: dict
    snow: dict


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
    np.testing.assert_array_equal(h["njsc"], 2)
    np.testing.assert_array_equal(h["free_drain_coef"], 1.0)
    np.testing.assert_array_equal(h["snowrho"], 50.0)
    np.testing.assert_array_equal(h["snowtemp"], 273.15)
    verify(np.min(np.asarray(h["zwt_force"])) >= 1e19, "imposed water table")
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
        w.build_config(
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


def moisture(shumdiag_perma, mc, liquid, total):
    """sechiba_main 1093–1118, including the PFT total-MC copy and shared mm."""
    pft = jnp.stack((jnp.zeros_like(mc), mc), axis=-1)[None]
    return t.CompactHeatMoisture(
        shumdiag_perma[None],
        mc[None],
        liquid[None],
        total[None],
        pft,
        pft,
        jnp.broadcast_to(total[None, :, None], pft.shape),
    )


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
    _, _, _, agg, sh = w.moisture_diagnostics(site.water, soil.mc, soil.roots, jnp.asarray(False), site.heat.njsc)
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
