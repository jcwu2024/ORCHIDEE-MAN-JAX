"""Single-tile CWRR binding to the complete JAX phase kernels.

The two fractions are different diagnostics. HYDROL uses the incoming thermal
profile and its own layer grid, twice at the same temperature. THERMOSOIL
computes its phase and next coefficients only after the water step. There is
no tunable temperature threshold and no warm approximation in this mode.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver.init import parse_run_def_bool, parse_run_def_float
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import compact_water as water
from research.monthly_coarse_graining.delivery_capture import verify

from . import snow as explicit

FLAGS = dict(
    OK_FREEZE=True,
    OK_FREEZE_CWRR=True,
    OK_FREEZE_THERMIX=True,
    OK_THERMODYNAMICAL_FREEZING=True,
    OK_EXPLICITSNOW=True,
    OK_PC=False,
    OK_LEAK=True,
    dyn_nroot_larix=True,
    NEW_WATSTRESS=False,
    use_refSOC=True,
    use_refSOC_hydrol=False,
    USE_SOILC_TEMPDIFF=True,
    CHECK_CWRR=False,
)
CONSTANTS = dict(FR_DT=2.0, FROZ_FRAC_CORR=1.0, SMTOT_CORR=2.0, MAX_FROZ_HYDRO=1.0)


def check_deck(deck):
    """Additional restrictions on top of the original cold and texture checks."""
    values = {}
    for line in deck.decode().splitlines():
        name, sep, value = line.partition(" = ")
        verify(sep and name and name not in values, "materialized run.def")
        values[name] = value
    for key, expected in FLAGS.items():
        verify(key in values and parse_run_def_bool(values[key]) == expected, "unsupported " + key)
    for key, expected in CONSTANTS.items():
        verify(key in values and parse_run_def_float(values, key) == expected, "unsupported " + key)
    return {**FLAGS, **CONSTANTS}


class Phase(NamedTuple):
    """Persist actual liquid and the post-solve diagnostic alongside the ordinary column."""

    column: cp.Column
    liquid: object
    frozen: object

    @property
    def clock(self):
        return self.column.clock


def warm_origin(column):
    """Only for a verified clock-zero packet or the end of an audited, wholly warm prefix."""
    mc = np.asarray(column.fast.soil.soil.mc)
    ptn = np.asarray(column.fast.thermal.ptn)
    verify(mc.shape == (11,) and np.isfinite(mc).all() and (mc > 0).all(), "initial moisture")
    verify(
        ptn.shape == (1, 32, 2) and np.isfinite(ptn).all() and ptn.min() > th.ZERO_CELSIUS + th.FR_DT / 2,
        "requires the source liquid profile at a cold boundary",
    )
    return Phase(column, mc.copy(), np.zeros_like(mc))


def check_surface(air, depth, snow, flood, surface):
    # diffuco_comb 3135–3149 is controlled by AIR. enerbil 1561–1562 and
    # 1919–1923 require actual snow depth. Do not clamp a snow-free skin.
    checkify.check(jnp.all(jnp.isfinite(air) & (air > th.ZERO_CELSIUS)), "unsupported cold air")
    checkify.check(jnp.all(depth == 0) & (snow == 0.0) & (flood == 0.0), "unsupported snow or flood")
    checkify.check(jnp.isfinite(surface) & (surface > 0), "invalid surface temperature")


def entering(site, ptn, mc):
    """hydrol_soil 5673–5684, hydrol_calculate_temp_hydro 9597–9662."""
    checkify.check(jnp.all(jnp.isfinite(ptn) & (ptn > 0)), "invalid entering soil temperature")
    frozen, _, temp = hy.hydrol_first_step_profil_froz_from_arrays(
        ptn=ptn,
        veget_max=site.heat.veget_max,
        mc=mc[None, :, None],
        njsc=site.heat.njsc,
        zz_mm=site.water.zz,
        dh_mm=site.water.dh,
        diaglev_m=site.heat.znt[:11],
        snowdz=site.snow["snowdz"],
        ok_explicitsnow=True,
        peat_hydro=False,
        ok_thermodynamical_freezing=True,
    )
    return frozen[0, :, 0], temp


def refresh(site, temp, mc):
    """hydrol_soil 6884–6897. Same temperature, final normal mc."""
    return hy.hydrol_soil_froz_profile(
        temp_hydro=temp,
        mc=mc[None, :, None],
        njsc=site.heat.njsc,
        dh_mm=site.water.dh,
        peat_hydro=False,
        ok_thermodynamical_freezing=True,
    )[0, :, 0]


def diagnostics(site, mc, liquid, roots, under):
    """The liquid profile drives stress. PFT tile exports follow hydrol_soil 6734–6739."""
    config = site.water
    njsc = site.heat.njsc
    layer = hy.hydrol_soil_layer_diagnostics(mc=mc, mcl=liquid, dz_mm=config.dz, njsc=njsc)
    stress = hy.hydrol_water_stress_diagnostics(
        layer=layer,
        nroot=jnp.stack((jnp.zeros_like(roots), roots))[None],
        vegetmax_soil_tile=site.heat.veget_max,
        is_under_mcr=jnp.atleast_1d(under),
        njsc=njsc,
        soil_tile_index=4,
        dyn_nroot_larix=True,
        is_tree=jnp.array([False, True]),
        znt=site.heat.znt[:11],
    )
    one = jnp.ones((1, 1), dtype=mc.dtype)
    agg = hy.hydrol_soilmoist_aggregates(
        mc=mc[None, :, None], mcl=liquid[None, :, None], soiltile=one, vegtot=one[:, 0], dz_mm=config.dz
    )
    shum = hy.hydrol_shumdiag(
        mc=mc[None, :, None],
        soil_wet_ns=stress.soil_wet_ns[..., None],
        soilmoist=agg.soilmoist,
        soiltile=one,
        dh_mm=config.dh,
        dz_mm=config.dz,
        njsc=njsc,
    )
    thermal = cp.moisture(shum.shumdiag_perma[0], agg.mc_layh[0], agg.mcl_layh[0], agg.soilmoist[0])
    return stress, shum.shumdiag[0], thermal


def solve(site, fast, previous_liquid, flux, *, observe=None, snow_step=None, ae_ns=None, water_audit=None):
    """Bind the active mineral tile to both original HYDROL solves, without other tiles."""
    cfg = site.water
    s = fast.soil
    code = site.heat.njsc
    index = None if isinstance(cfg, water.StaticUSDA2) else code
    mc = s.soil.mc
    one = jnp.ones(1, dtype=mc.dtype)
    zero = jnp.zeros_like(one)
    mcr = one * water._threshold(hy.USDA_MCR, index, mc.dtype)
    mcs = one * water._threshold(hy.USDA_MCS, index, mc.dtype)
    store, _, throughfall = water.interception(cfg, s, flux)
    # hydrol_canop 4992–5117. Melt is added *after* interception, once.
    ground = throughfall if snow_step is None else throughfall + snow_step.snow_state.tot_melt[0]
    bare = 1.0 - flux.veget
    previous = s if ae_ns is None else s._replace(ae=ae_ns[0])
    ae = water.split_evaporation(previous, flux.bare, bare)
    sink = water.uptake(s.soil.us, flux.transpir)
    if observe is not None:
        observe.update(rootsink=sink, ground=ground)
    ice, temp = entering(site, fast.thermal.ptn, mc)
    normal = hy.hydrol_soil_tile_explicit_step(
        water2infilt=zero,
        ae_ns_tile=ae[None],
        subsinksoil=zero if snow_step is None else snow_step.subsinksoil,
        precisol_ns_tile=ground[None],
        reinfiltration_soil=zero,
        is_crop_soil=False,
        mc=mc[None],
        mcl=previous_liquid[None],
        profil_froz=ice[None],
        mcr=mcr,
        mcs=mcs,
        dz_mm=cfg.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one,
        rootsink=sink[None],
        resolv=one.astype(bool),
        mask_soiltile=one,
        kfact_root=cfg.root_k,
        ks=hy.USDA_KS,
        kfact=cfg.tables.kfact.T,
        kfact_layout="point",
        njsc=code,
        mineral_tables=cfg.tables,
        reinf_slope=zero,
        soil_tile_index=4,
        ok_freeze_cwrr=True,
        temp_hydro=temp,
        route_over_mcs=True,
        correct_negative_runoff=True,
        zz_mm=cfg.zz,
        zmaxh_m=2.0,
        smooth_under_mcr=True,
    )
    result = normal.solve
    total = result.mc_final[0]
    # hydrol_soil 6316–6327 and 7165–7174. Normal liquid uses the original fraction.
    liquid = hy.hydrol_mc_to_mcl(total, ice, mcr)[0]
    frozen = refresh(site, temp, total)
    dummy = hy.hydrol_alt_residual_all_tiles_from_results(
        (normal,),
        profil_froz=frozen[None, :, None],
        kfact_root=cfg.root_k[..., None],
        mineral_tables=cfg.tables,
        mcr=mcr,
        mcs=mcs,
        dz_mm=cfg.dz,
        dt_days=1.0 / 48.0,
        free_drain_coef=one[:, None],
        resolv=one[:, None].astype(bool),
        mask_soiltile=one[:, None],
        evapot=flux.potential[None],
        evapot_penm=flux.penman[None],
        frac_bare_ns=bare.reshape(1, 1),
        ok_freeze_cwrr=True,
    )
    under = result.under_mcr.is_under_mcr[0]
    stress, shum, thermal = diagnostics(site, total, liquid, s.soil.roots, under)
    tmc = hy.hydrol_total_moisture_content(result.mc_final, cfg.dz)[0]
    litter, wilt, residual, _ = water._litter(cfg, total, index)
    limit = water._bare_limit(
        tmc, dummy.tmc[0, 0], dummy.flux_bottom[0, 0], flux.potential, bare, litter, wilt, residual, under
    )
    soil = water.Soil(total, stress.nroot[0, 1], stress.us[0, 1])
    # hydrol_soil 5843. This is the actual charge, including depletion.
    # Retain the tile flux and the subsequent grid-level AE separately.
    charge = normal.surface.ae_ns[0] if snow_step is not None else ae
    column = water.WaterState(soil, store, limit, charge)
    runoff, drain = result.ru_ns_final[0], result.dr_ns_final[0]
    net = ground - charge
    balance = jnp.dot(water.weights(cfg.dz), total - mc) - net + sink.sum() + runoff + drain
    canopy = store - s.store + flux.wet + throughfall - flux.rain
    if snow_step is not None and observe is not None:
        # Observe only the normal solve, never the subsequent dummy flux.
        coef = normal.coef_after_infilt
        if water_audit is not None:
            from .source_water.contract import system

            observe["matrix"] = system(normal, dummy, ice, mcr, mcs)
        observe.update(
            throughfall=throughfall,
            bare_charge=ae,
            area=one[0],
            under_mcr=under,
            bottom_in=coef.mc_used[0, -1],
            bottom_bin=coef.bin_i[0, -1],
            bottom_a=coef.a[0, -1],
            bottom_b=coef.b[0, -1],
            bottom_after=result.mcl_after_tridiag[0, -1],
            init_drain=result.dr_before_corr[0],
            check_tr=result.check_tr_ns[0],
            correction=result.dr_corrnum[0],
            corrected=result.dr_after_corr[0],
        )
    checkify.check(
        jnp.all((total > 0) & (liquid > 0) & (liquid <= total) & jnp.isfinite(total))
        & jnp.isfinite(limit)
        & jnp.all((ice >= 0) & (ice <= 1) & (frozen >= 0) & (frozen <= 1)),
        "invalid phase water",
    )
    return (
        column,
        liquid,
        frozen,
        stress.humrelv[0, 1],
        stress.vegstressv[0, 1],
        shum,
        thermal,
        (balance, canopy, runoff, drain),
        ice,
        temp[0],
    )


def heat(site, state, moist, surface, pb, *, pack=None, cover=None, observe=None):
    """thermosoil_main 893–913, 995–1032. Keep both PFT slots even at zero bare area."""
    s = site.heat
    mask = jnp.ones((1, 2), dtype=bool)
    zero = jnp.zeros(1, dtype=surface.dtype)
    checkify.check(
        jnp.all(s.veget_max == jnp.array([0.0, 1.0])) & (s.dt_sechiba == 1800.0),
        "expected paper PFT14 and 1800 seconds",
    )
    old = th.ThermosoilRecurrenceState(
        **{k: getattr(state, k) for k in th.ThermosoilRecurrenceState._fields if k != "provenance"}
    )
    r = th.thermosoil_explicit_transition(
        state=old,
        **moist._asdict(),
        **s._asdict(),
        **(site.snow if pack is None else {k: getattr(pack, k) for k in explicit.LAYERS}),
        temp_sol_new=surface[None],
        temp_sol_new_pft=jnp.broadcast_to(surface, (1, 2)),
        pb=pb[None],
        lambda_thermal=s.znt[0] * s.dz1[0],
        frac_snow_veg=zero if cover is None else cover.frac_snow_veg,
        frac_snow_nobio=zero[:, None] if cover is None else cover.frac_snow_nobio,
        totfrac_nobio=zero,
        ok_laidev=jnp.zeros(2, dtype=bool),
        veget_mask_2d=mask,
        shum_ngrnd_permalong_previous=state.shum_ngrnd_permalong,
    )
    q = r.step
    if observe is not None:
        observe.update(
            snowcap=q.coef.snowcap[0],
            snowflx=q.coef.snowflx[0],
            uncovered_cap=q.coef.soil.soilcap[0],
            uncovered_flx=q.coef.soil.soilflx[0],
            surfheat_incr=q.energy.surfheat_incr[0],
            coldcont_incr=q.energy.coldcont_incr[0],
        )
    new = cp.t.CompactHeatState(
        **{k: getattr(r.next_state, k) for k in old._fields if k != "provenance"},
        soilflx=q.coef.soilflx,
        shum_ngrnd_permalong=q.final.deephum_prof,
        soilcap_pft=q.coef.soil.soilcap_pft,
        soilflx_pft=q.coef.soil.soilflx_pft,
        stempdiag=q.profile.stempdiag,
    )
    checkify.check(
        jnp.all(jnp.isfinite(new.ptn) & (new.ptn > 0))
        & jnp.all(jnp.isfinite(new.pcapa_en) & (new.pcapa_en > 0))
        & jnp.all(jnp.isfinite(q.getdiff.pkappa) & (q.getdiff.pkappa > 0)),
        "invalid phase heat",
    )
    return new, q.getdiff


def annual(site, state, pb, *, roots=None):
    """Restore the source firstcall with the actual liquid profile, never a thawed substitute."""
    col = state.column
    fast = col.fast
    plant = col.plant
    biomass = jnp.zeros((1, 14, 12, 1), dtype=plant.carbon.dtype).at[0, 13, :, 0].set(plant.carbon[:12])
    control = cp.df.mangrove_control_inundation(
        cp.df.ControlInundateInputs(
            z_soil=site.z_soil, rprof=site.rprof, tide_height=site.tide, biomass=biomass, pft_index=13
        ),
        **site.aeration,
    ).control_inudate[0]
    soil = fast.soil.soil._replace(roots=site.initial_roots if roots is None else roots)
    _, _, moist = diagnostics(site, soil.mc, state.liquid, soil.roots, jnp.asarray(False))
    st = site.heat
    t = fast.thermal
    cap, diag = cp.restart_state._restart_thermal_properties(
        moisture=moist._asdict(),
        ptn=t.ptn,
        njsc=st.njsc,
        veget_max=st.veget_max,
        shum_ngrnd_permalong=t.shum_ngrnd_permalong,
        refsoc=st.refsoc,
        pb=pb[None],
        znt=st.znt,
        zlt=st.zlt,
        dz5=st.dz5,
        dlt=st.dlt,
        ok_laidev=(False, False),
        satsoil=False,
        freeze_thermix=True,
        brk_flag=0,
        nslm=11,
        nvm=2,
        **{k: getattr(state.pack, k) if hasattr(state, "pack") else site.snow[k] for k in explicit.LAYERS},
    )
    checkify.check(jnp.isfinite(control) & jnp.all(jnp.isfinite(cap)), "annual firstcall")
    t = t._replace(pcapa_en=cap, stempdiag=diag, temp_sol_beg=fast.ground_temperature[None])
    return state._replace(
        column=col._replace(
            fast=fast._replace(thermal=t, soil=fast.soil._replace(soil=soil)),
            plant=plant._replace(firstcall_season=jnp.asarray(True)),
            inundation=control,
        )
    )
