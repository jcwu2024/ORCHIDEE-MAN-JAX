"""Prepare the paper cold column *before* main at source clock zero.

Only static maps, source no-restart initializers, the effective run.def and
the first atmospheric sample are used. No physics time step, annual state or
observed output is an input. See BRIDGE_COLD1961.md for the source spans.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee import coupled
from jax_orchidee.driver import orchestration as d
from jax_orchidee.driver.init import parse_run_def_bool as flag
from jax_orchidee.stomate.carbon_kernels import prescribe_step

from . import compact_prepare as cp
from .bridge_cold_native import NATIVE
from .delivery_capture import verify
from .native_carbon_inputs import validate_deck


def admit(ctx, h, payload, entry, *, admitted_textures=(2,)):
    """Same warm single-tile scope as compact_prepare, with the *cold* root branch."""
    v = ctx.run_def_values
    verify(all(v[k] == "NONE" for k in NATIVE) and float(v["TIME_SKIP"]) == 0, "cold deck")
    verify(ctx.dt_sechiba == 1800 and ctx.runtime.dt_stomate == 86400, "time steps")
    verify(ctx.forcing_split == 12 and ctx.forcing_nb_spread == 6, "forcing")
    verify(ctx.ok_freeze_cwrr and ctx.hydrol_dyn_nroot_larix and ctx.hydrol_ok_leak, "hydrology")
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
    verify(ctx.fire_disable and ctx.rough_dyn and ctx.ok_explicitsnow, "surface")
    verify(ctx.sechiba_qsint == 0.1 and ctx.hydrol_throughfall_by_pft[13] == 30, "interception")
    verify(ctx.ext_coeff_vegetfrac[13] == 1 and ctx.hydrol_humcste[13] == 0.8, "canopy")
    verify(cp.restart_state.restart_thermosoil_initialization_supported(ctx), "annual interface")
    verify(int(v["BEDROCK_FLAG"]) == 0 and flag(v["OK_FREEZE_THERMIX"]) and flag(v["READ_REFTEMP"]), "soil heat")
    verify(not flag(v.get("READ_LAI", "FALSE")) and flag(v["IMPOSE_VEG"]), "prescribed stand")
    np.testing.assert_array_equal(ctx.first_step_bundle.vegetation.soiltile, [[0, 0, 0, 1, 0, 0]])
    np.testing.assert_array_equal(ctx.first_step_bundle.vegetation.veget_max, [[0] * 13 + [1]])
    code = cp.w._texture(payload.njsc)
    verify(int(code[0]) in admitted_textures, "cold USDA mineral texture outside experiment")
    source = ctx.first_step_bundle.static_trace_fields.njsc
    if source is not None:
        np.testing.assert_array_equal(code, source)
    for key in ("water2infilt", "profil_froz_hydro_ns", "snow", "snow_nobio", "wt_ab", "wt_ab_tide", "us", "qsintveg"):
        np.testing.assert_array_equal(getattr(h, key), 0, err_msg=key)
    for key, x in (("snowdz", 0), ("snowtemp", 273.15), ("snowrho", 50.0)):
        np.testing.assert_array_equal(getattr(h.explicit_snow, key), x, err_msg=key)
    np.testing.assert_array_equal(h.free_drain_coef, 1)
    verify(np.min(np.asarray(h.zwt_force)) >= 1e19, "imposed water table")
    for key in ("biomass", "pft_present", "leaf_frac", "age", "leaf_age", "altmax", "ind"):
        np.testing.assert_array_equal(getattr(entry, key), 0, err_msg=key)


def seed_carbon(ctx, entry, vegmax):
    """Static day-one prescribe input only, before NPP, mortality, turnover and age."""
    p = ctx.stomate_static.parameters
    data = coupled.paper_case_stomate_data_input_kwargs(
        ctx.config_path, parameters=p, npts=1, used_run_def=ctx.run_def_path, run_def_values=ctx.run_def_values
    ).kwargs
    verify(not p.ok_dgvm and p.lpj_gap_const_mort and p.is_tree[13] and p.pheno_is_none[13], "cold tree branch")
    initial = prescribe_step(
        veget_max=vegmax,
        dt_days=1.0,
        pft_present=entry.pft_present,
        everywhere=entry.everywhere,
        when_growthinit=entry.when_growthinit,
        biomass=entry.biomass,
        leaf_frac=entry.leaf_frac,
        ind=entry.ind,
        cn_ind=d._stomate_lpj_initial_cn_ind(entry),
        co2_to_bm=jnp.zeros_like(entry.co2_to_bm),
        natural=p.natural,
        pasture=p.pasture,
        is_tree=p.is_tree,
        pheno_is_none=p.pheno_is_none,
        ok_dgvm=p.ok_dgvm,
        lpj_gap_const_mort=p.lpj_gap_const_mort,
        firstcall=True,
        stomate_restart_none=True,
        min_stomate=coupled.MIN_STOMATE,
        **{k: data[k] for k in ("maxdia", "bm_sapl", "bm_sapl_rescale")},
    )
    verify(bool(initial.pft_present[0, 13]) and initial.when_growthinit[0, 13] >= 30, "cold prescribe")
    stocks = initial.biomass[0, 13, :, 0]
    np.testing.assert_allclose(stocks.sum(), initial.co2_to_bm[0, 13], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(initial.leaf_frac[0, 13], [1, 0, 0, 0])
    return jnp.concatenate((stocks, entry.age[0, 13, None], entry.leaf_age[0, 13], initial.leaf_frac[0, 13]))


def thermal(ctx, grid, domain, payload, vegmax, h, ground, snow):
    """orchestration.py 5365–5444, 5522–5556, 5862–5873 without first-main fluxes."""
    config, v = ctx.config_path, ctx.run_def_values
    ctrl = d._fresh_cold_thermosoil_controls(v)
    ng = len(grid.znt)
    ptn, _ = d.read_paper_thermosoil_reftemp_static_field(
        config, lalo=domain.lalo, resolution_m=domain.resolution, ngrnd=ng, nvm=14
    )
    refsoc, _ = d._fresh_cold_thermosoil_refsoc_input(config, controls=ctrl, domain=domain, npts=1, ngrnd=ng)
    soil = d._prepared_hydrol_soil_parameters(ctx)
    thresholds = d.hydrol_refsoc_1d_thresholds(
        njsc=payload.njsc, refSOC_1d=None, use_refSOC_hydrol=False, soil_parameters=soil
    )
    moisture = d.hydrol_cold_start_thermosoil_moisture_inputs(
        h,
        pref_soil_veg=ctx.run_scalars.pref_soil_veg,
        dz_mm=ctx.hydrol_dz_mm,
        dh_mm=ctx.hydrol_dh_mm,
        njsc=payload.njsc,
        mcs=thresholds.mcs,
        soil_parameters=soil,
        peat_hydro=False,
    )
    perm = np.ones_like(ptn)
    out = d.thermosoil_cold_start_coef_closure(
        ptn=ptn,
        moisture=moisture,
        temp_sol_new=ground.temp_sol_new,
        temp_sol_new_pft=ground.temp_sol_new_pft,
        **snow,
        njsc=payload.njsc,
        veget_max=vegmax,
        pb=payload.pb,
        dlt=grid.dlt,
        dz1=grid.dz1,
        zlt=grid.zlt,
        znt=grid.znt,
        dz5=grid.dz5,
        dt_sechiba=ctx.dt_sechiba,
        frac_snow_veg=np.zeros(1),
        frac_snow_nobio=np.zeros_like(ctx.first_step_bundle.vegetation.frac_nobio),
        totfrac_nobio=np.zeros(1),
        refsoc=refsoc,
        use_refSOC=ctrl.use_refsoc,
        use_soilc_tempdiff=ctrl.use_soilc_tempdiff,
        ok_freeze_thermix=ctrl.ok_freeze_thermix,
        satsoil=ctrl.satsoil,
        brk_flag=ctrl.bedrock_flag,
        ok_laidev=np.asarray(ctx.ok_laidev),
        shum_ngrnd_permalong=perm,
    )
    verify(out.ok and np.min(ptn) > 274.15, "cold heat")

    # Retain the same two slots as compact_heat. No prior integrated packet exists.
    def keep(x):
        return jnp.take(jnp.asarray(x), jnp.array([0, 13]), axis=-1)

    q = out.coef
    heat = cp.t.CompactHeatStatic(
        payload.njsc, refsoc, keep(vegmax), grid.dlt, grid.dz1, grid.zlt, grid.znt, grid.dz5, ctx.dt_sechiba
    )
    state = cp.t.CompactHeatState(
        keep(ptn),
        keep(q.soil.cgrnd),
        keep(q.soil.dgrnd),
        q.cgrnd_snow,
        q.dgrnd_snow,
        q.lambda_snow,
        keep(out.getdiff.pcapa_en),
        ground.temp_sol_new,
        q.soilcap,
        q.soilflx,
        keep(perm),
        keep(q.soil.soilcap_pft),
        keep(q.soil.soilflx_pft),
        out.stempdiag,
    )
    return heat, state


def roots(ctx, altmax):
    return cp.hy.hydrol_nroot_from_humcste(
        humcste=ctx.hydrol_humcste,
        dz_mm=ctx.hydrol_dz_mm,
        zz_mm=ctx.hydrol_zz_mm,
        altmax=altmax,
        ok_pc=ctx.hydrol_ok_pc,
        ok_leak=ctx.hydrol_ok_leak,
    )[0, 13]


def initialize(ctx, proof, *, admitted_textures=(2,)):
    """No application of a driver step. The returned column has clock=0 and zero carbon."""
    config, v, sc, grid = ctx.config_path, ctx.run_def_values, ctx.run_scalars, ctx.cwrr_grid
    params = validate_deck(v, proof)
    origin = d._source_clock_setup(ctx).runtime
    verify(int(origin.last_applied_istp) == 0 and origin.binding.calendar == "noleap", "cold clock")
    step = d._paper_1961_step_bundle_from_context(ctx, year=1961, tstep=0)
    a = d.build_intersurf_first_step_payload(step, dt_sechiba=ctx.dt_sechiba)
    veg = d.initialize_imposed_vegetation_state(sc, npts=1)

    def vector(name):
        return d.parse_run_def_indexed_selection(v, name, tuple(sc.fortran_pft_ids))

    initial = d.slowproc_cold_start_vegetation_entry_state(
        veget_max=veg.veget_max,
        frac_nobio=veg.frac_nobio,
        pref_soil_veg=sc.pref_soil_veg,
        ext_coeff_vegetfrac=vector("EXT_COEFF_VEGETFRAC"),
        height_presc=vector("SLOWPROC_HEIGHT"),
        nstm=sc.nstm,
        nleafages=int(v.get("NLEAFAGES", 4)),
        read_lai=False,
        ok_stomate=True,
    )
    cover = initial.vegetation.veget
    derived = d.slowproc_derivvar_explicit(
        veget=cover,
        lai=initial.lai,
        vcmax_fix=vector("VCMAX_FIX"),
        height_presc=vector("SLOWPROC_HEIGHT"),
        qsintcst=ctx.sechiba_qsint,
    )
    h = d.hydrol_cold_start_state(
        veget_max=veg.veget_max,
        soiltile=veg.soiltile,
        pref_soil_veg=sc.pref_soil_veg,
        nslm=11,
        nsnow=3,
        frac_nobio=veg.frac_nobio,
        hydrol_moisture_content=float(v.get("HYDROL_MOISTURE_CONTENT", 0.3)),
        ok_freeze_cwrr=ctx.ok_freeze_cwrr,
        zwt_force_default=d.resolve_hydrol_zwt_force(v, nstm=sc.nstm),
        peat_hydro=False,
        peat_nodr=flag(v.get("PEAT_NODR", "FALSE")),
        tides=ctx.hydrol_tides,
        agri_peat=ctx.hydrol_agri_peat,
        agri_drain=flag(v.get("AGRI_DRAIN", "FALSE")),
        drain_factor=float(v.get("DRAIN_FACTOR", 1)),
        zmaxh=ctx.hydrol_depth_max_h,
    )
    ground = d.enerbil_cold_start_surface_state(qair=a.qair, nvm=14, enerbil_tsurf=float(v.get("ENERBIL_TSURF", 280)))
    season = d.stomate_cold_start_season_state(t2m=a.temp_air, dt_days=1.0, nvm=14, nslm=11, date=0)
    entry = d.stomate_cold_start_entry_state(
        t2m=a.temp_air,
        nvm=14,
        nslm=11,
        ndeep=32,
        nelements=1,
        dt_days=1.0,
        date=0,
        sla=vector("SLA"),
        thawed_humidity_input=d.readstart_thawed_humidity_controls(v)[1],
    )
    admit(ctx, h, a, entry, admitted_textures=admitted_textures)
    seed = seed_carbon(ctx, entry, veg.veget_max)
    snow = {k: getattr(h.explicit_snow, k) for k in ("snowdz", "snowtemp", "snowrho")}
    heat, temp = thermal(ctx, grid, step.domain, a, veg.veget_max, h, ground, snow)
    alb, _ = d.read_paper_condveg_background_soilalbedo(
        config, lalo=step.domain.lalo, resolution_m=step.domain.resolution
    )
    surf = cp.s.build_static(
        SimpleNamespace(fields_by_component={"diffuco_previous_step_state": {"soilalbedo_bg": alb}}), v
    )

    def pair(x):
        return jnp.asarray(x)[:, jnp.array([0, 13])]

    surface = cp.s.compact_surface_step(
        pair(cover),
        heat.veget_max,
        pair(initial.lai),
        pair(derived.height),
        a.zlev,
        a.temp_air,
        a.pb,
        a.u,
        a.v,
        surf,
        snowdz=snow["snowdz"],
    ).next_state
    cold_roots = roots(ctx, entry.altmax)
    # Annual warm, unfrozen limit of hydrol_var_init 4126–4137. All nodes
    # included, while altmax=0 on the first day takes the separate no-crop path.
    annual_roots = cold_roots / jnp.sum(cold_roots)
    # At zero altmax the source does not renormalize. Retain those exact
    # operands and use hydrol_var_init's own min_sechiba warning threshold.
    verify(cold_roots[0] == 0 and jnp.all(cold_roots >= 0), "cold root support")
    np.testing.assert_allclose(cold_roots.sum(), 1.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(annual_roots.sum(), 1.0, rtol=0, atol=1e-12)
    water = cp.w.build_config(
        ctx.hydrol_dz_mm,
        ctx.hydrol_zz_mm,
        ctx.hydrol_dh_mm,
        njsc=a.njsc,
        throughfall=ctx.hydrol_throughfall_by_pft[13] / 100.0,
        interception_capacity=ctx.sechiba_qsint,
    )
    salt = cp.df.assemble_pft14_control_salinity_first_step(
        salinity=a.salinity, control_salinity_min=ctx.control_salinity_min
    ).payload["control_salinity"]
    tree = ctx.diffuco_inundation_static.payload
    site = cp.Site(
        water,
        heat,
        surf,
        cp.x.template_from_run_def(v),
        cp.c.geometry_from_diaglev(ctx.diaglev),
        annual_roots,
        float(v["ARJV__00014"]),
        jnp.asarray(salt).reshape(()),
        a.tide_height,
        tree["z_soil"],
        tree["rprof"],
        {
            k: getattr(ctx, k)
            for k in ("control_inudate_min", "agb_agr_ven_all_st", "agb_agr_ven_all_pn", "h_agr_max_st", "h_agr_max_pn")
        },
        snow,
    )
    state = cp.w.WaterState(
        cp.Soil(h.mc[0, :, 3], cold_roots, h.us[0, 13, 3]), h.qsintveg[0, 13], h.evap_bare_lim[0], h.ae_ns[0, 3]
    )
    fast = cp.Fast(
        state, temp, surface, ground.temp_sol[0], ground.qsurf[0], vector("RSTRUCT_CONST")[13], h.humrel[0, 13]
    )
    plant = cp.c.CompactCarbonState(
        jnp.zeros(21),
        season.moiavail_week[0, 13],
        season.tsoil_month[0],
        season.soilhum_month[0],
        season.t2m_month[0],
        initial.lai[0, 13],
        derived.assim_param[0, 13, 0],
        derived.temp_growth[0],
        derived.height[0, 13],
        cover[0, 13],
        True,
    )
    control = cp.df.mangrove_control_inundation(
        cp.df.ControlInundateInputs(
            z_soil=site.z_soil, rprof=site.rprof, tide_height=site.tide, biomass=entry.biomass, pft_index=13
        ),
        **site.aeration,
    ).control_inudate[0]
    col = cp.Column(fast, plant, control, np.int64(0))
    verify(plant.lai == 0 and plant.veget == 1 and control >= 0, "first canopy")
    return jax.tree.map(jnp.asarray, dict(site=site, column=col, params=params, seed=seed)), a
