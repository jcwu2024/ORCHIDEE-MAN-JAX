"""Restart entry must rebuild nonpersisted memory before any model step."""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import jax_orchidee.driver.orchestration as orch
import pytest


def _source_clock_context(year=1962):
    """Minimal declared clock contract for this no-process restart boundary."""
    from jax_orchidee.driver.source_clock import (
        SourceClockBinding,
        SourceClockRuntime,
        SourceClockSetup,
    )
    from jax_orchidee.sechiba.ioipsl_calendar import IOIPSLCalendar

    calendar = IOIPSLCalendar("noleap")
    date0 = calendar.ymds2ju(year, 1, 1, 0.0)
    lock = IOIPSLCalendar.from_scalar_startdate("noleap", date0)
    binding = SourceClockBinding(
        "restart-initialization-test", "noleap", date0, 1800.0,
        lock.startdate_day, lock.startdate_second, 0,
    )
    runtime = SourceClockRuntime(binding, np.int64(0), np.int64(0), np.int64(1))
    return SimpleNamespace(source_clock_setup=SourceClockSetup(binding, runtime, None, None, None))


@pytest.mark.parametrize("caller", [orch._prepare_paper_1961_driver_context_cached, orch.paper_1961_driver_timestep_scaffold])
def test_first_restart_boundary_uses_the_restored_state_in_a_mixed_directory(caller, tmp_path, monkeypatch):
    """Execute each real boundary call with distinct STOMATE input and output files."""
    from netCDF4 import Dataset

    import jax_orchidee.driver.stomate_boundary as boundary

    restored = tmp_path / "stomate_start.nc"
    later = tmp_path / "stomate_restart.nc"
    for path, total in ((restored, 12.0), (later, 37.25)):
        with Dataset(path, "w") as dataset:
            dataset.createVariable("carb_mass_total", "f8").assignValue(total)
    (tmp_path / "stomate_history_1962.nc").touch()

    def read_state(path, **_kwargs):
        with Dataset(path) as dataset:
            return SimpleNamespace(carb_mass_total=float(dataset["carb_mass_total"][...]))

    state = read_state(restored)
    restored_bundle = SimpleNamespace(run_dir=tmp_path, stomate_input=restored, stomate=state)
    consumer = Mock()
    monkeypatch.setattr(boundary, "stomate_pre_step_ok_leak_boundary_inputs", consumer)
    monkeypatch.setattr(boundary, "parse_run_def", lambda _: {"NSTM": "3", "RIVER_ROUTING": "FALSE"})
    monkeypatch.setattr(boundary, "paper_case_vertical_grids_from_used_run_def", lambda _: (np.ones(1),) * 3)
    monkeypatch.setattr(boundary, "load_case_config", lambda _: {"pft_catalog": {"path": "unused.yaml"}})
    monkeypatch.setattr(boundary, "load_pft_catalog", Mock())
    monkeypatch.setattr(boundary, "read_pft_layout_from_netcdf", Mock())
    reread = Mock(side_effect=read_state)
    monkeypatch.setattr(boundary, "read_stomate_restart_entry_state", reread)
    payload = SimpleNamespace(kjpindex=1)
    step = SimpleNamespace(run_scalars=SimpleNamespace(pft_layout=None))
    monkeypatch.setattr(boundary, "build_intersurf_first_step_payload", lambda _: payload)
    config_path = tmp_path / "configs/case.yaml"
    run_def_path = tmp_path / "used_run.def"

    tree = ast.parse(inspect.getsource(caller))
    call, = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "paper_1961_first_step_stomate_boundary"
    ]
    result = eval(compile(ast.Expression(call), "<actual-first-step-boundary-call>", "eval"), {
        "Path": Path, "paper_1961_first_step_stomate_boundary": boundary.paper_1961_first_step_stomate_boundary,
        "config_path": config_path, "run_def_path": run_def_path, "root": tmp_path,
        "step": step, "payload": payload, "first_step_bundle": step, "reference_run_dir": tmp_path,
        "first_step_restart_state": restored_bundle,
    })
    assert result.stomate_files.restart == restored
    assert consumer.call_args.kwargs["state"] is state
    reread.assert_not_called()

    diagnostic = boundary.paper_1961_first_step_stomate_boundary(
        config_path, bundle=step, run_dir=tmp_path, used_run_def_path=run_def_path,
    )
    assert diagnostic.stomate_files.restart == later
    assert consumer.call_args.kwargs["state"].carb_mass_total == 37.25


@pytest.mark.parametrize("use_jvp", [False, True], ids=["forward", "jvp"])
def test_year_entry_initializes_from_saved_surface_without_mutating_old_year(monkeypatch, tmp_path, use_jvp):
    from dataclasses import replace

    import jax
    import jax.numpy as jnp
    from netCDF4 import Dataset

    from jax_orchidee.driver.source_clock import source_clock_from_inputs

    forcing = tmp_path / "forcing.nc"
    with Dataset(forcing, "w") as dataset:
        dataset.createDimension("time", 3)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units, time.calendar = "seconds since 1962-01-01 00:00:00", "noleap"
        time[:] = [21600.0, 43200.0, 64800.0]
    previous_clock = replace(_source_clock_context(1961).source_clock_setup.runtime,
                             last_applied_istp=np.int64(17520))
    year_setup = source_clock_from_inputs(forcing, dt_sechiba=1800.0, run_id="new-year",
                                         previous_runtime=previous_clock, restart_from_memory=True)
    surface = np.asarray([275.25])
    old_temp = np.asarray([274.75])
    old_pcapa = np.full((1, 2, 1), 900.0)
    initial_pcapa = np.full((1, 2, 1), 1200.0)
    source = {
        "temp_sol": surface,
        "us": np.zeros((1, 1, 1, 1)),
        "vegstress": np.zeros((1, 1)),
        "njsc": np.asarray([1.0]),
        "veget_year": np.asarray([-1.0]),
    }
    state = orch.DriverPreviousStepStatePacket(
        tstep=17519,
        fields_by_component={
            "sechiba_finalize_state": source,
            "driver_previous_step_state": {"z0": np.asarray([0.1])},
            "hydrol_previous_step_state": {"nroot": np.ones((1, 1)), "temp_hydro": np.full((1, 2), 280.0)},
            "thermosoil_previous_step_state": {"temp_sol_beg": old_temp, "pcapa_en": old_pcapa, "cgrnd": np.ones((1, 1, 1))},
            "slowproc_stomate_previous_step_state": {"altmax": np.ones((1, 1))},
        },
        provenance_by_component={},
    )
    context = SimpleNamespace(
        runtime=SimpleNamespace(dt_stomate=86400, dt_sechiba=1800),
        dt_sechiba=1800,
        run_def_path="used_run.def",
        hydrol_ok_pc=False,
        hydrol_ok_leak=True,
        run_scalars=SimpleNamespace(pref_soil_veg=np.ones(1, dtype=np.int32)),
        first_step_restart_state=SimpleNamespace(sechiba_start=None),
        run_def_values={name: "TRUE" for name in ("OK_EXPLICITSNOW", "USE_SOILC_TEMPDIFF", "use_refSOC")},
        source_clock_setup=replace(year_setup, forcing_year=1962),
    )
    observed = {}
    monkeypatch.setattr(orch, "driver_year_handoff_state_gaps", lambda state: ())
    monkeypatch.setattr(
        orch,
        "_paper_1961_step_bundle_from_context",
        lambda context, **kw: SimpleNamespace(year=kw["year"], domain=None),
    )
    monkeypatch.setattr(orch, "_paper_native_initialization_context", lambda context, **kw: context)
    monkeypatch.setattr(orch, "resolve_hydrol_initialization_refsoc_1d", lambda *args, **kwargs: None)
    monkeypatch.setattr(orch, "build_intersurf_first_step_payload", lambda step, **kw: SimpleNamespace(year=step.year, kjpindex=1))
    def initialize(restored, **kwargs):
        if not use_jvp:
            assert restored["temp_sol"] is surface
        for name in ("njsc", "veget_year"):
            np.testing.assert_array_equal(restored[name], source[name])
            assert restored[name].dtype == np.int32
        assert kwargs["payload"].year == 1962
        return {"temp_sol_beg": restored["temp_sol"], "pcapa_en": initial_pcapa, "stempdiag": np.asarray([[273.0, 274.0]])}
    monkeypatch.setattr(orch, "restart_thermosoil_initial_fields", initialize)
    expected_day = orch.DriverRuntimeDayResult(
        year=1962,
        day_index=1,
        start_tstep=0,
        steps_per_stomate=48,
        daily_modelout=None,
        day_end_state=None,
        stopped_at_tstep=0,
        missing_components=("runtime-not-executed",),
    )
    def next_day(*args, **kwargs):
        observed.update(kwargs)
        return expected_day
    monkeypatch.setattr(orch, "paper_1961_driver_later_day_runtime_result", next_day)

    def restored_surface(temp_sol):
        packet = replace(state, fields_by_component={
            **state.fields_by_component,
            "sechiba_finalize_state": {**source, "temp_sol": temp_sol},
        })
        compiled_values = None
        call_kwargs = {}
        if use_jvp:
            compiled_values = orch.DriverCompiledStomateParameterValues(
                vcmax25=temp_sol,
                maint_resp_slope=np.zeros((1, 1)),
                alloc_min=np.zeros(1),
                residence_time=np.ones(1),
            )
            call_kwargs["compiled_stomate_parameter_values"] = compiled_values
        result = orch.paper_1961_driver_restart_year_start_day_result(
            "config.yaml", previous_year_end_state=packet, year=1962, prepared_context=context,
            **call_kwargs,
        )
        assert result == expected_day
        assert observed.get("compiled_stomate_parameter_values") is compiled_values
        return observed["previous_state"].fields_by_component["thermosoil_previous_step_state"]["temp_sol_beg"]

    if use_jvp:
        value = jnp.asarray(surface)
        primal, tangent = jax.jvp(restored_surface, (value,), (jnp.ones_like(value),))
        np.testing.assert_array_equal(primal, surface)
        np.testing.assert_array_equal(tangent, np.ones_like(surface))
    else:
        np.testing.assert_array_equal(restored_surface(surface), surface)

    rebased = observed["previous_state"]
    assert rebased.tstep == -1 and observed["start_tstep"] == 0
    thermal = rebased.fields_by_component["thermosoil_previous_step_state"]
    np.testing.assert_array_equal(thermal["pcapa_en"], initial_pcapa)
    assert thermal["cgrnd"] is state.fields_by_component["thermosoil_previous_step_state"]["cgrnd"]
    assert "nroot" not in rebased.fields_by_component["hydrol_previous_step_state"]
    assert "temp_hydro" not in rebased.fields_by_component["hydrol_previous_step_state"]
    assert state.tstep == 17519
    assert state.fields_by_component["thermosoil_previous_step_state"]["temp_sol_beg"] is old_temp
    assert state.fields_by_component["thermosoil_previous_step_state"]["pcapa_en"] is old_pcapa
    assert "nroot" in state.fields_by_component["hydrol_previous_step_state"]
    assert "temp_hydro" in state.fields_by_component["hydrol_previous_step_state"]


def test_active_restart_initializes_all_derived_fields_from_their_owners(monkeypatch):
    """The active branch must reach the actual first DIFFUCO caller tuple."""
    from jax_orchidee.stomate.carbon_kernels import deadleaf_cover_from_litter
    shape=(1, 3)
    slow=SimpleNamespace(veget=np.full(shape, .2), veget_max=np.full(shape, .3),
                         lai=np.full(shape, 2.), height=np.full(shape, 4.), frac_nobio=np.asarray([[.1]]))
    entry=SimpleNamespace(assim_param=np.full((*shape, 1), 17.), leaf_age=np.ones((*shape, 4)),
                          leaf_frac=np.full((*shape, 4), .25), dead_leaves=np.ones((*shape, 2)), sla_calc=np.full(shape, .02))
    restart=SimpleNamespace(slowproc=slow, stomate_readstart=SimpleNamespace(
        entry_state=entry, season_state=SimpleNamespace(t2m_month=np.asarray([291.25]))))
    monkeypatch.setattr(orch, "_select_run_def_pft_vector", lambda values,name,scalars,**kw: np.full(3, 31. if name=="VCMAX_FIX" else 9.))
    values={"STOMATE_OK_STOMATE":"TRUE", "SECHIBA_QSINT":".1"}
    derived=orch._paper_first_step_slowproc_initial_fields(restart_state=restart,run_scalars=None,run_def_values=values)
    np.testing.assert_array_equal(derived.assim_param,entry.assim_param)
    np.testing.assert_array_equal(derived.height,slow.height)
    np.testing.assert_allclose(derived.temp_growth,[18.1],atol=1e-13,rtol=0)
    expected=deadleaf_cover_from_litter(entry.dead_leaves,slow.veget_max/.9,entry.sla_calc)
    np.testing.assert_array_equal(derived.deadleaf_cover,expected)
    np.testing.assert_allclose(derived.qsintmax,np.asarray([[0., .04, .04]]),atol=1e-16,rtol=0)
    # Execute the real first-scaffold helper and assembler call expressions.
    tree=ast.parse(inspect.getsource(orch.paper_1961_driver_timestep_scaffold))
    call=next(node for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
              and node.func.id=="_paper_first_step_slowproc_initial_fields")
    actual=eval(compile(ast.Expression(call),"<actual-first-derived-call>","eval"),dict(
        _paper_first_step_slowproc_initial_fields=orch._paper_first_step_slowproc_initial_fields,
        first_step_restart_state=restart,step=SimpleNamespace(run_scalars=None),run_def_values=values))
    np.testing.assert_array_equal(actual.temp_growth,derived.temp_growth)
    inactive=orch._paper_first_step_slowproc_initial_fields(restart_state=restart,run_scalars=None,
        run_def_values={**values,"STOMATE_OK_STOMATE":"FALSE"})
    np.testing.assert_array_equal(inactive.temp_growth,[25.])
    np.testing.assert_array_equal(inactive.height,np.full(shape,9.))
    np.testing.assert_array_equal(inactive.assim_param,np.full((*shape,1),31.))
    np.testing.assert_array_equal(inactive.deadleaf_cover,[0.])


@pytest.mark.parametrize("field,value",[("njsc",[1.5]),("njsc",[0.]),("njsc",[13.]),
    ("veget_year",[np.nan]),("veget_year",[1.25]),("veget_year",[2**31])])
def test_restart_integer_owner_contract_rejects_invalid_wire_values(field,value):
    from jax_orchidee.sechiba.restart_io import restore_sechiba_integer_source_fields
    with pytest.raises(ValueError):restore_sechiba_integer_source_fields({field:np.asarray(value)})


def test_restart_integer_owner_contract_preserves_values_and_declares_kind():
    from jax_orchidee.sechiba.restart_io import restore_sechiba_integer_source_fields
    source={"njsc":np.asarray([12.]),"veget_year":np.asarray([-1.])}
    restored=restore_sechiba_integer_source_fields(source)
    for name in source:
        np.testing.assert_array_equal(restored[name],source[name])
        assert restored[name].dtype==np.int32
    assert source["njsc"].dtype==np.float64
    with pytest.raises(ValueError):restore_sechiba_integer_source_fields(source,njsc_class_count=3)


def test_compiled_forcing_template_never_reads_a_sentinel_year(monkeypatch):
    """Execute the production compiled-forcing branch up to the next owner."""
    tree=ast.parse(inspect.getsource(orch._paper_1961_later_day_transition_inputs))
    branch=next(node for node in ast.walk(tree) if isinstance(node,ast.If)
        and ast.unparse(node.test)=="compiled_forcing_series is not None")
    binding=object(); context=SimpleNamespace(first_step_bundle=binding,dt_sechiba=1800.)
    observed={}
    def build(bundle,**kwargs):observed["bundle"]=bundle;return "template"
    env=dict(context=context,compiled_landpoint_payload=None,build_intersurf_first_step_payload=build)
    exec(compile(ast.Module(body=branch.body,type_ignores=[]),"<actual-compiled-template-prefix>","exec"),env)
    assert observed["bundle"] is binding
    assert env["compiled_base_payload_template"]=="template"


def test_first_step_thermal_alias_carries_nonzero_restored_memory():
    tree=ast.parse(inspect.getsource(orch.driver_previous_step_state_from_timestep_scaffold))
    assignment=next(node for node in ast.walk(tree) if isinstance(node,ast.Assign)
        and any(ast.unparse(target)=="fields['thermosoil_previous_step_state']['e_soil_lat']" for target in node.targets))
    restored=np.asarray([[7.25, -2.]])
    fields={"thermosoil_previous_step_state":{}}
    env=dict(fields=fields,scaffold=SimpleNamespace(first_step_restart_state=SimpleNamespace(
        thermosoil=SimpleNamespace(e_soil_lat=restored))))
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),"<actual-first-thermal-alias>","exec"),env)
    assert fields["thermosoil_previous_step_state"]["e_soil_lat"] is restored


def test_first_step_extractor_preserves_actual_growth_for_next_diffuco():
    """Execute the actual extractor branch then the next consumer assembler."""
    tree=ast.parse(inspect.getsource(orch.driver_previous_step_state_from_timestep_scaffold))
    branch=next(node for node in ast.walk(tree) if isinstance(node,ast.If)
        and '"temp_growth" in scaffold.diffuco_first_step_precall.payload' in ast.unparse(node.test).replace("'", '"'))
    growth=np.asarray([18.1])
    fields={"slowproc_stomate_previous_step_state":{}}
    env=dict(fields=fields,scaffold=SimpleNamespace(diffuco_first_step_precall=SimpleNamespace(payload={"temp_growth":growth})))
    exec(compile(ast.Module(body=[branch],type_ignores=[]),"<actual-first-growth-handoff>","exec"),env)
    assert fields["slowproc_stomate_previous_step_state"]["temp_growth"] is growth
    slow={**fields["slowproc_stomate_previous_step_state"],"veget":np.full((1,3),.2),"lai":np.full((1,3),2.)}
    _,payload=orch._paper_later_day_slowproc_derivvar_payload(slow,vcmax_fix=np.full(3,31.),height_presc=np.full(3,9.),qsintcst=.1)
    np.testing.assert_array_equal(payload["temp_growth"],growth)


@pytest.mark.parametrize("freeze,pc,leak,expected", [(False, False, False, False),
    (True, False, False, False), (True, True, False, True), (False, False, True, True)])
def test_thermal_initialization_obeys_source_soilcarbon_enable_gate(freeze,pc,leak,expected):
    from jax_orchidee.driver.restart_state import restart_thermosoil_initialization_supported
    values={name:"TRUE" for name in ("OK_EXPLICITSNOW","USE_SOILC_TEMPDIFF","use_refSOC","OK_WETDIAGLONG")}
    values["OK_FREEZE_THERMIX"]="TRUE" if freeze else "FALSE"
    context=SimpleNamespace(run_def_values=values,hydrol_ok_pc=pc,hydrol_ok_leak=leak)
    assert restart_thermosoil_initialization_supported(context) is expected


@pytest.mark.parametrize("start", [0,48])
def test_compiled_day_cache_binds_actual_series_coordinates_without_weather_reads(monkeypatch,start):
    """Run the complete production day-input binder; process owners are stubbed."""
    static_salinity=np.asarray([1.]); static_tide=np.asarray([2.])
    actual_salinity=np.asarray([[31.]]); actual_tide=np.asarray([[7.]])
    scalars=SimpleNamespace(pref_soil_veg=np.ones((1,1)),nstm=1)
    bundle=SimpleNamespace(run_scalars=scalars)
    context=SimpleNamespace(run_def_values={},cwrr_grid=SimpleNamespace(znh=np.ones(2)),
        first_step_bundle=bundle,dt_sechiba=1800.,runtime=SimpleNamespace(dt_sechiba=1800.),
        ext_coeff_vegetfrac=np.ones(1),hydrol_throughfall_by_pft=np.ones(1),
        hydrol_humcste=np.ones(1),stomate_ok_dgvm=False,run_def_path="unused.def")
    state=SimpleNamespace(fields_by_component={"slowproc_stomate_previous_step_state":{"lai":np.ones((1,1))}})
    monkeypatch.setattr(orch,"_hydrol_state_namespace_from_previous_state",lambda state:(SimpleNamespace(),None))
    monkeypatch.setattr(orch,"hydrol_static_precall_template_from_slowproc",lambda **kw:object())
    monkeypatch.setattr(orch,"_driver_wind_z0_from_previous_state",lambda state:.1)
    monkeypatch.setattr(orch,"build_intersurf_first_step_payload",lambda *a,**kw:SimpleNamespace(salinity=static_salinity,tide_height=static_tide))
    def unexpected_weather(*a,**kw):pytest.fail("compiled series must not request static sentinel-year weather")
    monkeypatch.setattr(orch,"_paper_1961_step_bundle_from_context",unexpected_weather)
    observed={}
    def cache(*args,**kwargs):observed.update(kwargs);return kwargs
    monkeypatch.setattr(orch,"_paper_diffuco_day_static_cache_from_firstcall_inputs",cache)
    monkeypatch.setattr(orch,"_paper_diffuco_day_static_cache_from_previous_state",cache)
    result=orch._paper_1961_later_day_transition_inputs(context=context,current_state=state,year=-999,
        start=start,steps_per_stomate=48,fixed_format_trace_dir=None,static_trace_fields=None,
        prebuild_day_payloads=False,prebound_hydrol_runtime_static_tables=object(),
        compiled_forcing_series=SimpleNamespace(salinity=actual_salinity,tide_height=actual_tide))
    assert result.day_start_bundle is bundle
    np.testing.assert_array_equal(observed["salinity"],actual_salinity[0])
    np.testing.assert_array_equal(observed["tide_height"],actual_tide[0])


def test_first_extractor_carries_growth_and_thermal_alias_to_next_real_consumer(monkeypatch):
    """Execute the full extractor with orthogonal producer owners stubbed."""
    growth=np.asarray([18.1]); latent=np.asarray([[7.25,-2.]])
    for name in ("_add_enerbil_local_to_previous_fields","_add_diffuco_local_to_previous_fields",
        "_add_diffuco_saved_controls_to_previous_fields","_add_thermosoil_to_previous_fields",
        "_add_condveg_to_previous_fields","_add_hydrol_to_previous_fields","_write_maintenance_lai_to_previous_fields"):
        monkeypatch.setattr(orch,name,lambda *a,**kw:None)
    monkeypatch.setattr(orch,"stomate_fixed_path_carry_state",lambda **kw:SimpleNamespace(fields={}))
    monkeypatch.setattr(orch,"sechiba_finalize_source_state_from_restart",lambda state:{})
    monkeypatch.setattr(
        orch,
        "_sechiba_finalize_state_from_components",
        lambda **kw: {"growth_day": np.zeros(1), "peatC_ok": np.ones(1), "peatC": np.zeros(1)},
    )
    slow=SimpleNamespace(**{name:np.ones((1,2)) for name in ("veget","veget_max","lai","frac_nobio","height","frac_age")})
    restart=SimpleNamespace(slowproc=slow,stomate=SimpleNamespace(),diffuco_precall=SimpleNamespace(soilalbedo_bg=np.zeros((1,2))),
        hydrol=SimpleNamespace(),thermosoil=SimpleNamespace(refsoc=None,e_soil_lat=latent),stomate_input=None,
        sechiba_restart_state=object(),stomate_readstart=SimpleNamespace(entry_state=object(),gas_state=object(),
        season_state=SimpleNamespace(dt_days_read=1.),remainder_state=SimpleNamespace(**{name:np.ones(1) for name in
        ("resp_hetero","co2_fire","ni_acc","litter_not_avail","tsurf_year","deepC_peat","depth_deepsoil","t2m_14")})))
    scaffold=SimpleNamespace(step=SimpleNamespace(tstep=0),first_step_restart_state=restart,
        payload=SimpleNamespace(is_watchout=False),
        diffuco_first_step_precall=SimpleNamespace(payload={"temp_growth":growth}),
        hydrol_first_step_precall=None, stomate_first_step_daily_accumulation=None,
        source_clock_context=SimpleNamespace(run_def_values={}, **vars(_source_clock_context())),
        **{name:None for name in ("enerbil_first_step_local","diffuco_first_step_local_enerbil_precall",
        "diffuco_control_salinity","diffuco_control_assembly","thermosoil_first_step_module",
        "condveg_first_step_module","hydrol_first_step_module")})
    packet=orch.driver_previous_step_state_from_timestep_scaffold(scaffold)
    assert packet.fields_by_component["thermosoil_previous_step_state"]["e_soil_lat"] is latent
    slowfields=packet.fields_by_component["slowproc_stomate_previous_step_state"]
    _,payload=orch._paper_later_day_slowproc_derivvar_payload(slowfields,vcmax_fix=np.full(2,31.),height_presc=np.full(2,9.),qsintcst=.1)
    np.testing.assert_array_equal(payload["temp_growth"],growth)


def test_forwarded_directory_reaches_real_stomate_reader(tmp_path,monkeypatch):
    """The actual caller carries the real NetCDF entry state into the boundary."""
    from pathlib import Path
    from shutil import copyfile
    from netCDF4 import Dataset
    import jax_orchidee.driver.stomate_boundary as boundary
    from jax_orchidee.driver.init import read_run_scalars
    root=Path(__file__).resolve().parents[2]
    config=root/"configs/orchidee_man_250919.yaml"
    templates=sorted((root/"reference/OUT/orc_calibrate_250919_sen/arg2_1.0/001.0-071.0").rglob("stomate_start.nc"))
    if not templates:pytest.skip("real paper restart unavailable")
    restored=tmp_path/"stomate_start.nc";copyfile(templates[0],restored)
    with Dataset(restored,"r+") as nc:nc.variables["biomass"][:]=37.25
    scalars=read_run_scalars(config)
    state = boundary.read_stomate_restart_entry_state(restored, allow_missing_thawed_humidity=True)
    monkeypatch.setattr(boundary,"parse_run_def",lambda path:{"NSTM":"3","RIVER_ROUTING":"FALSE"})
    monkeypatch.setattr(boundary,"paper_case_vertical_grids_from_used_run_def",lambda path:(np.ones(1),)*3)
    monkeypatch.setattr(boundary,"find_stomate_reference_files",lambda *a:pytest.fail("forwarding must suppress default historical reader"))
    seen={}
    def consumer(**kw):seen.update(kw);return "process-not-run"
    monkeypatch.setattr(boundary,"stomate_pre_step_ok_leak_boundary_inputs",consumer)
    tree=ast.parse(inspect.getsource(orch.paper_1961_driver_timestep_scaffold))
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=="paper_1961_first_step_stomate_boundary")
    result=eval(compile(ast.Expression(call),"<actual-restored-reader-call>","eval"),dict(
        paper_1961_first_step_stomate_boundary=boundary.paper_1961_first_step_stomate_boundary,
        config_path=config,step=SimpleNamespace(run_scalars=scalars),payload=SimpleNamespace(kjpindex=1),
        run_def_path=tmp_path/"unused.def",root=root,
        first_step_restart_state=SimpleNamespace(run_dir=tmp_path, stomate_input=restored, stomate=state)))
    assert result.stomate_files.start==restored
    assert seen["state"] is state
    np.testing.assert_array_equal(seen["state"].biomass,np.full_like(seen["state"].biomass,37.25))
