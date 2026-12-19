"""Live 13-channel decoder on the restricted, unfrozen PFT14 driver path.

The driver owns its normal year/day/half-hour chronology. Only the normal
and virtual soil-column solves are delegated to the candidate. Dynamic
weights, normalization and planned daily rows are passed to the scan.
"""

import hashlib
import pickle
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.sechiba import hydrol as hy

from .causal_water import Soil
from .coupled_bare import EquivalentBudget
from .decoder_weather import weather
from .delivery_capture import verify
from .water_decoder import Dawn, adjust, physical, plan, weather_code
from .water_ledger import settle

TILE = 3
PFT = 13
HYDROL = "hydrol_previous_step_state"


class DecoderRow(NamedTuple):
    p: object
    norm: object
    raw: object
    context: object
    clock: object


class SurfaceTile(NamedTuple):
    """The native diagnostic consumer uses only this surface member."""

    surface: object


_active = ContextVar("coupled_horizon_active")
_inputs = ContextVar("coupled_horizon_hydrol_inputs")


@contextmanager
def bound(var, value):
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def day_weather(forcing):
    """The exact atmospheric driver payload, before state-dependent wind adjustment."""
    aliases = {
        "istp": forcing.source_clock.istp,
        "t2m": forcing.temp_air,
        "pb": forcing.pb,
        "qair": forcing.qair,
        "v": forcing.v,
        "u": forcing.u,
        "swdown": forcing.swdown,
        "lwdown": forcing.lwdown,
        "rain": forcing.precip_rain,
        "precip_snow": forcing.precip_snow,
    }
    return weather({name: np.asarray(x).reshape(1, 48) for name, x in aliases.items()})[0]


def dawn(state, context):
    h = state.fields_by_component[HYDROL]
    roots = h.get("nroot")
    if roots is None:
        # Native year start rebuilds nroot from the source profile before
        # its first hydrology call (run_hydrol_first_step_module_from_precall).
        slow = state.fields_by_component["slowproc_stomate_previous_step_state"]
        roots = hy.hydrol_nroot_from_humcste(
            humcste=context.hydrol_humcste,
            dz_mm=context.hydrol_dz_mm,
            zz_mm=context.hydrol_zz_mm,
            altmax=slow.get("altmax"),
            ok_pc=context.hydrol_ok_pc,
            ok_leak=context.hydrol_ok_leak,
        )
    return Dawn(
        Soil(jnp.asarray(h["mc"])[0, :, TILE], jnp.asarray(roots)[0, PFT], jnp.asarray(h["us"])[0, PFT, TILE]),
        jnp.asarray(state.fields_by_component["diffuco_previous_step_state"]["evap_bare_lim"]).reshape(()),
    )


@jax.jit
def daily_plan(p, norm, state, met):
    return plan(p, norm, state, weather_code(p, norm, met[None])[0])


def forcing_day(day):
    if day.compiled_forcing_series is not None:
        return day.compiled_forcing_series
    return jax.tree.map(
        lambda *values: np.stack([np.asarray(x) for x in values]),
        *(driver._compiled_half_hour_forcing(item) for item in day.half_hour_inputs),
    )


def _domain(kw, inputs):
    """Check every invocation, including a perturbed weather/parameter run."""
    mc, mask = kw["mc"], kw["mask_soiltile"]
    verify(mc.shape == (1, 11, 6) and mask.shape == (1, 6), "single column")
    verify(not any(kw[k] for k in ("peat_hydro", "doponds", "check_cwrr", "tides")), "unsupported static HYDROL branch")
    expected = jnp.zeros_like(mask).at[0, TILE].set(1)
    for k, ok in {
        "mask": jnp.all(mask == expected),
        "area": jnp.all(kw["soiltile"] == expected),
        "vegtot": jnp.all(inputs["vegtot"] == 1),
        "PFT": jnp.all(inputs["veget_max"] == jnp.zeros_like(inputs["veget_max"]).at[0, PFT].set(1)),
        "texture": jnp.all(kw["njsc"] == 2),
        "drain": jnp.all(kw["free_drain_coef"][:, TILE] == 1),
        "wet": jnp.all(jnp.abs(kw["mcs"] - hy.USDA_MCS[1]) < 1e-14),
        "residual": jnp.all(jnp.abs(kw["mcr"] - hy.USDA_MCR[1]) < 1e-14),
        "dt": jnp.all(jnp.abs(kw["dt_days"] - 1 / 48) < 1e-14),
        "depth": jnp.all(kw["zmaxh_m"] == 2),
        "reinfiltration": jnp.all(kw["reinfiltration_soil"] == 0),
        "reinf_slope": jnp.all(jnp.asarray(kw["reinf_slope"]) == 0),
        "irrigation": jnp.all(kw["irrigation_soil"] == 0),
        "store": jnp.all(kw["water2infilt"] == 0),
        "subsink": jnp.all(kw["subsinksoil"] == 0),
        "inactive_mc": jnp.all(mc * (1 - mask[:, None, :]) == 0),
        "inactive_sink": jnp.all(kw["rootsink"] * (1 - mask[:, None, :]) == 0),
        "frozen": jnp.all(kw["profil_froz"] == 0),
        "liquid": jnp.all(jnp.abs(kw["mcl"] - mc) < 1e-12),
        "sechiba": jnp.all(kw["zwt_force"] > kw["zmaxh_m"]),
        "snowmelt": jnp.all(inputs["tot_melt"] == 0),
    }.items():
        checkify.check(ok, "invalid coupled horizon domain: " + k)


def _surface(kw, j):
    return hy.hydrol_soil_surface_water_setup(
        water2infilt=kw["water2infilt"][:, j],
        ae_ns_tile=kw["ae_ns"][:, j],
        subsinksoil=kw["subsinksoil"],
        precisol_ns_tile=kw["precisol_ns"][:, j],
        reinfiltration_soil=kw["reinfiltration_soil"][:, j],
        irrigation_soil_tile=kw["irrigation_soil"][:, j],
        is_crop_soil=bool(np.asarray(kw["is_crop_soil"])[j])
        if np.ndim(kw["is_crop_soil"])
        else bool(kw["is_crop_soil"]),
    )


def replace_column(row, inputs, kw, record=None):
    """Settle the 13 outputs with the actual current water exchanges.

    Uses the ledger with the driver's native saturation-routing switch and
    an exact common residual-floor representation. The driver computes root
    diagnostics and evaporation limit from the settled water and virtual budget.
    """
    _domain(kw, inputs)
    surfaces = tuple(SurfaceTile(_surface(kw, j)) for j in range(6))
    inactive = 1 - kw["mask_soiltile"][0]
    infiltration = jnp.stack([s.surface.flux_infilt[0] for s in surfaces])
    extraction = jnp.stack([s.surface.flux_top[0] for s in surfaces])
    checkify.check(
        jnp.all(infiltration * inactive == 0) & jnp.all(extraction * inactive == 0), "inactive tile exchange"
    )
    surface = surfaces[TILE].surface
    soil = Soil(kw["mc"][0, :, TILE], inputs["nroot"][0, PFT], inputs["us"][0, PFT, TILE])
    dz = kw["dz_mm"]
    net = (surface.flux_infilt - surface.flux_top)[0]
    demand = inputs["transpir"][0, PFT]
    # The ledger's uptake uses current us/humrel, matching the actual split.
    potential = kw["evapot"][0]
    bare = kw["frac_bare_ns"][0, TILE]
    proposal = physical(adjust(row.p, row.norm, soil, net, demand, potential, row.raw, row.context), row.norm.channels)
    out = settle(
        dz,
        soil,
        net,
        demand,
        proposal,
        potential,
        bare,
        inputs["vegtot"][0],
        exact_floor=True,
        ok_freeze_cwrr=kw["ok_freeze_cwrr"],
    )
    checkify.check(jnp.max(jnp.abs(kw["rootsink"][0, :, TILE] - out.sink)) < 1e-11, "live root sink mismatch")
    checkify.check(out.feasible & (jnp.abs(out.balance) < 1e-8), "infeasible coupled ledger")
    # Native wtd diagnosis precedes low-water smoothing. Its inputs are the
    # saturation-clipped learned pre-correction state, before smoothing.
    clipped = hy.hydrol_soil_clip_over_mcs2(mc=out.before_corrections[None], mcs=kw["mcs"], dz_mm=dz)
    wtd = hy.hydrol_effective_water_table_depth(mc=clipped.mc, zz_mm=kw["zz_mm"], mcs=kw["mcs"])
    grid_zero = jnp.zeros_like(kw["soiltile"])
    zero = jnp.zeros_like(kw["mc"])
    mc = zero.at[0, :, TILE].set(out.soil.mc)
    mcl = jnp.stack(
        tuple(hy.hydrol_mc_to_mcl(mc[:, :, j], kw["profil_froz"][:, :, j], kw["mcr"]) for j in range(6)), axis=2
    )
    drain = grid_zero.at[0, TILE].set(out.drain)
    runoff = grid_zero.at[0, TILE].set(out.runoff)
    under = jnp.zeros_like(grid_zero, dtype=bool).at[0, TILE].set(out.under)
    tmc = hy.hydrol_total_moisture_content(out.soil.mc[None], dz)
    tmc_grid = grid_zero.at[0, TILE].set(tmc[0])
    budget = jnp.where(potential > 1e-8, proposal[12] * potential, 0.0)
    virtual = EquivalentBudget(tmc_grid.at[0, TILE].set(tmc[0] - budget), grid_zero)
    # Match the ordinary source order: reconstruct final liquid first, then
    # refresh the freezing profile from final moisture at actual temperature.
    frozen = kw["profil_froz"]
    if kw["ok_freeze_cwrr"]:
        sp = hy.hydrol_soil_parameters(kw["soil_parameters"])
        frozen = hy.hydrol_soil_froz_profile(
            temp_hydro=kw["temp_hydro"],
            mc=mc,
            njsc=kw["njsc"],
            dh_mm=kw["dh_mm"],
            peat_hydro=False,
            peat_tiles=kw["peat_tiles"],
            ok_thermodynamical_freezing=kw["ok_thermodynamical_freezing"],
            fr_dt=kw["fr_dt"],
            froz_frac_corr=kw["froz_frac_corr"],
            smtot_corr=kw["smtot_corr"],
            max_froz_hydro=kw["max_froz_hydro"],
            mcr_point=kw["mcr"],
            mcs_point=kw["mcs"],
            nvan=sp.nvan,
            avan=sp.avan,
            mcr=sp.mcr,
            mcs=sp.mcs_mineral,
        )
    checkify.check(jnp.all(frozen == 0), "candidate entered frozen soil")
    if record is not None:
        jax.debug.callback(
            record,
            row.clock,
            dict(
                proposal=proposal,
                balance=out.balance,
                actual_sink=out.sink,
                expected_roots=out.soil.roots,
                expected_us=out.soil.us,
                expected_limit=out.limit,
                feasible=out.feasible,
                net=net,
                pre_correction_mc=out.before_corrections,
                virtual_budget=budget,
                saturation=clipped.rudr_corr[0],
            ),
            ordered=True,
        )
    wtd_grid = jnp.full_like(grid_zero, kw["undef_sechiba"]).at[0, TILE].set(wtd.wtd_ns[0])

    def routing(name):
        return jnp.zeros((1,), dtype=mc.dtype) if kw[name] is None else jnp.asarray(kw[name])

    runoff2peat = grid_zero if kw.get("runoff2peat") is None else jnp.asarray(kw["runoff2peat"])
    return hy.HydrolSoilAllTilesExplicitResult(
        tile_results=surfaces,
        mc=mc,
        mcl=mcl,
        profil_froz_hydro_ns=frozen,
        qflux=zero,
        ru_ns=runoff,
        dr_ns=drain,
        water2infilt=grid_zero,
        tmc=tmc_grid,
        tmc_soil=tmc_grid,
        wtd_ns=wtd_grid,
        is_under_mcr=under,
        runoff2peat=runoff2peat,
        run2peat=routing("run2peat"),
        run2man=routing("run2man"),
        wt_ab=routing("wt_ab"),
        wt_ab_tide=routing("wt_ab_tide"),
        evap_bare_limit_alt=virtual,
        tmcint_for_evap_bare_limit=tmc_grid,
    )


def scan_identity(options, context_identity):
    """Static captures must agree before a later trial can reuse the scan."""
    context = options["context"]
    template = options["base_payload_template"]
    hydrol = options["hydrol_static_template"]
    tables = options["hydrol_runtime_static_tables"]
    spec = options["runtime_spec"]
    metadata = (
        template.kjpindex,
        template.nbindex,
        template.missing_fields,
        template.soilclass_sub_index,
        template.soilclass_sub_area,
        template.is_watchout,
        options["run_scalars"],
        {k: hydrol[k] for k in ("pref_soil_veg", "peat_tiles") if k in hydrol},
    )
    return (
        context_identity,
        driver._source_clock_setup(context).binding.binding_key,
        str(options["config_path"]),
        hashlib.sha256(pickle.dumps(metadata, protocol=5)).digest(),
        spec.components,
        spec.field_names_by_component,
        int(tables.mineral.imin),
        int(tables.mineral.imax),
        tuple(k for k in hydrol if not k.startswith("_") and k not in {"pref_soil_veg", "peat_tiles"}),
        tuple(context.diffuco_pft14_static_kwargs["trans_co2_pft_params"]),
        options.get("capture_daily_flux_labels", False),
    )


def make_scan(options):
    """Compile the same driver transition with one explicit extra scan-row operand.

    Corresponds to orchestration.py _paper_compiled_sechiba_scan, lines
    11910–12048. Public day assembly, first-half-hour handling and daily
    fold still run through the original driver.
    """
    config_path = options["config_path"]
    context = options["context"]
    template = options["base_payload_template"]
    run_scalars = options["run_scalars"]
    hydrol = options["hydrol_static_template"]
    tables = options["hydrol_runtime_static_tables"]
    verify(not options.get("capture_daily_flux_labels"), "unsupported daily labels")
    dynamic_names = tuple(k for k in hydrol if not k.startswith("_") and k not in {"pref_soil_veg", "peat_tiles"})
    hydrol_static = {k: hydrol[k] for k in ("pref_soil_veg", "peat_tiles") if k in hydrol}
    diffuco_static = {
        k: v
        for k, v in context.diffuco_pft14_static_kwargs.items()
        if k not in {"trans_co2_pft_params", "rstruct_const"}
    }
    trans_static = {
        k: v for k, v in context.diffuco_pft14_static_kwargs["trans_co2_pft_params"].items() if k == "ok_laidev"
    }

    def scan(
        initial,
        forcing_series,
        landpoint,
        hydrol_values,
        table_values,
        day_inputs,
        diffuco_parameters,
        p,
        norm,
        raw,
        ctx,
    ):
        def body(carry, item):
            forcing, prediction, local = item
            verify(forcing.watchout is None, "unsupported watchout coupling")
            payload = replace(
                template,
                **landpoint,
                zlev=forcing.zlev,
                zlevuv=forcing.zlevuv,
                u=forcing.u,
                v=forcing.v,
                qair=forcing.qair,
                temp_air=forcing.temp_air,
                pb=forcing.pb,
                precip_rain=forcing.precip_rain,
                precip_snow=forcing.precip_snow,
                lwdown=forcing.lwdown,
                swdown=forcing.swdown,
                ccanopy=forcing.ccanopy,
                salinity=forcing.salinity,
                tide_height=forcing.tide_height,
                is_watchout=False,
                **{k: None for k in driver.WATCHOUT_COUPLING_FIELDS},
            )
            runtime_forcing = SimpleNamespace(zlev=forcing.zlev, zlevuv=forcing.zlevuv, u=forcing.u, v=forcing.v)
            hydrol_template = dict(hydrol_static)
            hydrol_template.update(zip(dynamic_names, hydrol_values, strict=True))
            runtime_tables = driver._hydrol_runtime_static_tables_from_compiled_arrays(
                table_values, imin=int(tables.mineral.imin), imax=int(tables.mineral.imax)
            )
            diffuco = dict(diffuco_static)
            diffuco.update(
                trans_co2_pft_params={**trans_static, **diffuco_parameters.trans_co2},
                rstruct_const=diffuco_parameters.rstruct_const,
            )
            with bound(_active, DecoderRow(p, norm, prediction, local, forcing.source_clock.local_tstep)):
                result = driver._paper_1961_next_step_runtime_result_compact(
                    config_path,
                    previous_state=carry,
                    year=forcing.source_clock.year,
                    tstep=forcing.source_clock.local_tstep,
                    fixed_format_trace_dir=None,
                    static_trace_fields=None,
                    used_run_def_path=context.run_def_path,
                    prepared_context=context,
                    hydrol_static_template=hydrol_template,
                    hydrol_runtime_static_tables=runtime_tables,
                    diffuco_day_static_cache=None,
                    compiled_diffuco_day_inputs=day_inputs,
                    compiled_diffuco_static_kwargs=diffuco,
                    module_jit=True,
                    diffuco_local_jit=True,
                    prebuilt_base_payload=payload,
                    runtime_run_scalars=run_scalars,
                    runtime_forcing=runtime_forcing,
                    capture_daily_flux_step=False,
                    source_clock=forcing.source_clock,
                    hydrol_tide_forcing=forcing.hydrol_tide_forcing,
                )
            return result.next_state, tuple(result.entry_payload[k] for k in driver._COMPILED_STOMATE_ENTRY_FIELDS)

        final, entries = jax.lax.scan(body, initial, (forcing_series, raw, ctx))
        return final, entries, None

    return jax.jit(checkify.checkify(scan))


@contextmanager
def installed(p, norm, *, rain_scale=1.0, rain_start=1, rain_days=1, record=None, encoded_day=None):
    """Install a process-local research adapter. Every operand is per invocation.

    The original rebase runs before the first dawn is read. In control mode
    use p=None, preserving the original physical compiled scan and module.
    During tracing of a compiled later-day block, encoded_day is the
    differentiable weather code for the current row of the admitted scan.
    """
    if encoded_day is not None:
        verify(p is not None and rain_scale == 1.0 and record is None, "compiled day contract")
    original_day = driver._paper_1961_later_day_half_hour_transition
    original_scan = driver._paper_compiled_sechiba_scan
    original_core = hy._hydrol_module_closure_core_jit
    original_tiles = hy.hydrol_soil_all_tiles_explicit_step
    plans = ContextVar("coupled_horizon_plans")
    scans = {}
    identities = {}
    session = SimpleNamespace(p=p, norm=norm, rain_scale=rain_scale, rain_start=rain_start, rain_days=rain_days)

    def configure(p, norm, rain_scale, rain_start, rain_days):
        verify((session.p is None) == (p is None), "cannot switch physical/learned mode in a live session")
        session.p, session.norm = p, norm
        session.rain_scale, session.rain_start, session.rain_days = rain_scale, rain_start, rain_days

    def stats():
        return dict(
            scan_entries=len(scans),
            scan_specializations=sum(x[1]._cache_size() for x in scans.values()),
            core_specializations=compiled_core._cache_size(),
        )

    session.configure, session.stats = configure, stats

    def substitute(**kw):
        return replace_column(_active.get(), _inputs.get(), kw, record)

    def core(row, **kw):
        with bound(_active, row), bound(_inputs, kw):
            return hy._hydrol_module_closure_core(**kw)

    compiled_core = jax.jit(checkify.checkify(core), static_argnames=hy.HYDROL_MODULE_CLOSURE_JIT_STATIC_ARGNAMES)

    def core_dispatch(**kw):
        error, out = compiled_core(_active.get(), **kw)
        checkify.check_error(error)
        return out

    def scan_factory(**options):
        context = options["context"]
        prior = identities.get(id(context))
        if prior is None or prior[0]() is not context:
            identities[id(context)] = (weakref.ref(context), driver._later_day_compilation_identity(context))
        key = scan_identity(options, identities[id(context)][1])
        if key not in scans:
            scans[key] = (context, make_scan(options))
        compiled = scans[key][1]

        def admitted(initial, forcing, *args):
            driver._validate_compiled_source_clock_series(context, initial, forcing)
            raw, ctx = plans.get()
            error, result = compiled(
                initial, forcing, *args, session.p, session.norm, raw[1:], None if ctx is None else ctx[1:]
            )
            checkify.check_error(error)
            return result

        return admitted

    def day(config, **kw):
        if session.p is not None:
            verify(not kw.get("capture_daily_flux_labels", False), "unsupported native daily flux labels")
        day_inputs = kw["day_inputs"]
        forcing = forcing_day(day_inputs)
        d = day_inputs.start // 48 + 1
        if session.rain_start <= d < session.rain_start + session.rain_days and session.rain_scale != 1.0:
            forcing = forcing._replace(precip_rain=forcing.precip_rain * session.rain_scale)
            kw["day_inputs"] = replace(day_inputs, compiled_forcing_series=forcing)
        if session.p is None:
            return original_day(config, **kw)
        initial = dawn(kw["initial_state"], kw["context"])
        if encoded_day is None:
            clock = np.asarray(forcing.source_clock.local_tstep).reshape(48)
            verify(np.array_equal(clock, np.arange(day_inputs.start, day_inputs.start + 48)), "plan clock")
            raw, ctx = daily_plan(session.p, session.norm, initial, day_weather(forcing))
        else:
            # The original host validator has admitted the entire day series.
            # day_inputs.start is a static template, not the dynamic clock.
            clock = forcing.source_clock.local_tstep.reshape(48)
            raw, ctx = plan(session.p, session.norm, initial, encoded_day)
        with (
            bound(plans, (raw, ctx)),
            bound(_active, DecoderRow(session.p, session.norm, raw[0], None if ctx is None else ctx[0], clock[0])),
        ):
            return original_day(config, **kw)

    driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
    driver._paper_1961_later_day_half_hour_transition = day
    if p is not None:
        driver._paper_compiled_sechiba_scan = scan_factory
        hy._hydrol_module_closure_core_jit = core_dispatch
        hy.hydrol_soil_all_tiles_explicit_step = substitute
    try:
        yield session
    finally:
        driver._paper_1961_later_day_half_hour_transition = original_day
        driver._paper_compiled_sechiba_scan = original_scan
        hy._hydrol_module_closure_core_jit = original_core
        hy.hydrol_soil_all_tiles_explicit_step = original_tiles
        driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
