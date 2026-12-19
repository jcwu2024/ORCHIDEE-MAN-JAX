"""Audit two autonomous compact control days against the native half-hour capture."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ATOL = 1e-8
RTOL = 1e-10
STEPS = 48
DAYS = 2
SOURCES = (
    "compact_trace",
    "compact_package",
    "compact_model",
    "compact_prepare",
    "compact_driver",
    "compact_capture",
    "compact_carbon",
    "native_carbon_inputs",
    "compact_exchange",
    "compact_safe_c3",
    "compact_energy",
    "compact_water",
    "water_ledger",
    "causal_water",
    "compact_heat",
    "compact_surface",
    "water_decoder",
    "decoder_weather",
    "delivery_capture",
    "delivery_observer",
    "stage_capture",
    "hybrid_inputs",
    "hybrid_run",
    "memory_inputs",
    "fit_water",
)


def comparison(actual, expected, clock, unit, *, discrete=False):
    """Element-level errors with the original frame, native unit and worst location."""
    a, b = np.asarray(actual), np.asarray(expected)
    verify(a.shape == b.shape and a.shape[:2] == clock.shape, ("trace shape", a.shape, b.shape, clock.shape))
    verify(
        a.dtype.kind in "biuf" and b.dtype.kind in "biuf" and np.isfinite(a).all() and np.isfinite(b).all(),
        "nonfinite trace",
    )
    d = a.astype(np.float64) - b.astype(np.float64)
    error = np.abs(d)
    index = np.unravel_index(error.argmax(), error.shape)
    tol = ATOL + RTOL * np.abs(b.astype(np.float64))
    scaled = error / tol
    scaled_index = np.unravel_index(scaled.argmax(), scaled.shape)
    outside = a != b if discrete else error > tol
    per_frame = outside.reshape(*clock.shape, -1).any(-1)

    def location(i):
        return dict(
            day=int(i[0]) + 1,
            half_hour=int(i[1]) + 1,
            istp=int(clock[i[:2]]),
            zero_based_subindex=[int(k) for k in i[2:]],
            actual=a[i].item(),
            reference=b[i].item(),
        )

    return dict(
        unit=unit,
        shape=list(a.shape),
        discrete=discrete,
        elements=int(a.size),
        frames=int(clock.size),
        exact_elements=int((a == b).sum()),
        maximum_abs=float(error[index]),
        rms=float(np.sqrt(np.mean(d * d))),
        mean_signed=float(d.mean()),
        maximum_scaled_error=float(scaled[scaled_index]),
        maximum_scaled_location=location(scaled_index),
        nonmatching_elements=int(outside.sum()),
        nonmatching_frames=int(per_frame.sum()),
        nonmatching_istp=clock[per_frame].tolist(),
        passed=not bool(np.any(outside)),
        worst=location(index),
    )


def previous(first, after):
    """Use the sole initial carry, then the model's own previous half-hour outputs."""
    x = np.asarray(after)
    flat = x.reshape(-1, *x.shape[2:])
    return np.concatenate((np.asarray(first)[None], flat[:-1]), axis=0).reshape(x.shape)


def select(frames, key, tail=()):
    """Keep day/step axes and explicitly select the native point/PFT axes."""
    return frames[key][(slice(None), slice(None), *tail)]


def surface_heat_roundoff(cap, old, new, energy, ref_cap, ref_old, ref_new, ref_energy, clock):
    """Propagate the actual inlet/output deviations through THERMOSOIL's product.

    thermosoil.f90::thermosoil_energy 2444–2455 computes the warm diagnostic
    using the old area heat capacity and the difference of two temperatures.
    """
    cap, old, new, energy, ref_cap, ref_old, ref_new, ref_energy = map(
        np.asarray, (cap, old, new, energy, ref_cap, ref_old, ref_new, ref_energy)
    )
    actual_product = cap * (new - old)
    ref_product = ref_cap * (ref_new - ref_old)
    discrepancy = np.abs(energy - ref_energy)
    given_bound = np.abs(cap - ref_cap) * np.abs(new - old) + np.abs(ref_cap) * (
        np.abs(new - ref_new) + np.abs(old - ref_old)
    )
    formula_error = np.abs(energy - actual_product) + np.abs(ref_energy - ref_product)
    arithmetic_pad = 4 * np.finfo(np.float64).eps * (np.abs(actual_product) + np.abs(ref_product))
    bound = given_bound + formula_error + arithmetic_pad
    tol = ATOL + RTOL * np.abs(ref_energy)
    failures = []
    for d, h in np.argwhere(discrepancy > tol):
        i = (d, h)
        failures.append(
            dict(
                day=int(d) + 1,
                half_hour=int(h) + 1,
                istp=int(clock[i]),
                actual=float(energy[i]),
                reference=float(ref_energy[i]),
                absolute_difference=float(discrepancy[i]),
                temperature_new_difference_K=float(new[i] - ref_new[i]),
                temperature_old_difference_K=float(old[i] - ref_old[i]),
                inlet_soilcap_difference_J_m2_K=float(cap[i] - ref_cap[i]),
                generic_tolerance=float(tol[i]),
                source_operand_bound_J_m2=float(given_bound[i]),
                total_roundoff_bound_J_m2=float(bound[i]),
                within_operand_bound=bool(discrepancy[i] <= given_bound[i] + arithmetic_pad[i]),
                within_product_bound=bool(discrepancy[i] <= bound[i]),
            )
        )
    return dict(
        formula="soilcap_inlet * (temp_sol_new - temp_sol_beg_inlet)",
        source="thermosoil.f90::thermosoil_energy 2444–2455; thermosoil.py 1636–1669",
        maximum_source_formula_residual_compact_J_m2=float(np.max(np.abs(energy - actual_product))),
        maximum_source_formula_residual_reference_J_m2=float(np.max(np.abs(ref_energy - ref_product))),
        maximum_source_operand_bound_J_m2=float(np.max(given_bound)),
        all_frames_within_operand_bound=bool(np.all(discrepancy <= given_bound + arithmetic_pad)),
        all_frames_within_source_bound=bool(np.all(discrepancy <= bound)),
        generic_tolerance_exceptions=failures,
    )


def compare_trace(site, initial, days, detail, frames):
    """Only called after autonomous integration finishes; archive is comparison-only."""
    import jax
    import jax.numpy as jnp

    from .compact_surface import litter_drysoil_frac

    a, x, e, w, t, s, c, inundation = detail
    fast, heat, surface = initial.fast, t.next_state, s.next_state
    clock = np.asarray(frames["istp"])
    results = {}
    values = {}
    used = set()

    def add(name, actual, key, unit, tail=(), *, discrete=False):
        target = select(frames, key, tail)
        metric = comparison(actual, target, clock, unit, discrete=discrete)
        metric["reference"] = dict(field=key, native_tail=[str(v) for v in tail])
        results[name] = metric
        used.add(key)
        values[name] = np.asarray(actual)

    def derived(name, actual, target, source, unit, *, discrete=False):
        metric = comparison(actual, target, clock, unit, discrete=discrete)
        metric["reference"] = dict(derived=source)
        results[name] = metric
        values[name] = np.asarray(actual)

    # Raw atmospheric data independent of the model and the transformed winds.
    for operand, key, unit in (
        ("zlev", "forcing__zlev", "m"),
        ("zlevuv", "forcing__zlevuv", "m"),
        ("u", "forcing__u", "m/s"),
        ("v", "forcing__v", "m/s"),
        ("qair", "qair", "kg/kg"),
        ("temp_air", "t2m", "K"),
        ("pb", "pb", "hPa"),
        ("precip_rain", "rain", "mm/step"),
        ("lwdown", "lwdown", "W/m²"),
        ("swdown", "swdown", "W/m²"),
        ("ccanopy", "ca", "ppm"),
    ):
        add("forcing." + operand, getattr(days.air, operand), key, unit)
    for name, unit in (
        ("u", "m/s"),
        ("v", "m/s"),
        ("q_cdrag", "1"),
        ("q_cdrag_pft", "1"),
        ("raero", "s/m"),
        ("rau", "kg/m³"),
    ):
        add("aero." + name, getattr(a, name), "exchange__" + name, unit)
    derived(
        "aero.speed",
        a.speed,
        np.maximum(frames["energy__min_wind"], np.hypot(frames["exchange__u"], frames["exchange__v"])),
        "max(energy__min_wind,hypot(exchange__u,exchange__v))",
        "m/s",
    )

    exchange_units = dict(
        valpha="1",
        vbeta="1",
        vbeta_pft="1",
        vbeta1="1",
        vbeta2="1",
        vbeta3="1",
        vbeta3pot="1",
        vbeta4="1",
        vbeta4_pft="1",
        vbeta5="1",
        humrel="1",
        gpp="g C/m²/step",
        gsmean="mol CO₂/m²/s",
        rveget="s/m",
        rstruct="s/m",
        cimean="ppm",
        gstot_m_per_s="m/s",
        gstop_m_per_s="m/s",
        cresist="1",
        leaf_ci="ppm",
        vbeta23="1",
        qsatt_surface="kg/kg",
        assimilate="boolean",
    )
    for name, unit in exchange_units.items():
        add("exchange." + name, getattr(x, name), "exchange__" + name, unit, discrete=name == "assimilate")
    add("exchange.inlet_humrel", previous(fast.humrel, w.humrel), "exchange__humrel_in", "1")
    add("exchange.inlet_rstruct", previous(fast.rstruct, x.rstruct), "exchange__rstruct_in", "s/m")
    add("exchange.inlet_temp_sol", previous(fast.ground_temperature, e.temp_sol), "exchange__temp_sol", "K")
    add("exchange.inlet_qsurf", previous(fast.qsurf, e.qsurf), "exchange__qsurf", "kg/kg")
    add("exchange.inlet_qsintveg", previous(fast.soil.store, c.store), "exchange__qsintveg", "mm")
    add("exchange.inlet_beta", previous(fast.soil.limit, c.limit), "exchange__evap_bare_lim", "1")
    add("exchange.inundation", inundation, "exchange__control_inudate", "1")

    # ENERBIL original grid and active PFT outputs (explicit grid/PFT axes).
    energy_fields = {
        "temp_sol": ("surftemp", "temp_sol_new", "K", False),
        "qair": ("surftemp", "qair_new", "kg/kg", False),
        "epot_air": ("surftemp", "epot_air_new", "J/kg", False),
        "qsol_sat_new": ("surftemp", "qsol_sat_new", "kg/kg", False),
        "qsurf": ("flux", "qsurf", "kg/kg", False),
        "evapot": ("flux", "evapot", "mm/step", False),
        "evapot_penm": ("evapot_corr", "evapot_corr", "mm/step", False),
        "bare": ("evapveg_grid", "vevapnu", "mm/step", False),
        "snow": ("evapveg_grid", "vevapsno", "mm/step", False),
        "flood": ("evapveg_grid", "vevapflo", "mm/step", False),
        "bare_pft": ("evapveg_pft", "vevapnu_pft", "mm/step", True),
        "wet": ("evapveg_pft", "vevapwet", "mm/step", True),
        "transpir": ("evapveg_pft", "transpir", "mm/step", True),
        "transpot": ("evapveg_pft", "transpot", "mm/step", True),
        "vevapp": ("flux", "vevapp", "mm/step", False),
        "netrad": ("flux", "netrad", "W/m²", False),
        "fluxlat": ("flux", "fluxlat", "W/m²", False),
        "fluxsens": ("flux", "fluxsens", "W/m²", False),
        "lwup": ("flux", "lwup", "W/m²", False),
        "lwnet": ("flux", "lwnet", "W/m²", False),
        "tsol_rad": ("flux", "tsol_rad", "K", False),
    }
    for name, (group, key, unit, pft) in energy_fields.items():
        add("energy." + name, getattr(e, name), f"energy__out_{group}_{key}", unit, (0, 13) if pft else (0,))
    add(
        "energy.inlet_soilcap",
        previous(fast.thermal.soilcap[0], heat.soilcap[..., 0]),
        "energy__soilcap",
        "J/m²/K",
        (0,),
    )
    add(
        "energy.inlet_soilflx", previous(fast.thermal.soilflx[0], heat.soilflx[..., 0]), "energy__soilflx", "W/m²", (0,)
    )
    old_albedo = previous(fast.surface.albedo[0], surface.albedo[..., 0, :])
    swnet = np.asarray(days.air.swdown) * (1 - (old_albedo[..., 0] + old_albedo[..., 1]) / 2)
    add("energy.inlet_swnet", swnet, "energy__swnet", "W/m²", (0,))

    # Both diagnostic and prognostic HYDROL values on the single active tile.
    for name, actual, key, unit in (
        ("inlet_mc", previous(fast.soil.soil.mc, c.soil.mc), "inlet_mc", "m³/m³"),
        ("inlet_roots", previous(fast.soil.soil.roots, c.soil.roots), "inlet_roots", "1"),
        ("inlet_uptake", previous(fast.soil.soil.us, c.soil.us), "inlet_us", "1"),
        ("mc", c.soil.mc, "final_mc", "m³/m³"),
        ("liquid", w.mcl_layh, "liquid", "m³/m³"),
        ("roots", c.soil.roots, "roots", "1"),
        ("uptake", c.soil.us, "uptake", "1"),
        ("inlet_store", previous(fast.soil.store, c.store), "store_in", "mm"),
        ("store", c.store, "store", "mm"),
        ("ground", w.ground, "ground", "mm/step"),
        ("intercepted", w.intercepted, "intercepted", "mm/step"),
        ("tile_bare", w.ae, "split_ae", "mm/step"),
        ("sink", w.sink, "sink", "mm/step"),
        ("runoff", w.runoff, "runoff", "mm/step"),
        ("drain", w.drain, "drain", "mm/step"),
        ("humrel", w.humrel, "end_humrel", "1"),
        ("growth", w.growth, "vegstress", "1"),
        ("litter", w.litter, "litter", "mm"),
        ("beta", c.limit, "limit_out", "1"),
        ("mc_layh", w.mc_layh, "heat__mc_layh", "m³/m³"),
        ("mcl_layh", w.mcl_layh, "heat__mcl_layh", "m³/m³"),
        ("soilmoist", w.soilmoist, "heat__tmc_layh", "mm"),
        ("shumdiag_perma", w.shumdiag_perma, "heat__shumdiag_perma", "1"),
    ):
        add("water." + name, actual, key, unit)
    add("water.shumdiag", w.shumdiag, "surface__entry_shumdiag", "1", (0,))
    add("water.under", w.under, "under", "boolean", discrete=True)
    net = np.asarray(w.ground - w.ae)
    add("water.surface_infiltration", np.maximum(net, 0.0), "flux_infilt", "mm/step")
    add("water.surface_extraction", np.maximum(-net, 0.0), "flux_top", "mm/step")
    derived("water.actual_transpiration", w.transpiration, frames["sink"].sum(-1), "sum(sink, node)", "mm/step")
    derived(
        "water.virtual_budget",
        w.virtual_budget,
        frames["tmcint"] - frames["tmc_dummy"] - frames["flux_bottom"],
        "tmcint - tmc_dummy - flux_bottom",
        "mm/step",
    )

    # CONDVEG post-step states and source diagnostic reconstructed from this run's litter.
    for name, unit in (("albedo", "1"), ("emis", "1"), ("z0m", "m"), ("z0h", "m"), ("roughheight", "m")):
        add("surface." + name, getattr(surface, name), "surface__" + name, unit)
    for name in ("alb_bare", "alb_veget"):
        add("surface." + name, getattr(s, name), "surface__" + name, "1")
    litter = np.asarray(w.litter)
    dry = jax.device_get(
        jax.jit(jax.vmap(lambda v, dz: litter_drysoil_frac(v, dz), in_axes=(0, None)))(
            jnp.asarray(litter.ravel()), site.water.dz
        )
    )
    add("surface.drysoil_frac", dry.reshape(*clock.shape, 1), "surface__drysoil_frac", "1")

    # THERMOSOIL post-step active PFT14 slot; preserve its actual geometry.
    for name, actual, key, unit in (
        ("ptn", heat.ptn[..., 0, :, 1], "ptn", "K"),
        ("cgrnd", heat.cgrnd[..., 0, :, 1], "cgrnd", "K"),
        ("dgrnd", heat.dgrnd[..., 0, :, 1], "dgrnd", "1"),
        ("pcapa", t.pcapa[..., 0, :, 1], "pcapa", "J/m³/K"),
        ("pkappa", t.pkappa[..., 0, :, 1], "pkappa", "W/m/K"),
        ("pcapa_en", heat.pcapa_en[..., 0, :, 1], "heat__pcapa_en", "J/m³/K"),
        ("long_moisture", heat.shum_ngrnd_permalong[..., 0, :, 1], "heat__shum_ngrnd_permalong", "1"),
        ("ptn_beg", t.ptn_beg[..., 0, :, 1], "heat__ptn_beg", "K"),
    ):
        add("heat." + name, actual, key, unit, (slice(None), 13))
    for name, actual, key, unit in (
        ("soilcap", heat.soilcap[..., 0], "soilcap", "J/m²/K"),
        ("soilflx", heat.soilflx[..., 0], "soilflx", "W/m²"),
        ("stempdiag", heat.stempdiag[..., 0, :], "stempdiag", "K"),
        ("cgrnd_snow", heat.cgrnd_snow[..., 0, :], "heat__cgrnd_snow", "K"),
        ("dgrnd_snow", heat.dgrnd_snow[..., 0, :], "heat__dgrnd_snow", "1"),
        ("lambda_snow", heat.lambda_snow[..., 0], "heat__lambda_snow", "1"),
        ("temp_sol_beg", heat.temp_sol_beg[..., 0], "heat__temp_sol_beg", "K"),
        ("surfheat_incr", t.surfheat_incr[..., 0], "heat__surfheat_incr", "J/m²"),
        ("coldcont_incr", t.coldcont_incr[..., 0], "heat__coldcont_incr", "J/m²"),
    ):
        add("heat." + name, actual, key, unit)
    add("heat.soilcap_pft", heat.soilcap_pft[..., 0, 1], "heat__soilcap_pft", "J/m²/K", (13,))
    add("heat.soilflx_pft", heat.soilflx_pft[..., 0, 1], "heat__soilflx_pft", "W/m²", (13,))
    old_heat_temperature = previous(fast.ground_temperature, heat.temp_sol_beg[..., 0])
    add("heat.inlet_temp_sol_beg", old_heat_temperature, "heat__inlet_temp_sol_beg", "K")
    heat_roundoff = surface_heat_roundoff(
        previous(fast.thermal.soilcap[0], heat.soilcap[..., 0]),
        old_heat_temperature,
        e.temp_sol,
        t.surfheat_incr[..., 0],
        frames["heat__inlet_soilcap"],
        frames["heat__inlet_temp_sol_beg"],
        frames["heat__temp_sol_new"],
        frames["heat__surfheat_incr"],
        clock,
    )

    # Exact discrete comparisons, including zero support and exchange/freeze gates.
    for name, actual, target, field in (
        ("roots_active", c.soil.roots > 0, frames["roots"] > 0, "roots > 0"),
        ("uptake_active", c.soil.us > 0, frames["uptake"] > 0, "uptake > 0"),
        (
            "water_available",
            previous(fast.humrel, w.humrel) > 1e-8,
            frames["exchange__humrel_in"] > 1e-8,
            "humrel_in > 1e-8",
        ),
        ("beta_active", c.limit > 0, frames["limit_out"] > 0, "limit_out > 0"),
        ("potential_active", e.evapot > 1e-8, frames["potential"] > 1e-8, "potential > 1e-8"),
        ("GPP_zero", x.gpp == 0, frames["gpp"] == 0, "gpp == 0"),
        ("transpiration_zero", e.transpir == 0, frames["transpir"] == 0, "transpir == 0"),
        ("wet_dew", e.wet < 0, frames["wet"] < 0, "wet < 0"),
        ("bare_dew", e.bare < 0, frames["bare"] < 0, "bare < 0"),
        (
            "snow_free",
            e.snow == 0,
            frames["energy__out_evapveg_grid_vevapsno"][..., 0] == 0,
            "native snow evaporation == 0",
        ),
        (
            "flood_free",
            e.flood == 0,
            frames["energy__out_evapveg_grid_vevapflo"][..., 0] == 0,
            "native flood evaporation == 0",
        ),
        (
            "warm_surface",
            e.temp_sol > 273.15,
            frames["heat__temp_sol_new"] > 273.15,
            "native new surface temperature > 273.15 K",
        ),
        (
            "warm_soil",
            heat.ptn[..., 0, :, 1] > 273.15,
            frames["ptn"][..., 13] > 273.15,
            "native active PFT14 thermal profile > 273.15 K",
        ),
    ):
        derived("gate." + name, actual, target, field, "boolean", discrete=True)
    residuals = {
        name: float(np.max(np.abs(np.asarray(value))))
        for name, value in (
            ("water_mm", w.balance),
            ("canopy_mm", w.canopy_balance),
            ("energy_W_m2", e.energy_residual),
            ("evaporation_mm", e.water_residual),
        )
    }
    residuals["feasible_steps"] = int(np.asarray(w.feasible).sum())
    return dict(
        metrics=results,
        residuals=residuals,
        surface_heat_roundoff=heat_roundoff,
        direct_reference_fields=sorted(used),
        other_capture_fields=sorted(set(frames) - used),
    ), values


def capture(folder, bundle, ident, root):
    info = json.loads((folder / "run.json").read_bytes())
    for key in ("site", "year", "initial_clock", "checkpoint_sha256", "forcing_sha256", "parameter_readback"):
        verify(info[key] == bundle["start"][key], ("capture provenance", key))
    verify(
        info["physics"] == bundle["physics"] and info["runtime"]["source_sha256"] == ident["source_sha256"],
        "capture source",
    )
    verify(
        info["verified"] == DAYS and info["deck_sha256"] == bundle["deck"] and len(info["differences"]) == DAYS,
        "capture control",
    )
    verify(
        all(not x["ledger"] and all(v["passed"] for v in x["readouts"].values()) for x in info["differences"]),
        "capture against old control",
    )
    paths = {"boundary.npz": "boundary", "slow.npz": "slow", "days.jsonl": "daily", "used_run.def": "deck_sha256"}
    for file, key in paths.items():
        verify(sha((folder / file).read_bytes()) == info[key], ("capture SHA", file))
    verify(scripts(info["scripts"].keys()) == info["scripts"], "capture scripts")
    stage = root / "outputs/research/monthly_coarse_graining/stages_20261218" / (bundle["site_code"] + "-boundary")
    verify(sha((stage / "run.json").read_bytes()) == info["control"], "older stage manifest")
    stage_meta = json.loads((stage / "run.json").read_bytes())
    for file, name in (("stages.npz", "frames"), ("days.jsonl", "daily"), ("used_run.def", "deck_sha256")):
        verify(sha((stage / file).read_bytes()) == stage_meta[name], ("older stage SHA", file))
    with np.load(folder / "boundary.npz", allow_pickle=False) as z:
        frames = dict(z)
    verify(sorted(frames) == info["fields"] and len(frames) == 304, "captured fields")
    verify(all(x.shape[:2] == (DAYS, STEPS) and np.isfinite(x).all() for x in frames.values()), "capture completeness")
    expected_area = np.zeros_like(frames["areas"])
    expected_area[..., 3] = 1.0
    for key in ("areas", "mask"):
        np.testing.assert_array_equal(frames[key], expected_area)
    np.testing.assert_array_equal(frames["veget_max"], 1.0)
    for key in ("frozen", "precip_snow", "final_store", "irrigation", "reinfiltration", "subsink"):
        np.testing.assert_array_equal(frames[key], 0.0)
    clock = bundle["start"]["initial_clock"] + np.arange(1, DAYS * STEPS + 1).reshape(DAYS, STEPS)
    np.testing.assert_array_equal(frames["istp"], clock)
    rows = [json.loads(r) for r in (folder / "days.jsonl").read_bytes().splitlines()]
    verify(
        len(rows) == DAYS and all(r["day"] == i + 1 and r["clock"] == clock[i, -1] for i, r in enumerate(rows)),
        "captured day clock",
    )
    return frames, dict(
        manifest=sha((folder / "run.json").read_bytes()),
        archive=info["boundary"],
        daily=info["daily"],
        slow=info["slow"],
        older_control=info["control"],
        older_frames=stage_meta["frames"],
        older_daily=stage_meta["daily"],
        source=info["scripts"],
        frames=DAYS * STEPS,
    )


def run(args):
    import os
    import sys

    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax
    from jax.experimental import checkify

    import jax_orchidee

    from . import compact_model as model
    from . import compact_package as package

    record = identity(args)
    verify(
        Path(jax_orchidee.__file__).resolve().parents[1] == Path.cwd().resolve()
        and "ORCJAX" in Path(sys.executable).parts,
        "local research checkout",
    )
    verify(proc.cpu_affinity() == [args.cpu] and args.cpu == 20, "trace CPU20")
    base = args.root / "outputs/research/monthly_coarse_graining"
    source = base / "compact_20261219"
    source_hashes = scripts(SOURCES)
    prep_start = perf_counter()
    (site, state, params, days, p, norm), origin, met_info = package.load(
        args.case, ident, record["physics"], learned=False
    )
    bundle = origin["bundle"]
    verify(
        p is None and norm is None and origin["mode"] == "control" and bundle["site_code"] == args.site,
        "trace control arguments",
    )
    case_record = json.loads((args.case / "case.json").read_bytes())
    exported = json.loads((args.case / "export.json").read_bytes())
    verify(exported["case"] == origin["case"] and exported["fields"] == 135, "initial export readback")
    verify(sha((args.case / "used_run.def").read_bytes()) == bundle["deck"], "case deck")
    native_origin = base / "roll_20261219/bundles" / (args.site + "-" + bundle["name"])
    verify(sha((native_origin / "manifest.json").read_bytes()) == case_record["native_manifest"], "case native origin")
    control_origin = base / "roll_20261219/bundles" / (args.site + "-control")
    control = json.loads((control_origin / "manifest.json").read_bytes())
    verify(
        control["mode"] == "control"
        and all(control[k] == bundle[k] for k in ("package", "physics", "site_code", "start", "config", "deck")),
        "control case inputs",
    )
    verify(
        sha((control_origin / "start.pkl").read_bytes()) == bundle["start"]["checkpoint_sha256"],
        "control native restart",
    )
    verify(met_info["years"][0]["forcing_sha256"] == bundle["start"]["forcing_sha256"], "met initial source")
    verify(scripts(met_info["source"].keys()) == met_info["source"], "met source scripts")
    forcing_path = args.root / f"data/forcing/cruncep_twodeg_{bundle['start']['year']}.nc"
    verify(Path(met_info["years"][0]["forcing_path"]).resolve() == forcing_path.resolve(), "met source path")
    with forcing_path.open("rb") as handle:
        verify(
            hashlib.file_digest(handle, "sha256").hexdigest() == bundle["start"]["forcing_sha256"], "met source SHA256"
        )
    days = jax.tree.map(lambda x: x[:DAYS], days)
    verify(proc.memory_info().peak_wset < 3 * 2**30, "trace preparation memory")
    preparation = perf_counter() - prep_start
    args_device = jax.block_until_ready(jax.device_put((site, state, params, days)))
    fn = jax.jit(checkify.checkify(lambda *x: model.integrate(*x, trace=True)))
    tick, work = perf_counter(), process_time()
    lowered = fn.lower(*args_device)
    lower_s = perf_counter() - tick
    compiled = lowered.compile()
    build = dict(
        lower_s=lower_s,
        compile_s=perf_counter() - tick - lower_s,
        cpu_s=process_time() - work,
        temp_bytes=compiled.memory_analysis().temp_size_in_bytes,
    )
    verify(proc.memory_info().peak_wset < 3 * 2**30, "trace compile memory")
    tick, work = perf_counter(), process_time()
    error, output = jax.block_until_ready(compiled(*args_device))
    timing = dict(wall_s=perf_counter() - tick, cpu_s=process_time() - work)
    error.throw()
    final, (daily, detail) = jax.device_get(output)
    days_host, site_host, state_host = jax.device_get((days, site, state))
    verify(int(final.clock) == bundle["start"]["initial_clock"] + DAYS * STEPS, "compact terminal clock")
    # Reference frames are first accessed here, after the complete carry is produced.
    frames, reference = capture(source / "frames-v2" / args.site, bundle, ident, args.root)
    np.testing.assert_array_equal(daily.clock, frames["istp"][:, -1])
    report, values = compare_trace(site_host, state_host, days_host, detail, frames)
    verify(proc.memory_info().peak_wset < 3 * 2**30, "trace complete memory")
    args.output.mkdir(parents=True, exist_ok=False)
    trace_path = args.output / "compact.npz"
    np.savez_compressed(trace_path, istp=frames["istp"], **values)
    report.update(
        **record,
        runtime=ident,
        scripts=source_hashes,
        input_case=origin,
        export_record=exported,
        export_scripts=case_record["source"],
        input_bundle=case_record["native_manifest"],
        input_control_manifest=sha((control_origin / "manifest.json").read_bytes()),
        input_deck=bundle["deck"],
        input_restart=bundle["start"]["checkpoint_sha256"],
        checks=case_record["checks"],
        met_manifest=origin["weather"],
        met_archive=met_info["forcing"],
        capture=reference,
        trace_sha256=sha(trace_path.read_bytes()),
        initial_clock=int(state_host.clock),
        final_clock=int(final.clock),
        tolerances=dict(atol=ATOL, rtol=RTOL, discrete="exact"),
        preparation_s=preparation,
        build=build,
        execution=timing,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        environment={
            k: os.getenv(k)
            for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS")
        },
        daily_obs=np.asarray(daily.obs).tolist(),
    )
    verify(scripts(SOURCES) == source_hashes, "source changed during audit")
    report["failures"] = [k for k, v in report["metrics"].items() if not v["passed"]]
    write(args.output / "report.json", report)
    print(
        args.site,
        len(report["metrics"]),
        "metrics",
        len(report["failures"]),
        "outside tolerance",
        report["failures"],
        "peak MiB",
        report["peak_mib"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "case", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", choices=("109", "359"), required=True)
    parser.add_argument("--cpu", type=int, default=20)
    run(parser.parse_args())
