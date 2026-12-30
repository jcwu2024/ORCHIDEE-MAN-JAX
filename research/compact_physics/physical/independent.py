"""One PFT14 physical API. No population, reference trajectory or release table.

Use a freshly prepared 1961 paper driver context and source-timed numeric
forcing. The identifier, if supplied to simulate, is output metadata only.
No daily state or learned data are used to construct a column.
"""

from pathlib import Path

import jax
import numpy as np

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.driver.init import parse_run_def_bool, parse_run_def_float
from research.monthly_coarse_graining import (
    bridge_cold_column,
    compact_driver,
    multisoil_cache,
    multisoil_input,
    multisoil_physical,
    multisoil_physics,
    native_return,
)
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import snow, transition
from ..global_validation.drivers import arrays_sha
from ..renewal import records
from ..source_water import contract
from ..winter.forcing import unpack
from . import core
from .core import simulate as simulate

# The qualified classes are a property of the material, never of an identifier.
TEXTURES = (1, 2, 3, 4, 5, 7)
WEATHER = (*compact_driver.Atmosphere._fields, "precip_snow")
STATIC = {"salinity": (1,), "tide_height": (1, 584)}
PARAMETERS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")

# Some settings can be changed without changing the cold arrays. In particular,
# activity.update calls altcalc_doc(newaltcalc=False) and the salt/tide inputs
# are consumed even if the prepared context already contains static fields.
# Reject unsupported requests explicitly, before the numerical column exists.
REQUIRED_SWITCHES = dict(
    STOMATE_OK_STOMATE=True,
    READ_TIDE=True,
    READ_SALINITY=True,
    CANOPY_MULTILAYER=False,
    newaltcalc=False,
    SPINUP_ANALYTIC=False,
    CH4_CALCUL=False,
)
DIMENSIONS = dict(NVM=14, ITIMETIDE=584, NLAI=20, DT_SECHIBA=1800, DT_STOMATE=86400)


def validate_path(values):
    """Check branch choices that are fixed by the paper PFT14 implementation.

    slowproc_init 2498–2534, diffuco_main 446–584, altcalc_DOC 2471–2576,
    control.f90 288,371. The original 1961 materialization omits NLEAFAGES.
    """
    for key, want in REQUIRED_SWITCHES.items():
        verify(key in values and parse_run_def_bool(values[key]) == want, "unsupported " + key)
    for key, want in DIMENSIONS.items():
        verify(key in values and parse_run_def_float(values, key) == want, "unsupported " + key)
    if "NLEAFAGES" in values:
        verify(parse_run_def_float(values, "NLEAFAGES") == 4, "unsupported NLEAFAGES")
    return dict(REQUIRED_SWITCHES, **DIMENSIONS, NLEAFAGES=4)


def validate_forcing(data):
    verify(set(data) == set(WEATHER) | set(STATIC) | {"istp", "new_year"}, "missing or extra weather field")
    n = len(data["new_year"])
    verify(n % 365 == 0 and 365 <= n <= 18250, "need 1-50 complete noleap years")
    for tag, shape in STATIC.items():
        x = np.asarray(data[tag])
        verify(x.shape == shape and x.dtype == np.float64 and np.isfinite(x).all(), "invalid " + tag)
    for tag in WEATHER:
        x = np.asarray(data[tag])
        verify(x.shape == (n, 48) and x.dtype == np.float64 and np.isfinite(x).all(), "invalid " + tag)
    clock = np.asarray(data["istp"])
    years = np.asarray(data["new_year"])
    verify(clock.dtype.kind in "iu" and years.dtype.kind == "b", "clock types")
    np.testing.assert_array_equal(clock, np.arange(1, 48 * n + 1).reshape(n, 48))
    np.testing.assert_array_equal(years, np.arange(n) % 365 == 0)
    for i in range(0, n, 365):
        co2 = data["ccanopy"][i : i + 365]
        verify(co2[0, 0] > 0 and np.all(co2 == co2[0, 0]), "annual CO2")
    return n // 365


def prepare(context, forcing):
    """Return the four numeric/binding arguments to core.simulate, with no station ID.

    11 air variables and precip_snow are shaped [365*years,48] f64.
    Rain and snow are *accumulations* per 1800 s in kg m-2. Wind is the
    source driver input before the scalar-height transformation. Salinity
    and the 584 tide heights are immutable. See METHOD.md for the contract.
    """
    verify(jax.config.jax_enable_x64 and not jax.config.jax_disable_jit, "x64 JIT required")
    years = validate_forcing(forcing)
    path = Path(context.run_def_path)
    deck = path.read_bytes()
    flags = transition.check_deck(deck)
    controls = multisoil_physics.audit_deck(deck)
    contract.switches(deck)
    verify(driver.parse_run_def(path) == context.run_def_values, "context changed after reading deck")
    validate_path(context.run_def_values)
    ctx = driver._paper_native_initialization_context(context, year=1961)
    v = ctx.run_def_values
    verify(
        not ctx.first_step_bundle.missing_static_fields
        and ctx.first_step_bundle.domain.nbindex == 1
        and not ctx.hydrol_ok_pc
        and not ctx.diffuco_pft14_static_kwargs["ldq_cdrag_from_gcm"]
        and ctx.watchout_initialize_main_tstep is None,
        "unsupported static or forcing mode",
    )
    clock = driver._source_clock_setup(ctx)
    binding = clock.runtime.binding
    verify(
        clock.forcing_year == 1961 and binding.date0 == 715765 and binding.calendar == "noleap" and binding.dt == 1800,
        "paper clock required",
    )
    params = [float(v[k + "__00014"]) for k in PARAMETERS]
    arjv = float(v["ARJV__00014"])
    actual = native_return.effective(ctx, params, arjv)
    initial, payload = bridge_cold_column.initialize(ctx, dict(parameter_readback=params), admitted_textures=TEXTURES)
    for k in STATIC:
        np.testing.assert_array_equal(forcing[k], np.asarray(getattr(payload, k)))
    raw = driver._paper_1961_step_bundle_from_context(ctx, year=1961, tstep=0)
    for k in WEATHER:
        x = getattr(raw.forcing if k in ("u", "v") else payload, k)
        np.testing.assert_array_equal(forcing[k][0, 0], np.asarray(x).item(), err_msg="first " + k)
    flat = pkg.flatten(initial)
    verify(len(flat) == 136, "cold state layout")
    start = pkg.rebuild(flat)
    site = start["site"]
    code = int(site.heat.njsc[0])
    mat = multisoil_input.materials(ctx, code)
    multisoil_cache.check_properties(start, mat)
    multisoil_physical.check_texture(site, code)
    opt = snow.optics(v)
    start["site"] = site._replace(snow=dict(site.snow, optics=opt))
    days = unpack(forcing, binding)
    inputs = dict(
        deck=sha(deck),
        date0=float(binding.date0),
        flags=flags,
        controls=controls,
        parameters=params,
        arjv=arjv,
        effective=actual,
        executed=dict(actual),
        njsc=code,
        materials=mat,
        seed_gC=float(start["seed"][:12].sum()),
        initial=arrays_sha(flat),
        tide=arrays_sha({"tide": site.tide}),
        salinity=float(np.asarray(payload.salinity).item()),
        znh_m=(np.asarray(site.water.zz) / 1000).tolist(),
        dz_mm=np.asarray(site.water.dz).tolist(),
        forcing_indices=np.asarray(ctx.first_step_bundle.domain.forcing_indices_zero_based).tolist(),
        weather=[
            dict(
                year=1961 + i,
                co2=float(forcing["ccanopy"][365 * i, 0]),
                half=arrays_sha({k: a if k in STATIC else a[365 * i : 365 * i + 365] for k, a in forcing.items()}),
            )
            for i in range(years)
        ],
        days_digest=records.tree_signature(pkg.flatten(days)),
    )
    core.binding(start, deck, inputs)
    core.weather(days)
    return start, days, deck, inputs
