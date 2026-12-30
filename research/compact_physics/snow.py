"""Paper explicit snow, single fully occupied PFT14, no ice sheet or flood.

Bind the complete kernels in SECHIBA order. ENERBIL reads the previous
snow, HYDROL writes the new three layers, CONDVEG and THERMOSOIL read them
in this interval. Only numeric state can enter a compiled scan or restart.
"""

from types import SimpleNamespace
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver.init import parse_run_def_float, parse_run_def_indexed_selection
from jax_orchidee.sechiba import condveg as cv
from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import enerbil as en
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th
from research.monthly_coarse_graining import compact_energy as energy
from research.monthly_coarse_graining import compact_surface as cs
from research.monthly_coarse_graining.delivery_capture import verify

LAYERS = ("snowdz", "snowrho", "snowtemp")


class Pack(NamedTuple):
    snow: object
    snowdz: object
    snowrho: object
    snowtemp: object
    snowheat: object
    snowgrain: object
    snow_age: object
    snow_nobio: object
    snow_nobio_age: object
    snowliq: object
    subsnownobio: object
    grndflux: object
    snowmelt: object
    soilflxresid: object
    temp_sol_add: object
    # Derived grid diagnostic used by the following HYDROL split, distinct
    # from the tile surface charge in column.fast.soil.ae.
    ae_ns: object
    # THERMOSOIL 654–657 initializes the snow/soil boundary to zero, not
    # the initial PTN. Only after the first step does line 1024 apply.
    gtemp: object


def optics(values):
    """Use the actual indexed values. Reject fixed snow albedo in this binding."""
    verify(float(values["CONDVEG_SNOWA"]) == 1.0e20 and float(values["MIN_WIND"]) == 0.1, "snow controls")
    names = ("ALB_LEAF_VIS", "ALB_LEAF_NIR", "SNOWA_AGED_VIS", "SNOWA_AGED_NIR", "SNOWA_DEC_VIS", "SNOWA_DEC_NIR")
    bands = {k.lower(): parse_run_def_indexed_selection(values, k, (1, 14)) for k in names}
    bands["alb_ice"] = np.array([parse_run_def_float(values, f"ALB_ICE__{k:05d}") for k in (1, 2)])
    verify(all(np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all() for v in bands.values()), "albedo")
    bands["tcst_snowa"] = parse_run_def_float(values, "TCST_SNOWA")
    cri = cv.resolve_condveg_snowcri_alb(values, ok_sechiba=True)
    verify(bands["tcst_snowa"] > 0 and cri > 0, "snow age or threshold")
    return dict(albedo=bands, cri=cri)


def origin(site, column):
    """explicitsnow_initialize 73–86. No synthetic restart from a zero depth."""
    state = hy.explicitsnow_initialize_zero_state(kjpindex=1)
    for name in LAYERS:
        np.testing.assert_array_equal(site.snow[name], getattr(state, name))
    verify("optics" in site.snow and float(column.fast.soil.ae) == 0.0, "missing snow inputs or nonempty origin")
    zero = jnp.zeros_like(state.snow)
    return Pack(
        **{k: getattr(state, k) for k in Pack._fields if hasattr(state, k)},
        snowliq=jnp.zeros_like(state.snowdz),
        subsnownobio=jnp.zeros_like(state.snow_nobio),
        grndflux=zero,
        snowmelt=zero,
        soilflxresid=zero,
        temp_sol_add=zero,
        ae_ns=zero,
        gtemp=zero,
    )


def consistent(pack, surface):
    """PFT14 has no non-biological area, but the source still has a nobio slot."""
    fractions = cv.condveg_frac_snow(
        snow=pack.snow, snow_nobio=pack.snow_nobio, snowrho=pack.snowrho, snowdz=pack.snowdz, ok_explicitsnow=True
    )
    return (
        jnp.all(jnp.isfinite(jnp.concatenate([jnp.ravel(v) for v in pack])))
        & jnp.all((pack.snowdz >= 0) & (pack.snowrho > 0) & (pack.snowtemp > 0) & (pack.snowliq >= 0))
        & jnp.all((pack.snow_age >= 0) & (pack.snow >= 0) & (pack.snow_nobio == 0) & (pack.subsnownobio == 0))
        & jnp.all(jnp.abs(jnp.sum(pack.snowdz * pack.snowrho, axis=1) - pack.snow) < 1e-8)
        & jnp.all(jnp.abs(fractions.frac_snow_veg - surface.frac_snow_veg) < 1e-12)
        & jnp.all(surface.frac_snow_nobio == 0)
    )


def exchange(site, old, air, aero, x, pack):
    """DIFFUCO_SNOW 1216–1274 and DIFFUCO_COMB 3135–3149.

    ROUGH_DYN makes the static snow factor inactive. The only input
    dependence of COMB on snow beta is the unsaturated vbeta1 write.
    Retain its own saturated dew/frost switch, including the equality case.
    """
    s, t = old.surface, old.thermal
    winds = {k: getattr(aero, k)[None] for k in ("u", "v", "q_cdrag", "rau")}
    zero = jnp.zeros_like(pack.snow)
    b1 = df.diffuco_snow_beta_explicit(
        qair=air.qair[None],
        qsatt=x.qsatt_surface[None],
        **winds,
        snow=pack.snow,
        frac_nobio=zero[:, None],
        totfrac_nobio=zero,
        snow_nobio=pack.snow_nobio,
        frac_snow_veg=s.frac_snow_veg,
        frac_snow_nobio=s.frac_snow_nobio,
        dt_sechiba=1800.0,
    )
    x = x._replace(vbeta1=jnp.where(x.qsatt_surface < air.qair, x.vbeta1, b1.vbeta1[0]))
    short = cs.surface_swnet(s, air.swdown[None])
    e = energy.step(
        energy.EnergyInputs(
            temp_sol=old.ground_temperature,
            lwdown=air.lwdown,
            swnet=short[0],
            pb=air.pb,
            emis=s.emis[0],
            qair=air.qair,
            **energy.driver_air(air.temp_air, air.zlev, air.qair),
            soilflx=t.soilflx[0],
            soilcap=t.soilcap[0],
            veget_max=site.heat.veget_max[0, 1],
            **{k: v[0] for k, v in winds.items()},
            **{k: getattr(x, k) for k in energy.EnergyInputs._fields if k.startswith(("vbeta", "valpha"))},
        )
    )
    flux = SimpleNamespace(**{k: getattr(e, k)[None] for k in ("netrad", "fluxsens", "fluxlat")})
    # enerbil_flux 1554–1588. This pgflux inout is assigned unconditionally
    # on the explicit branch. Air quantities are the implicit-solve outputs.
    heat = en.enerbil_flux_explicit_snow_diagnostics(
        flux=flux,
        emis=s.emis,
        temp_sol=old.ground_temperature[None],
        temp_sol_new=e.temp_sol[None],
        lwdown=air.lwdown[None],
        swnet=short,
        **winds,
        **{k: getattr(x, k)[None] for k in ("vbeta", "valpha", "vbeta1", "vbeta5")},
        **{k: getattr(e, k)[None] for k in ("qair", "epot_air", "qsol_sat_new")},
        pb=air.pb[None],
        precip_rain=air.precip_rain[None],
        snowdz=pack.snowdz,
        temp_air=air.temp_air[None],
        pgflux=zero,
        soilcap=t.soilcap,
        dt_sechiba=1800.0,
    )
    checkify.check(
        jnp.isfinite(air.temp_air)
        & (air.temp_air > 0)
        & (e.flood == 0)
        & jnp.isfinite(e.temp_sol)
        & (e.temp_sol > 0)
        & jnp.isfinite(e.snow),
        "invalid snow or flood exchange",
    )
    return x, e, heat


def evolve(old, air, aero, e, heat, pack, snowfall, *, water_audit=None):
    """HYDROL_MAIN 1182–1196. Keep throughfall rain and explicit melt separate."""
    t = old.thermal
    zero = jnp.zeros_like(pack.snow)
    step = hy.hydrol_explicit_snow_step(
        precip_rain=air.precip_rain[None],
        precip_snow=snowfall[None],
        temp_air=air.temp_air[None],
        pb=air.pb[None],
        u=aero.u[None],
        v=aero.v[None],
        temp_sol_new=e.temp_sol[None],
        soilcap=t.soilcap,
        pgflux=heat.pgflux,
        frac_nobio=zero[:, None],
        totfrac_nobio=zero,
        gtemp=pack.gtemp,
        lambda_snow=t.lambda_snow,
        cgrnd_snow=t.cgrnd_snow,
        dgrnd_snow=t.dgrnd_snow,
        vevapsno=e.snow[None],
        temp_sol_add=heat.temp_sol_add,
        **{k: getattr(pack, k) for k in Pack._fields if k not in ("temp_sol_add", "ae_ns", "gtemp")},
    )
    new = Pack(
        **{k: getattr(step.snow_state, k) for k in Pack._fields if hasattr(step.snow_state, k)},
        **{k: getattr(step, k) for k in ("snowliq", "subsnownobio", "grndflux", "snowmelt", "temp_sol_add")},
        soilflxresid=pack.soilflxresid,
        ae_ns=pack.ae_ns,
        gtemp=pack.gtemp,
    )
    delta = new.snow - pack.snow + step.snow_state.tot_melt + step.vevapsno - snowfall
    partition = e.snow - step.vevapsno - step.subsinksoil
    from .source_water.contract import residual

    checkify.check(
        jnp.all(residual(delta, water_audit) & (jnp.abs(partition) < 1e-8) & (snowfall >= 0)),
        "snow water or depletion",
    )
    return new, step, delta[0]


def surface(site, plant, air, aero, pack):
    """CONDVEG_MAIN 399–421. Compute the snow fractions before both consumers."""
    optics = site.snow["optics"]
    static = site.surface
    zero = jnp.zeros_like(pack.snow)
    snow = dict(snow=pack.snow, snow_nobio=pack.snow_nobio)
    cover = cv.condveg_frac_snow(
        **snow, snowrho=pack.snowrho, snowdz=pack.snowdz, ok_explicitsnow=True, snowcri_alb=optics["cri"]
    )

    def pft(v):
        return jnp.stack((jnp.zeros_like(v), v))[None]

    land = dict(
        veget=pft(plant.veget),
        veget_max=site.heat.veget_max,
        frac_nobio=zero[:, None],
        totfrac_nobio=zero,
        frac_snow_veg=cover.frac_snow_veg,
    )
    rough = cv.condveg_z0cdrag_dyn(
        **land,
        zlev=air.zlev[None],
        height=pft(plant.height),
        temp_air=air.temp_air[None],
        pb=air.pb[None],
        u=aero.u[None],
        v=aero.v[None],
        lai=pft(plant.lai),
        z0_bare=static.z0_bare,
        min_wind=static.min_wind,
        height_displacement=static.height_displacement,
        z0_ice=static.z0_ice,
    )
    albedo = cv.condveg_albedo_explicit(
        **land,
        **snow,
        snow_age=pack.snow_age,
        snow_nobio_age=pack.snow_nobio_age,
        tot_bare_soil=1.0 - plant.veget[None],
        frac_snow_nobio=cover.frac_snow_nobio,
        # The checked MODIS branch does not read drysoil_frac.
        drysoil_frac=zero,
        alb_bg_modis=True,
        soilalb_bg=static.soilalb_bg,
        **optics["albedo"],
    )
    return cs.CompactSurfaceState(
        albedo.albedo,
        cv.condveg_main_emissivity(1, emis_scal=1.0),
        rough.z0m,
        rough.z0h,
        rough.roughheight,
        rough.roughheight_pft.at[:, 0].set(0.0),
        cover.frac_snow_veg,
        cover.frac_snow_nobio,
    )


def skin(temperature, pack):
    return th.thermosoil_explicit_snow_surface_clamp(temp_sol_new=temperature[None], snowdz=pack.snowdz)[0]
