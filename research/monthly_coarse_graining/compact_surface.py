"""Warm paper-case CONDVEG boundary for bare ground and one active PFT14.

The boundary is produced after HYDROL with the current vegetation and driver
air. Its albedo and aerodynamic properties are consumed by the next step.
Shortwave is evaluated separately with the next step's downward irradiance.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver.init import parse_run_def_bool
from jax_orchidee.sechiba import condveg as cv
from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba.enerbil import driver_swnet_from_swdown_albedo


class CompactSurfaceState(NamedTuple):
    albedo: object
    emis: object
    z0m: object
    z0h: object
    roughheight: object
    roughheight_pft: object
    frac_snow_veg: object
    frac_snow_nobio: object


class CompactSurfaceStatic(NamedTuple):
    soilalb_bg: object
    leaf_albedo: object
    z0_bare: object
    min_wind: object
    height_displacement: object
    z0_ice: object


class CompactSurfaceResult(NamedTuple):
    next_state: CompactSurfaceState
    alb_bare: object
    alb_veget: object
    drysoil_frac: object


def build_static(packet, run_def_values) -> CompactSurfaceStatic:
    """Read the effective native warm-case settings and restart MODIS albedo."""
    values = run_def_values
    expected = dict(IMPOSE_AZE=False, ROUGH_DYN=True, ALB_BG_MODIS=True,
                    ALB_BARE_MODEL=False, OK_EXPLICITSNOW=True)
    for name, enabled in expected.items():
        if parse_run_def_bool(values[name]) != enabled:
            raise ValueError(f"unsupported compact surface branch: {name}")
    effective = cv.resolve_condveg_source_parameters(values, ok_sechiba=True)
    diffuco = packet.fields_by_component["diffuco_previous_step_state"]
    leaf_albedo = (float(values["ALB_LEAF_VIS__00014"]), float(values["ALB_LEAF_NIR__00014"]))
    return CompactSurfaceStatic(
        soilalb_bg=jnp.asarray(diffuco["soilalbedo_bg"]),
        leaf_albedo=jnp.asarray(leaf_albedo),
        z0_bare=float(values.get("Z0_BARE", cv.Z0_BARE)),
        min_wind=effective.min_wind,
        height_displacement=effective.height_displacement,
        z0_ice=effective.z0_ice,
    )


def compact_surface_state_from_packet(packet) -> CompactSurfaceState:
    """Admit the source's initialized albedo and roughness at a run boundary."""
    fields = packet.fields_by_component
    diffuco = fields["diffuco_previous_step_state"]
    driver = fields["driver_previous_step_state"]
    enerbil = fields["enerbil_previous_step_state"]
    veg = np.asarray(fields["slowproc_stomate_previous_step_state"]["veget_max"])
    if veg.shape[1] != 14 or not np.all(veg[:, 13] == 1.0) or np.any(veg[:, :13] != 0.0):
        raise ValueError("compact surface requires full-cover PFT14")
    if np.any(np.asarray(diffuco["frac_snow_veg"]) != 0.0) or np.any(np.asarray(diffuco["frac_snow_nobio"]) != 0.0):
        raise ValueError("compact surface requires a snow-free initial state")
    if not np.array_equal(np.asarray(enerbil["albedo"]), np.asarray(driver["albedo"])):
        raise ValueError("source ENERBIL and driver albedos disagree")
    rough_pft = jnp.take(jnp.asarray(diffuco["roughheight_pft"]), jnp.array([0, 13]), axis=1)
    return CompactSurfaceState(
        albedo=jnp.asarray(driver["albedo"]),
        emis=cv.condveg_main_emissivity(veg.shape[0], emis_scal=1.0),
        z0m=jnp.asarray(diffuco["z0m"]),
        z0h=jnp.asarray(diffuco["z0h"]),
        roughheight=jnp.asarray(diffuco["roughheight"]),
        # Source leaves PFT1 roughheight unassigned. The compact inactive
        # bare slot receives a finite placeholder and is never a consumer.
        roughheight_pft=rough_pft.at[:, 0].set(0.0),
        frac_snow_veg=jnp.asarray(diffuco["frac_snow_veg"]),
        frac_snow_nobio=jnp.asarray(diffuco["frac_snow_nobio"]),
    )


def surface_swnet(state: CompactSurfaceState, swdown):
    """Driver current SWnet from the retained surface and current forcing."""
    return driver_swnet_from_swdown_albedo(swdown=swdown, albedo=state.albedo)


def litter_drysoil_frac(litter, dz_mm, *, njsc=2):
    """HYDROL's reported drysoil diagnostic for the sole mineral soil tile.

    ``litter`` is the actual top-four-layer integrated water in mm from the
    compact hydrology. Both albedo thresholds use the same native stencil.
    The diagnostic is available for source parity even though MODIS albedo
    does not use it in this configuration.
    """
    litter = jnp.asarray(litter)
    dz_mm = jnp.asarray(dz_mm)
    point = jnp.asarray(njsc, dtype=jnp.int32) - 1
    awet = jnp.asarray(hy.USDA_MC_AWET)[point]
    adry = jnp.asarray(hy.USDA_MC_ADRY)[point]
    wet = hy._hydrol_top_partial_moisture(jnp.full_like(dz_mm, awet), dz_mm, 4)[0]
    dry = hy._hydrol_top_partial_moisture(jnp.full_like(dz_mm, adry), dz_mm, 4)[0]
    return jnp.where(wet > dry, 1.0 + jnp.clip((dry - litter) / (wet - dry), -1.0, 0.0), 0.0)


def compact_surface_step(
    veget,
    veget_max,
    lai,
    height,
    zlev,
    temp_air,
    pb,
    u,
    v,
    static: CompactSurfaceStatic,
    *,
    snowdz,
    drysoil_frac=None,
) -> CompactSurfaceResult:
    """Update surface leaves using current driver air and vegetation.

    All PFT fields are (B, 2) in bare, PFT14 order. Driver temperature is K,
    pressure hPa, measurement level and height m, wind m/s. The paper
    explicit-snow zero-depth branch and full-cover PFT14 imply zero snow and
    non-biological fractions. HYDROL's drysoil diagnostic is returned when
    supplied; the active MODIS albedo branch does not use it in the update.
    Compiled callers functionalize the input checks with checkify.
    """
    veget = jnp.asarray(veget)
    veget_max = jnp.asarray(veget_max)
    lai = jnp.asarray(lai)
    height = jnp.asarray(height)
    if veget.ndim != 2 or veget.shape[1] != 2:
        raise ValueError("surface requires (landpoint, [bare, PFT14]) inputs")
    if veget.shape != veget_max.shape or veget.shape != lai.shape or veget.shape != height.shape:
        raise ValueError("the surface vegetation fields must share two-slot shape")
    checkify.check(jnp.all(veget_max == jnp.array([0.0, 1.0])), "PFT14 must be the sole full-cover PFT")
    checkify.check(jnp.all(snowdz == 0.0), "compact surface requires zero snow depth")
    npts = veget.shape[0]
    zero = jnp.zeros((npts,), dtype=veget.dtype)
    zero_nobio = zero[:, None]

    # condveg_frac_snow is exactly zero with no snow and no non-biological
    # area. The active source dynamic-roughness kernel is unchanged.
    rough = cv.condveg_z0cdrag_dyn(
        veget=veget,
        veget_max=veget_max,
        frac_nobio=zero_nobio,
        totfrac_nobio=zero,
        zlev=zlev,
        height=height,
        temp_air=temp_air,
        pb=pb,
        u=u,
        v=v,
        lai=lai,
        frac_snow_veg=zero,
        z0_bare=static.z0_bare,
        min_wind=static.min_wind,
        height_displacement=static.height_displacement,
        z0_ice=static.z0_ice,
    )

    # condveg_albedo:694–720, with the background MODIS map, one vegetation
    # cover and no snow or nobio contributions to the final albedo.
    tot_bare_soil = veget_max[:, 0] + (veget_max[:, 1] - veget[:, 1])
    alb_bare = jnp.asarray(static.soilalb_bg)
    alb_veget = veget[:, 1, None] * jnp.asarray(static.leaf_albedo)[None, :]
    albedo = tot_bare_soil[:, None] * alb_bare + alb_veget
    state = CompactSurfaceState(
        albedo=albedo,
        emis=cv.condveg_main_emissivity(npts, emis_scal=1.0),
        z0m=rough.z0m,
        z0h=rough.z0h,
        roughheight=rough.roughheight,
        roughheight_pft=rough.roughheight_pft.at[:, 0].set(0.0),
        frac_snow_veg=zero,
        frac_snow_nobio=zero_nobio,
    )
    diagnostic = None if drysoil_frac is None else jnp.asarray(drysoil_frac)
    return CompactSurfaceResult(state, alb_bare, alb_veget, diagnostic)
