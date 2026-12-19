"""Single active-column warm THERMOSOIL with scanned vertical recurrences.

The physical domain and two-slot boundary types are shared with compact_heat.
This implementation retains all 32 thermal levels, the source implicit
diffusion coefficients and the explicit-snow zero-depth surface connection.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from jax_orchidee.sechiba import thermosoil as th

from .compact_heat import (
    CompactHeatMoisture,
    CompactHeatResult,
    CompactHeatState,
    CompactHeatStatic,
    HeatMaterialProposal,
)


class WarmHeatFactors(NamedTuple):
    previous_moisture_weight: object
    current_moisture_weight: object
    porosity: object
    dry_capacity: object
    dry_conductivity: object
    saturated_conductivity: object


def prepare_factors(static: CompactHeatStatic) -> WarmHeatFactors:
    """Precompute geometry and source warm mineral/refSOC material factors.

    These depend on the fixed thermal grid, soil class and refSOC. Call once
    outside a long coupled scan and pass the returned factors to each step.
    """
    znt, zlt, dz5 = map(jnp.asarray, (static.znt, static.zlt, static.dz5))
    # HUMLEV has special interpolation at the second and last hydrology
    # nodes (thermosoil.f90:2308-2324); the middle eight use dz5.
    previous_weight = jnp.concatenate((
        ((znt[1] - zlt[0]) / znt[1])[None],
        1.0 - dz5[1:9],
        ((zlt[10] - zlt[9]) / (zlt[10] - znt[9]))[None],
    ))
    current_weight = jnp.concatenate((
        (zlt[0] / znt[1])[None],
        dz5[1:9],
        ((zlt[9] - znt[9]) / (zlt[10] - znt[9]))[None],
    ))

    organic, _ = th.thermosoil_soilc_tempdiff_fraction(refsoc=static.refsoc, nvm=1)
    organic = organic[..., 0]
    mineral = 1.0 - organic
    soil_class = jnp.asarray(static.njsc, dtype=jnp.int32) - 1
    saturation = jnp.asarray(th.SMCMAX_USDA)[soil_class]
    quartz = jnp.asarray(th.QZ_USDA)[soil_class]
    porosity = organic * 0.92 + mineral * saturation[:, None]
    dry_capacity = (
        organic * th.SO_CAPA_DRY_ORG + mineral * jnp.asarray(th.SO_CAPA_DRY_NS_USDA)[soil_class, None]
    ) * (1.0 - porosity)

    bulk_density = (1.0 - saturation) * 2700.0
    mineral_dry = (0.135 * bulk_density + 64.7) / (2700.0 - 0.947 * bulk_density)
    dry_conductivity = organic * th.COND_DRY_ORG + mineral * mineral_dry[:, None]
    other_mineral = jnp.where(quartz > 0.2, 2.0, 3.0)
    mineral_solid = jnp.asarray(th.THKQTZ, dtype=organic.dtype) ** quartz * other_mineral ** (1.0 - quartz)
    solid = organic * th.COND_SOLID_ORG + mineral * mineral_solid[:, None]
    # Unfrozen material has liquid fraction one on the positive-water arm.
    saturated_conductivity = solid ** (1.0 - porosity) * th.THKW ** porosity
    return WarmHeatFactors(
        previous_weight, current_weight, porosity, dry_capacity, dry_conductivity, saturated_conductivity
    )


def _thermal_water_profile(moisture, factors):
    mc = moisture.mc_layh
    interpolated = (
        mc[:, :-1] * factors.previous_moisture_weight + mc[:, 1:] * factors.current_moisture_weight
    )
    # HUMLEV extends the deepest HYDROL-node moisture into the remaining
    # 21 heat levels while retaining all their separate temperatures.
    return jnp.concatenate((mc[:, :1], interpolated, jnp.broadcast_to(mc[:, -1:], (mc.shape[0], 21))), axis=1)


def _warm_material(mc, factors):
    capacity = factors.dry_capacity + th.WATER_CAPA * mc
    ratio = mc / factors.porosity
    # Below the original 0.05 threshold the logarithmic arm is inactive.
    # Give its operand a finite value to preserve the inactive zero VJP.
    log_ratio = jnp.log10(jnp.where(ratio > 0.05, ratio, 1.0))
    kersten = jnp.where(ratio > 0.1, log_ratio + 1.0, jnp.where(ratio > 0.05, 0.7 * log_ratio + 1.0, 0.0))
    saturated = jnp.where(mc > th.MIN_SECHIBA, factors.saturated_conductivity, 0.0)
    conductivity = kersten * (saturated - factors.dry_conductivity) + factors.dry_conductivity
    return capacity, conductivity


def _advance_temperature(state, surface):
    first = state.cgrnd_snow[:, -1] + state.dgrnd_snow[:, -1] * surface

    def step(old, pair):
        c, d = pair
        new = c + d * old
        return new, new

    _, lower = jax.lax.scan(step, first, (state.cgrnd[..., 1].T, state.dgrnd[..., 1].T))
    return jnp.concatenate((first[:, None], lower.T), axis=1)


def _eliminate_soil(temperature, storage, interfaces):
    """Original bottom-up affine coefficients, one scalar pair per depth."""
    denominator = storage[:, -1] + interfaces[:, -1]
    last_c = (th.PHIGEOTH + storage[:, -1] * temperature[:, -1]) / denominator
    last_d = interfaces[:, -1] / denominator

    def step(old, row):
        c, d = old
        temp, amount, above, below = row
        inv = 1.0 / (amount + above + below * (1.0 - d))
        next_c = (temp * amount + below * c) * inv
        next_d = above * inv
        return (next_c, next_d), (next_c, next_d)

    levels = (temperature[:, 1:-1].T, storage[:, 1:-1].T, interfaces[:, :-1].T, interfaces[:, 1:].T)
    _, (c, d) = jax.lax.scan(step, (last_c, last_d), levels, reverse=True)
    return jnp.concatenate((c.T, last_c[:, None]), axis=1), jnp.concatenate((d.T, last_d[:, None]), axis=1)


def _snow_connection(top, c, d, storage, interface, static, snowrho, snowtemp, snowdz, pb):
    """Source explicit-snow connector; retain all three coefficients even at zero snow depth."""
    snow_capacity = snowrho * th.XCI
    snow_conductivity = (th.ZSNOWTHRMCOND1 + th.ZSNOWTHRMCOND2 * snowrho * snowrho) + jnp.maximum(
        0.0,
        (th.ZSNOWTHRMCOND_AVAP + th.ZSNOWTHRMCOND_BVAP / (snowtemp + th.ZSNOWTHRMCOND_CVAP))
        * (th.XP00 / (pb[:, None] * 100.0)),
    )
    depth = jnp.maximum(snowdz, th.PSNOWDZMIN)
    dz1_snow = 2.0 / (depth[:, 1:] + depth[:, :-1])
    lambda_snow = depth[:, 0] / 2.0 * dz1_snow[:, 0]
    snow_storage = snow_capacity * depth / static.dt_sechiba
    snow_interfaces = jnp.concatenate((
        dz1_snow * snow_conductivity[:, :-1],
        (snow_conductivity[:, -1] / (static.zlt[0] + depth[:, -1] / 2.0))[:, None],
    ), axis=1)

    denominator = storage + (1.0 - d) * interface + snow_interfaces[:, 2]
    c2 = (storage * top + interface * c) / denominator
    d2 = snow_interfaces[:, 2] / denominator
    denominator = snow_storage[:, 2] + (1.0 - d2) * snow_interfaces[:, 2] + snow_interfaces[:, 1]
    c1 = (snow_storage[:, 2] * snowtemp[:, 2] + snow_interfaces[:, 2] * c2) / denominator
    d1 = snow_interfaces[:, 1] / denominator
    inv = 1.0 / (snow_storage[:, 1] + snow_interfaces[:, 0] + snow_interfaces[:, 1] * (1.0 - d1))
    c0 = (snowtemp[:, 1] * snow_storage[:, 1] + snow_interfaces[:, 1] * c1) * inv
    d0 = snow_interfaces[:, 0] * inv
    return jnp.stack((c0, c1, c2), axis=1), jnp.stack((d0, d1, d2), axis=1), lambda_snow


def compact_heat_step(
    state: CompactHeatState,
    moisture: CompactHeatMoisture,
    temp_sol_new,
    pb,
    static: CompactHeatStatic,
    *,
    snowrho,
    snowtemp,
    snowdz,
    material_proposal: HeatMaterialProposal | None = None,
    factors: WarmHeatFactors | None = None,
) -> CompactHeatResult:
    """Advance one warm half-hour using live water and surface temperature.

    The original numeric input and output types are accepted. Optional
    precomputed ``factors`` avoid repeating fixed geometry and constitutive
    calculations. An explicit material proposal has the original active-column
    contract. Only the PFT14 column participates in the depth solve; its
    outputs are duplicated into the inactive bare shadow to retain the
    existing two-slot packet. Long-term humidity is updated for both slots.
    Compiled consumers must handle checkify errors before publishing state.
    """
    npts, ngrnd, slots = state.ptn.shape
    if (ngrnd, moisture.shumdiag_perma.shape[1], slots) != (32, 11, 2):
        raise ValueError("compact heat requires the paper 32/11-level, two-slot grid")
    checkify.check(jnp.all(static.veget_max == jnp.array([0.0, 1.0])), "PFT14 must be sole full-cover PFT")
    checkify.check(jnp.all(snowdz == 0.0), "compact heat requires zero snow depth")
    checkify.check(jnp.all(state.ptn > th.ZERO_CELSIUS + th.FR_DT / 2.0), "compact heat requires warm soil")
    checkify.check(jnp.asarray(static.dt_sechiba) == 1800.0, "compact heat requires 1800 s source step")
    if factors is None:
        factors = prepare_factors(static)

    temperature = _advance_temperature(state, temp_sol_new)
    checkify.check(jnp.all(temperature > th.ZERO_CELSIUS + th.FR_DT / 2.0), "new heat profile is outside warm branch")
    mc = _thermal_water_profile(moisture, factors)
    if material_proposal is None:
        capacity, conductivity = _warm_material(mc, factors)
    else:
        capacity, conductivity = map(jnp.asarray, material_proposal)
        if capacity.shape != (npts, ngrnd) or conductivity.shape != (npts, ngrnd):
            raise ValueError("material proposal must supply one complete warm column")
        checkify.check(jnp.all(jnp.isfinite(capacity) & (capacity > 0.0)), "invalid proposed heat capacity")
        checkify.check(jnp.all(jnp.isfinite(conductivity) & (conductivity > 0.0)), "invalid proposed thermal conductivity")

    dt = static.dt_sechiba
    storage = capacity * static.dlt[None, :] / dt
    interfaces = conductivity[:, :-1] * static.dz1[None, :]
    c, d = _eliminate_soil(temperature, storage, interfaces)
    surface_base = interfaces[:, 0] * (c[:, 0] + (d[:, 0] - 1.0) * temperature[:, 0])
    surface_capacity = dt * (storage[:, 0] + (1.0 - d[:, 0]) * interfaces[:, 0])
    lambda_thermal = static.znt[0] * static.dz1[0]
    surface_z1 = lambda_thermal * (1.0 - d[:, 0]) + 1.0
    soilcap = surface_capacity / surface_z1
    soilflx = surface_base + soilcap * (
        temperature[:, 0] * surface_z1 - lambda_thermal * c[:, 0] - temp_sol_new
    ) / dt
    c_snow, d_snow, lambda_snow = _snow_connection(
        temperature[:, 0], c[:, 0], d[:, 0], storage[:, 0], interfaces[:, 0], static,
        snowrho, snowtemp, snowdz, pb,
    )

    humidity = moisture.shumdiag_perma
    humidity = jnp.concatenate((humidity, jnp.broadcast_to(humidity[:, -1:], (npts, 21))), axis=1)[..., None]
    wet_tau = 30.0 * 86400.0
    wet_long = (humidity * dt + state.shum_ngrnd_permalong * (wet_tau - dt)) / wet_tau

    energy_delta = state.soilcap * (temp_sol_new - state.temp_sol_beg)
    # Original energy diagnostic uses the previous capacity, with PFT14
    # weight one. The current apparent capacity belongs to the next step.
    snow_like = state.pcapa_en[:, 0, 1] <= th.SN_CAPA
    surfheat = jnp.where(snow_like, 0.0, energy_delta)
    coldcont = jnp.where(snow_like, energy_delta, 0.0)

    def two_slots(value):
        return jnp.broadcast_to(value[..., None], (*value.shape, 2))

    ptn = two_slots(temperature)
    pcapa = two_slots(capacity)
    pkappa = two_slots(conductivity)
    new = CompactHeatState(
        ptn=ptn,
        cgrnd=two_slots(c),
        dgrnd=two_slots(d),
        cgrnd_snow=c_snow,
        dgrnd_snow=d_snow,
        lambda_snow=lambda_snow,
        pcapa_en=pcapa,
        temp_sol_beg=temp_sol_new,
        soilcap=soilcap,
        soilflx=soilflx,
        shum_ngrnd_permalong=wet_long,
        soilcap_pft=two_slots(soilcap),
        soilflx_pft=two_slots(soilflx),
        stempdiag=temperature[:, :11],
    )
    return CompactHeatResult(
        next_state=new,
        pcapa=pcapa,
        pkappa=pkappa,
        ptn_pftmean=temperature,
        pkappa_pftmean=conductivity,
        gtemp=temperature[:, 0],
        surfheat_incr=surfheat,
        coldcont_incr=coldcont,
        ptn_beg=ptn,
        mc_layt=mc,
    )
