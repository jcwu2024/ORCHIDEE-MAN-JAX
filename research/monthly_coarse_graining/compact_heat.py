"""Source-ordered warm, snow-free thermal recurrence with two PFT slots.

The bare-ground slot is retained because the original conductivity reads its
organic fraction and thermo diagnostics complete the bare-ground area. The
other slot is PFT14 with full cover. All numeric interfaces have a leading
landpoint axis and all temperatures are in Kelvin.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.sechiba import thermosoil as th


class CompactHeatState(NamedTuple):
    ptn: object
    cgrnd: object
    dgrnd: object
    cgrnd_snow: object
    dgrnd_snow: object
    lambda_snow: object
    pcapa_en: object
    temp_sol_beg: object
    soilcap: object
    soilflx: object
    shum_ngrnd_permalong: object
    soilcap_pft: object
    soilflx_pft: object
    stempdiag: object


class CompactHeatMoisture(NamedTuple):
    shumdiag_perma: object
    mc_layh: object
    mcl_layh: object
    tmc_layh: object
    mc_layh_pft: object
    mcl_layh_pft: object
    tmc_layh_pft: object


class CompactHeatStatic(NamedTuple):
    njsc: object
    refsoc: object
    veget_max: object
    dlt: object
    dz1: object
    zlt: object
    znt: object
    dz5: object
    dt_sechiba: object


class HeatMaterialProposal(NamedTuple):
    """Optional positive warm-column properties, axes (landpoint, 32 levels).

    ``pcapa`` is J m^-3 K^-1 and ``pkappa`` is W m^-1 K^-1. The last
    conductivity is retained for diagnostics; 31 interfaces enter diffusion.
    """

    pcapa: object
    pkappa: object


class CompactHeatResult(NamedTuple):
    next_state: CompactHeatState
    pcapa: object
    pkappa: object
    ptn_pftmean: object
    pkappa_pftmean: object
    gtemp: object
    surfheat_incr: object
    coldcont_incr: object
    ptn_beg: object
    mc_layt: object


def compact_heat_state_from_packet(packet):
    """Select the two retained slots once from a genuine delivery checkpoint."""
    therm = packet.fields_by_component["thermosoil_previous_step_state"]
    ener = packet.fields_by_component["enerbil_previous_step_state"]
    slow = packet.fields_by_component["slowproc_stomate_previous_step_state"]
    veg = np.asarray(slow["veget_max"])
    if veg.shape[1] != 14 or not np.all(veg[:, 13] == 1.0) or np.any(veg[:, :13] != 0.0):
        raise ValueError("compact heat requires full-cover PFT14 and no active other PFT")
    retained = jnp.array([0, 13])

    def select(name):
        return jnp.take(jnp.asarray(therm[name]), retained, axis=-1)

    return CompactHeatState(
        ptn=select("ptn"),
        cgrnd=select("cgrnd"),
        dgrnd=select("dgrnd"),
        cgrnd_snow=jnp.asarray(therm["cgrnd_snow"]),
        dgrnd_snow=jnp.asarray(therm["dgrnd_snow"]),
        lambda_snow=jnp.asarray(therm["lambda_snow"]),
        pcapa_en=select("pcapa_en"),
        temp_sol_beg=jnp.asarray(therm["temp_sol_beg"]),
        soilcap=jnp.asarray(therm["soilcap"]),
        soilflx=jnp.asarray(therm["soilflx"]),
        shum_ngrnd_permalong=select("shum_ngrnd_permalong"),
        soilcap_pft=jnp.take(jnp.asarray(ener["soilcap_pft"]), retained, axis=-1),
        soilflx_pft=jnp.take(jnp.asarray(ener["soilflx_pft"]), retained, axis=-1),
        stempdiag=jnp.asarray(therm["stempdiag"]),
    )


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
) -> CompactHeatResult:
    """Advance one 1800 s source step; use checkify before accepting state.

    Current HYDROL diagnostics enter HUMLEV/WLUPDATE; the *old* diffusion
    coefficients advance temperature against ENERBIL's current temperature.
    Material properties are then computed from the new thermal profile and
    actual water state. Returned coefficients and heat surface boundary are
    for the next ENERBIL step. Only the warm paper branch is admitted, with
    normal refSOC, no crop temperature, and long-wetness updates enabled.

    Snow state is still supplied on the explicit-snow source branch: its
    zero-depth connection is used even without snow. Use the source kernels
    under ``jax.jit(checkify.checkify(...))`` for compiled callers.
    """
    npts, ngrnd, slots = state.ptn.shape
    nslm = moisture.shumdiag_perma.shape[1]
    if (ngrnd, nslm, slots) != (32, 11, 2):
        raise ValueError("compact heat requires the paper 32/11-level, two-slot grid")
    checkify.check(jnp.all(static.veget_max == jnp.array([0.0, 1.0])), "PFT14 must be sole full-cover PFT")
    checkify.check(jnp.all(snowdz == 0.0), "compact heat requires zero snow depth")
    checkify.check(jnp.all(state.ptn > th.ZERO_CELSIUS + th.FR_DT / 2.0), "compact heat requires warm soil")
    checkify.check(jnp.asarray(static.dt_sechiba) == 1800.0, "compact heat requires 1800 s source step")

    # The production wrapper supplies no vegetation mask on this path and
    # evaluates all PFTs. Preserve this for both retained slots, including
    # the bare-ground shadow, so its source coefficients and adjoints remain
    # finite even though the area of that slot is zero.
    mask = jnp.ones((npts, 2), dtype=bool)
    lai_flag = jnp.zeros((2,), dtype=bool)
    zero = jnp.zeros((npts,), dtype=state.ptn.dtype)
    zero_nobio = zero[:, None]
    surface = jnp.asarray(temp_sol_new)

    humlev = th.thermosoil_humlev(
        **moisture._asdict(),
        znt=static.znt,
        zlt=static.zlt,
        dz5=static.dz5,
        veget_mask_2d=mask,
        satsoil=False,
    )
    wet_long = th.thermosoil_wlupdate(
        ptn=state.ptn,
        hsd=humlev.shum_ngrnd_perma,
        hsdlong=state.shum_ngrnd_permalong,
        veget_mask_2d=mask,
        dt_sechiba=static.dt_sechiba,
    ).hsdlong
    profile = th.thermosoil_profile_explicit_snow(
        ptn=state.ptn,
        cgrnd=state.cgrnd,
        dgrnd=state.dgrnd,
        cgrnd_snow=state.cgrnd_snow,
        dgrnd_snow=state.dgrnd_snow,
        temp_sol_new=surface,
        snowtemp=snowtemp,
        veget_max=static.veget_max,
        frac_snow_veg=zero,
        frac_snow_nobio=zero_nobio,
        totfrac_nobio=zero,
        veget_mask_2d=mask,
        nslm=nslm,
    )
    checkify.check(jnp.all(profile.ptn > th.ZERO_CELSIUS + th.FR_DT / 2.0), "new heat profile is outside warm branch")
    weights = th.thermosoil_veget_max_bg(static.veget_max)
    energy = th.thermosoil_energy_diagnostics(
        temp_sol_new=surface,
        temp_sol_beg=state.temp_sol_beg,
        soilcap=state.soilcap,
        pcapa_en=state.pcapa_en,
        veget_max=weights,
        ptn=profile.ptn,
        sn_capa=th.SN_CAPA,
    )

    if material_proposal is None:
        zx1, _ = th.thermosoil_soilc_tempdiff_fraction(refsoc=static.refsoc, nvm=2)
        props = th.thermosoil_getdiff_explicit(
            ptn=profile.ptn,
            njsc=static.njsc,
            veget_max=static.veget_max,
            shum_ngrnd_permalong=wet_long,
            mc_layt=humlev.mc_layt,
            tmc_layt_pft=humlev.tmc_layt_pft,
            snowrho=snowrho,
            snowtemp=snowtemp,
            pb=pb,
            dlt=static.dlt,
            zx1=zx1,
            ok_laidev=lai_flag,
            veget_mask_2d=mask,
            nslm=nslm,
        )
        pcapa, pkappa = props.pcapa, props.pkappa
        snow_cap, snow_cond = props.pcapa_snow, props.pkappa_snow
    else:
        # With one soil texture, common refSOC and no crop-specific/frozen
        # physics, warm soil material properties are identical across PFTs.
        # The candidate therefore only needs to supply the active column.
        cap, cond = map(jnp.asarray, material_proposal)
        if cap.shape != (npts, ngrnd) or cond.shape != (npts, ngrnd):
            raise ValueError("material proposal must supply one complete warm column")
        checkify.check(jnp.all(jnp.isfinite(cap) & (cap > 0.0)), "invalid proposed heat capacity")
        checkify.check(jnp.all(jnp.isfinite(cond) & (cond > 0.0)), "invalid proposed thermal conductivity")
        pcapa = jnp.broadcast_to(cap[..., None], profile.ptn.shape)
        pkappa = jnp.broadcast_to(cond[..., None], profile.ptn.shape)
        # Keep the source's explicit snow constitutive equations (getdiff
        # lines 2449–2453) independently of the proposed soil material.
        snow_cap = snowrho * th.XCI
        snow_cond = (th.ZSNOWTHRMCOND1 + th.ZSNOWTHRMCOND2 * snowrho**2) + jnp.maximum(
            0.0,
            (th.ZSNOWTHRMCOND_AVAP + th.ZSNOWTHRMCOND_BVAP / (snowtemp + th.ZSNOWTHRMCOND_CVAP))
            * (th.XP00 / (pb[:, None] * 100.0)),
        )

    final = th.thermosoil_final_state(
        ptn=profile.ptn, pkappa=pkappa, veget_max=static.veget_max, shum_ngrnd_permalong=wet_long
    )
    coef = th.thermosoil_coef_explicit_snow(
        ptn=profile.ptn,
        ptn_pftmean=final.ptn_pftmean,
        pcapa=pcapa,
        pkappa=pkappa,
        pcapa_snow=snow_cap,
        pkappa_snow=snow_cond,
        snowdz=snowdz,
        snowtemp=snowtemp,
        temp_sol_new=surface,
        temp_sol_new_pft=jnp.broadcast_to(surface[:, None], (npts, 2)),
        veget_max=weights,
        ok_laidev=lai_flag,
        dlt=static.dlt,
        dz1=static.dz1,
        zlt=static.zlt,
        dt_sechiba=static.dt_sechiba,
        lambda_thermal=static.znt[0] * static.dz1[0],
        frac_snow_veg=zero,
        frac_snow_nobio=zero_nobio,
        totfrac_nobio=zero,
        veget_mask_2d=mask,
    )
    new = CompactHeatState(
        ptn=profile.ptn,
        cgrnd=coef.soil.cgrnd,
        dgrnd=coef.soil.dgrnd,
        cgrnd_snow=coef.cgrnd_snow,
        dgrnd_snow=coef.dgrnd_snow,
        lambda_snow=coef.lambda_snow,
        pcapa_en=pcapa,
        temp_sol_beg=energy.temp_sol_beg,
        soilcap=coef.soilcap,
        soilflx=coef.soilflx,
        shum_ngrnd_permalong=wet_long,
        soilcap_pft=coef.soil.soilcap_pft,
        soilflx_pft=coef.soil.soilflx_pft,
        stempdiag=profile.stempdiag,
    )
    return CompactHeatResult(
        next_state=new,
        pcapa=pcapa,
        pkappa=pkappa,
        ptn_pftmean=final.ptn_pftmean,
        pkappa_pftmean=final.pkappa_pftmean,
        gtemp=final.gtemp,
        surfheat_incr=energy.surfheat_incr,
        coldcont_incr=energy.coldcont_incr,
        ptn_beg=energy.ptn_beg,
        mc_layt=humlev.mc_layt,
    )
