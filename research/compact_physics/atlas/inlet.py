"""Read the real HYDROL solve at its call boundary. Never return a replacement state."""

from typing import NamedTuple
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as d
from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining.delivery_capture import SLOW, verify


def warm(x):
    """Independent dry-step interventions exclude every entering and exiting phase transition."""
    verify(
        all(np.min(x[k]) > 274.15 for k in ("thermal_ptn", "temperature", "bare_temperature"))
        and not x["snow"].any()
        and not x["frozen"].any(),
        "warm phase only",
    )
    if "thermal_ice" in x:
        np.testing.assert_array_equal(x["thermal_ice"], 0.0)


class Canopy(NamedTuple):
    """Only the live daily fields actually read by phase_scan.interval."""

    lai: object
    veget: object
    height: object
    vcmax: object
    temp_growth: object


def entry(fast, liquid, plant, inundation):
    water = fast.soil
    return dict(
        old_mc=water.soil.mc,
        old_liquid=liquid,
        old_roots=water.soil.roots,
        old_us=water.soil.us,
        old_store=water.store,
        old_limit=water.limit,
        old_ae=water.ae,
        old_ground=fast.ground_temperature,
        old_rstruct=fast.rstruct,
        old_inundation=inundation,
        **{"thermal_" + k: v for k, v in fast.thermal._asdict().items()},
        **{"surface_" + k: v for k, v in fast.surface._asdict().items()},
        **{"plant_" + k: getattr(plant, k) for k in Canopy._fields},
    )


def solution(tile):
    s = tile.solve
    return dict(
        rhs=s.rhs[0],
        tri=s.mcl_after_tridiag[0],
        changed_mc=s.mc_after_mcl_update[0],
        pre_under=(s.forced_water_table.mc if s.forced_water_table is not None else s.over_mcs_routing.mc)[0],
        excess=s.under_mcr.excess_top[0],
        under=s.under_mcr.is_under_mcr[0],
        tile_ae=tile.surface.ae_ns[0],
        bottom=s.dr_ns_final[0],
        runoff=s.ru_ns_final[0],
    )


def native(row, c, **kw):
    """In-scope tap of orchestration._runtime_next_state_from_components.

    Mirror compact_heat:81-109 and compact_surface:68-93. The source leaves
    inactive PFT1 roughheight undefined. The standard projection retains its
    zero placeholder. No observation can feed back into the calling scan.
    """

    def part(k):
        return d._previous_state_component_fields(kw["previous_state"], k + "_previous_step_state")

    t, e, h, dif, drv = map(part, ("thermosoil", "enerbil", "hydrol", "diffuco", "driver"))
    plant = d._previous_state_component_fields(kw["previous_state"], SLOW)
    veg = Canopy(
        plant["lai"][0, 13], plant["veget"][0, 13], dif["height"][0, 13], c.assim_param[0, 13, 0], c.temp_growth[0]
    )

    def retained(v):
        return jnp.take(v, jnp.array([0, 13]), axis=-1)

    heat = {}
    for k in cp.t.CompactHeatState._fields:
        if k in ("soilcap_pft", "soilflx_pft"):
            heat[k] = retained(e[k])
        elif k in ("ptn", "cgrnd", "dgrnd", "pcapa_en", "shum_ngrnd_permalong"):
            heat[k] = retained(t[k])
        else:
            heat[k] = t[k]
    surf = cp.s.CompactSurfaceState(
        drv["albedo"],
        cp.s.cv.condveg_main_emissivity(1, emis_scal=1.0),
        dif["z0m"],
        dif["z0h"],
        dif["roughheight"],
        retained(dif["roughheight_pft"]).at[:, 0].set(0.0),
        dif["frac_snow_veg"],
        dif["frac_snow_nobio"],
    )
    soil = cp.Soil(h["mc"][0, :, 3], h["nroot"][0, 13], h["us"][0, 13, 3])
    water = cp.w.WaterState(soil, dif["qsintveg"][0, 13], dif["evap_bare_lim"][0], h["ae_ns"][0, 3])
    fast = cp.Fast(
        water,
        cp.t.CompactHeatState(**heat),
        surf,
        dif["temp_sol"][0],
        dif["qsurf"][0],
        dif["rstruct"][0, 13],
        dif["humrel"][0, 13],
    )
    row.update(entry(fast, h["mcl"][0, :, 3], veg, c.control_inudate[0]))
    closure = kw["hydrol_module"]
    split = closure.module.split
    tile = closure.module.soil.tile_results[3]
    x = closure.module_inputs
    layer = closure.diagnostics.layer_by_tile[3]
    row.update(solution(tile))
    row.update(
        rain=x["precip_rain"][0],
        bare=x["vevapnu"][0],
        wet=x["vevapwet"][0, 13],
        transpir=x["transpir"][0, 13],
        potential=x["evapot"][0],
        penman=x["evapot_corr"][0],
        sink=split.rootsink[0, :, 3],
        ground=split.precisol_ns[0, 3],
        salt=jnp.asarray(c.control_salinity).reshape(()),
        tree_height=c.height[0, 13],
        cover=plant["veget_max"][0, 13],
        capacity=c.qsintmax[0, 13],
        weight=closure.module.vegupd.frac_bare_ns[0, 3],
        force_change=tile.solve.forced_water_table.dmc[0],
        input_root=closure.diagnostic_inputs["nroot"][0, 13],
        before_active=closure.diagnostics.stress_by_tile[2].nroot[0, 13],
        after_active=closure.diagnostics.stress_by_tile[3].nroot[0, 13],
        sm=layer.sm[0],
        smw=layer.smw_tmp[0],
        old_grid=x["ae_ns"][0, 3],
        old_aggregate=split.vevapnu_old[0],
        extra_water=x["water2infilt"][0, 3],
        infiltration=x["reinfiltration_soil"][0, 3],
        extracold=x["subsinksoil"][0],
        old_supply=x["humrel"][0, 13],
        old_beta=x["evap_bare_lim_ns"][0, 3],
        rain_salvage=x["tot_melt"][0],
    )


def controls(inputs):
    # orchestration 7266-7288, 12180-12192 and 12253. The inner scan
    # drops the slow payload from the cache once controls are compiled.
    compiled = inputs.get("compiled_diffuco_day_inputs")
    return compiled if compiled is not None else d._compiled_diffuco_day_inputs(inputs["diffuco_day_static_cache"])


def monitored(original, row, inputs):
    c = controls(inputs)

    def tap(**kw):
        native(row, c, **kw)
        return original(**kw)

    return tap


def compact(original):
    """Tap the same inner solver and water-stress diagnostics inside the actual interval."""

    def watch(site, plant, inundation, carry, air, *, observe):
        fast, liquid = carry
        row = entry(fast, liquid, plant, inundation)
        tile = hy.hydrol_soil_tile_explicit_step
        diagnostic = hy.hydrol_water_stress_diagnostics

        def call(**kw):
            result = tile(**kw)
            row.update(solution(result))
            row.update(sink=kw["rootsink"][0], ground=kw["precisol_ns_tile"][0])
            return result

        def read(**kw):
            layer = kw["layer"]
            row.update(sm=layer.sm[0], smw=layer.smw_tmp[0])
            return diagnostic(**kw)

        with (
            patch.object(hy, "hydrol_soil_tile_explicit_step", call),
            patch.object(hy, "hydrol_water_stress_diagnostics", read),
        ):
            nxt, (forcing, balance, ice, stats, detail) = original(site, plant, inundation, carry, air, observe=observe)
        return nxt, (
            forcing,
            balance,
            ice,
            stats,
            dict(**detail, **row, exit_humrel=nxt[0].humrel, exit_qsurf=nxt[0].qsurf),
        )

    return watch
