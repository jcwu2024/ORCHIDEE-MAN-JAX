"""Audit snow energy write sites from recorded values, separate from column totals."""

import numpy as np

from .clocks import spans
from .compare import peak


def transfer(x):
    """Recorded rain/melt, dew choice and next exchange in the two short snow sequences.

    DIFFUCO_COMB 3135–3177 reads the prior cover. HYDROL 4992–5117 adds
    melt once after interception. Compare exactly the adjacent intervals;
    daily totals could hide a one-step shift. No inference at a window edge.
    """
    k = x["clock"]
    np.testing.assert_array_equal(np.diff(k), 1)
    now = x["snow_mass"] > 0
    before = x["previous_snow"] > 0
    warm = (x["qsatt"] < x["qair"]) & (x["temp_air"] > 273.15)
    frost = (x["qsatt"] < x["qair"]) & (x["temp_air"] <= 273.15)
    beta = x["vbeta1"]
    wrong = (warm & (beta != 0)) | (frost & (beta != 1))
    # Unmodified, unsaturated beta may be mass-limited. It cannot exceed
    # the incoming vegetation fraction on this fully covered paper tile.
    wrong |= (~(warm | frost)) & ((beta < 0) | (beta > x["cover_in"]))
    incoming = peak(x["ground"] - x["throughfall"] - x["melt"])
    samples = []
    for i in np.flatnonzero(now != before):
        if i + 1 >= len(k):
            continue
        samples.append(
            dict(
                k=int(k[i]),
                outgoing=bool(now[i]),
                cover=float(x["cover"][i]),
                next_cover=float(x["cover_in"][i + 1]),
                next_beta=float(beta[i + 1]),
                next_sublimation_mm=float(x["vevapsno"][i + 1]),
                melt_mm=float(x["melt"][i]),
                ground_mm=float(x["ground"][i]),
                soil_flux_W_m2=float(x["soilflx"][i]),
                next_soil_flux_W_m2=float(x["soilflx_in"][i + 1]),
                uncovered_flux_W_m2=float(x["uncovered_flx"][i]),
                albedo=x["albedo"][i].tolist(),
                next_albedo=x["albedo_in"][i + 1].tolist(),
                z0m_m=float(x["z0m"][i]),
                next_z0m_m=float(x["z0m_in"][i + 1]),
            )
        )
    return dict(
        edges=samples,
        steps_with_incoming_snow=int(before.sum()),
        warm_supersaturated=spans(k, before & warm),
        cold_supersaturated=spans(k, before & frost),
        positive_beta=spans(k, beta > 0),
        rain_mm_on_incoming=float(x["rain"][before].sum()),
        positive_SW=spans(k, before & (x["swdown"] > 1e-8)),
        throughfall_melt_gap_mm=incoming,
        incorrect_beta=spans(k, wrong),
        ok=not wrong.any() and incoming < 1e-8,
    )


def storage_comparison(x, ref):
    """Separate the THERMOSOIL_ENERGY write from the flux read next step.

    The storage increment is C_in*(T_solved-T_begin), in J m-2. The
    decomposition uses only recorded operands and keeps a residual term.
    Do not replace this pointwise test with a test on the difference / dt.
    """
    k = x["clock"]
    np.testing.assert_array_equal(k, ref["clock"])
    dx = x["skin_energy"] - x["skin_begin"]
    dr = ref["skin_energy"] - ref["skin_begin"]
    dtemp = ref["soilcap_in"] * (dx - dr)
    dcap = (x["soilcap_in"] - ref["soilcap_in"]) * dx
    delta = x["surfheat_incr"] - ref["surfheat_incr"]
    diff = delta + (x["coldcont_incr"] - ref["coldcont_incr"])
    other = diff - dtemp - dcap
    bad = abs(delta) > 1e-8 + 1e-10 * abs(ref["surfheat_incr"])
    snow = (x["previous_snow"] > 0) | (x["snow_mass"] > 0)
    samples = [
        dict(
            clock=int(k[i]),
            pack=bool(snow[i]),
            storage_J_m2=float(delta[i]),
            cold_J_m2=float(diff[i] - delta[i]),
            delta_T_gap_K=float(dx[i] - dr[i]),
            from_delta_T_J_m2=float(dtemp[i]),
            from_capacity_J_m2=float(dcap[i]),
            residual_J_m2=float(other[i]),
            next_flux_in_gap_W_m2=float(x["soilflx_in"][i + 1] - ref["soilflx_in"][i + 1]) if i + 1 < len(k) else None,
        )
        for i in np.flatnonzero(bad)
    ]
    return dict(
        exceeding=samples,
        with_snow=int((bad & snow).sum()),
        without_snow=int((bad & ~snow).sum()),
        peak_residual_J_m2=peak(other),
        energy_equivalent_W_m2=peak(diff) / 1800.0,
        direct_annual_balance=False,
    )


def disappearance(x):
    """Reconstruct the thin-pack removal test and drainage at measured event times.

    explicitsnow_fall uses the preceding top snow temperature (not Tair).
    At these non-tiny masses, before any rain/ice exchange, the cold content
    used by explicitsnow_gone is the carried enthalpy plus snowfall. This
    tests the zero-residual assumption in the JAX binding, not the contents
    of any historical Fortran memory. No inference for thick or nobio snow.
    """
    k = x["clock"][1:]
    initial = x["previous_snow"][1:]
    incoming = x["precip_snow"][1:]
    fusion = 2.8345e6 - 2.5008e6
    new_heat = incoming * (2106.0 * (x["snowtemp"][:-1, 0] - 273.15) - fusion)
    enthalpy = x["snowheat"][:-1].sum(1) + new_heat
    mass = initial + incoming
    present = mass > 0
    margin = x["pgflux"][1:] + enthalpy / 1800
    removed = present & (margin >= 0)
    at_exit = x["snow_mass"][1:]
    water = np.where(removed, mass, 0) + x["percolation"][1:, -1] + x["maxmass"][1:]
    ground = np.where(removed, margin, 0) + x["melt_heat"][1:] + x["excess"][1:].sum(1)
    melt = peak(water - x["melt"][1:])
    heat = peak(ground - x["grndflux"][1:])
    actual = present & (at_exit == 0)
    return dict(
        removed=spans(k, removed),
        empty=spans(k, actual),
        fresh_enthalpy_J_m2=float(new_heat.sum()),
        incident_mass_mm=float(mass[removed].sum()),
        bottom_percolation_mm=float(x["percolation"][1:, -1].sum()),
        temperature_gate_margin_W_m2=float(abs(margin[present]).min()) if present.any() else None,
        removal_surplus_W_m2=margin[removed].tolist(),
        melt_gap_mm=melt,
        ground_gap_W_m2=heat,
        ok=heat < 1e-7 and melt < 1e-8 and np.array_equal(removed, actual),
    )


def heat(x):
    """W m-2 unless specified. Old skin, implicit solution, final skin differ."""
    k = x["clock"]
    incoming = x["previous_snowdz"].sum(1) > 0
    thickness = x["snowdz"].sum(1)
    outgoing = thickness > 0
    skin = x["skin_energy"]
    hot = skin > 273.15
    atmosphere = x["netrad"] - x["sensible"] - x["latent_flux"]
    phpsnow = x["rain"] * (4218.0 / 1800.0) * np.maximum(x["temp_air"] - 273.15, 0.0)
    charge = x["soilcap_in"] * (skin - x["skin_in"]) / 1800.0
    excess = x["soilcap_in"] * x["temp_sol_add"] / 1800.0
    storage = x["soilcap_in"] * (skin - x["skin_begin"])
    energy = x["surfheat_incr"] + x["coldcont_incr"]
    # qsat_moisture snow3lheat_1d, constantes_var CHALFU0, not the soil LHF.
    fusion = 2.8345e6 - 2.5008e6
    density = x["density"]
    dz = x["snowdz"]
    heat = dz * (density * 2106.0 * (x["snowtemp"] - 273.15) - fusion * density) + fusion * 1000.0 * x["snowliq"]
    c = x["cover"]
    phase = dict(
        skin_balance=peak(atmosphere + x["soilflx_in"] - charge),
        rain_heat=peak(x["phpsnow"] - phpsnow),
        input_to_snow=peak(x["pgflux"] - (atmosphere + x["phpsnow"]) - excess),
        heat_increments=peak(storage - energy) / 1800.0,
        snow_enthalpy=peak(heat - x["snowheat"]) / 1800.0,
        cover_weighted_flux=peak(c * x["snowflx"] + (1.0 - c) * x["uncovered_flx"] - x["soilflx"]),
        cover_weighted_capacity_per_second=peak(c * x["snowcap"] + (1.0 - c) * x["uncovered_cap"] - x["soilcap"])
        / 1800.0,
    )
    if "swdown" in x:
        phase["driver_sw"] = peak(x["swnet"] - (1.0 - x["albedo_in"].mean(1)) * x["swdown"])
    expected = np.where(outgoing & hot, 273.15, skin)
    counters = {
        "outside_ablation": int(((~incoming | ~hot) & (x["temp_sol_add"] != 0.0)).sum()),
        "skin": int((x["surface"] != expected).sum()),
        "retained_energy_temperature": int((x["skin_begin"][1:] != skin[:-1]).sum()),
        "gtemp": int((x["gtemp"] != x["temperature"][:, 0]).sum()),
    }
    activity = dict(
        snow=outgoing,
        input_snow=x["precip_snow"] > 0,
        air_zero=x["temp_air"] <= 273.15,
        snow_and_rain=incoming & (x["rain"] > 0),
        ablation_temp=incoming & hot,
        grid_temperature_cap=outgoing & hot,
        vapor_from_pack=x["vevapsno"] > 0,
        deposition=x["vevapsno"] < 0,
        draw_from_soil=x["subsinksoil"] > 0,
        melt=x["melt"] > 0,
        any_liquid=(x["snowliq"] > 0).any(1),
        layers_melt=(x["melt_by_layer"] > 0).any(1),
        refreeze=(x["refreeze_by_layer"] > 0).any(1),
        cold_content_change=x["coldcont_incr"] != 0,
        ice=x["frozen"].max(1) > 0,
    )
    return dict(
        errors_per_second=phase,
        branch_errors=counters,
        snow_mass_residual=peak((density * dz).sum(1) - x["snow_mass"]),
        enthalpy_max_J_m2=peak(x["snowheat"].sum(1)),
        enthalpy_gap_J_m2=peak(heat - x["snowheat"]),
        storage_gap_J_m2=peak(storage - energy),
        spans={name: spans(k, mask) for name, mask in activity.items()},
        totals={
            v: float(x[v].sum())
            for v in (
                "precip_snow",
                "rain",
                "vevapsno",
                "potential_sub",
                "melt",
                "subsinksoil",
                "maxmass",
                "melt_by_layer",
                "refreeze_by_layer",
            )
        },
        lowest_air=float(x["temp_air"].min()),
        lowest_soil=float(x["temperature"].min()),
        peak_depth_mm=float(thickness.max() * 1000.0),
        peak_swe_mm=float(x["snow_mass"].max()),
        peak_cover=float(c.max()),
        peak_clamp_K=peak(skin - x["surface"]),
        peak_snow_minus_uncovered_W_m2=peak(x["soilflx"] - x["uncovered_flx"]),
        peak_cap_minus_uncovered_J_m2_K=peak(x["soilcap"] - x["uncovered_cap"]),
        peak_cover_effect_W_m2=peak(excess),
        energy_checks=max(phase.values()) < 1e-7 and not any(counters.values()),
        whole_enthalpy_balance_qualified=False,
    )
