"""Paired diagnostics for an intervention in the live 30-minute driver.

Source references (fortran_source/ORCHIDEE):
- constantes_var.f90:174 and diffuco.f90, diffuco_trans_co2:2357-2367:
  light and soil supply gates use min_sechiba.
- diffuco.f90, diffuco_bare:1668-1684: the bare-soil limit caps vbeta4
  together with the remaining evaporating area.
- enerbil.f90, enerbil_flux:1514-1545 and enerbil_evapveg:1751-1829:
  potential is nonnegative (mm/step); actual component fluxes use beta
  coefficients and a signed humidity gradient. Demand co-occurrence and
  potential-weighted limit discrepancies do not estimate a causal effect.
- hydrol.f90, hydrol_soil:6558-6687 and hydrol_split_soil:8764-8769:
  nroot restricts support; layer water stress and us determine actual uptake.
  End-step root support can affect subsequent steps.
- diffuco.f90, diffuco_trans_co2:2897: GPP includes dt_sechiba (gC/m2/step).

Single active PFT14, unit-area soil tile 4. Evaporation components may
include dew. Tile drainage/runoff and PFT/grid fluxes share the area basis.
"""

import numpy as np

MIN_SECHIBA = 1e-8
SCALARS = (
    "istp",
    "limit",
    "limit_out",
    "potential",
    "bare",
    "wet",
    "transpir",
    "gpp",
    "humrel",
    "end_humrel",
    "swdown",
    "sensible",
    "latent",
    "surface_temp",
    "drain",
    "runoff",
)


def _frames(data):
    shape = np.shape(data["istp"])
    if len(shape) != 2 or shape[0] == 0 or shape[1] != 48:
        raise ValueError("istp must have shape (days, 48)")
    fields = {}
    for name in (*SCALARS, "roots", "final_mc"):
        value = np.asarray(data[name], dtype=np.float64)
        expected = (*shape, 11) if name in ("roots", "final_mc") else shape
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"{name}: expected finite data with shape {expected}")
        fields[name] = value
    clock = fields["istp"].ravel()
    if not (np.equal(clock, np.floor(clock)).all() and np.all(np.diff(clock) == 1)):
        raise ValueError("istp must be a contiguous integer source clock")
    if (fields["potential"] < 0).any():
        raise ValueError("negative ENERBIL potential")
    return fields


def _errors(error):
    return dict(
        bias=float(error.mean()),
        mae=float(np.abs(error).mean()),
        rmse=float(np.sqrt(np.mean(error**2))),
        max_abs=float(np.abs(error).max()),
    )


def _ratio(num, den):
    return float(num / den) if den else None


def _exposure(mask, weight):
    """Coincidence with positive reference potential or transpiration."""
    positive = weight > 0
    return dict(
        steps=int(mask.sum()),
        positive_weight_error_steps=int((mask & positive).sum()),
        fraction_of_positive_weight_steps=_ratio((mask & positive).sum(), positive.sum()),
        weight_on_error_steps_mm=float(weight[mask].sum()),
        fraction_of_weight=_ratio(weight[mask].sum(), weight.sum()),
    )


def _lag_check(f, inlet, outlet):
    error = f[inlet].ravel()[1:] - f[outlet].ravel()[:-1]
    return dict(
        compared_steps=int(error.size), mismatches=int(np.count_nonzero(error)), max_abs=float(np.abs(error).max())
    )


def _flux(ref, alt, factor=1.0):
    """Totals and cancellation on a signed, time-integrated basis."""
    error = alt - ref
    total = error.sum() * factor
    absolute = np.abs(error).sum() * factor
    return dict(
        **_errors(error),
        ref_total=float(ref.sum() * factor),
        alt_total=float(alt.sum() * factor),
        total_gap=float(total),
        relative_total_gap=_ratio(total, abs(ref.sum() * factor)),
        absolute_step_gap=float(absolute),
        absolute_daily_gap=float(np.abs(error.sum(axis=1)).sum() * factor),
        peak_abs_cumulative_gap=float(np.abs(np.cumsum(error)).max() * factor),
        cancellation_fraction=float(max(0.0, 1.0 - abs(total) / absolute)) if absolute else 0.0,
    )


def summarize(ref, alt):
    """Compare aligned continuous trajectories and return JSON-native metrics.

    Clock/forcing discrepancies invalidate a pairing. Lag checks compare
    every step to its preceding output, including midnight; the initial
    input and final output have no preceding/following frame respectively.
    Zero-demand weighted averages/fractions are undefined (JSON null).
    """
    ref, alt = _frames(ref), _frames(alt)
    if not np.array_equal(ref["istp"], alt["istp"]):
        raise ValueError("reference and alternative source clocks differ")
    if not np.array_equal(ref["swdown"], alt["swdown"]):
        raise ValueError("reference and alternative shortwave forcing differs")

    demand = ref["potential"]
    light = ref["swdown"] > MIN_SECHIBA
    supply, actual = ref["humrel"] > MIN_SECHIBA, alt["humrel"] > MIN_SECHIBA
    missed, false = supply & ~actual, ~supply & actual

    e = alt["limit"] - ref["limit"]
    root_ref, root_alt = ref["roots"] > 0, alt["roots"] > 0
    missed_root, false_root = root_ref & ~root_alt, ~root_ref & root_alt
    wrong_root = (missed_root | false_root).any(axis=-1)
    ref_transp = np.maximum(ref["transpir"], 0).ravel()[1:]

    components = ("bare", "wet", "transpir", "drain", "runoff")
    evap_ref, evap_alt = (sum(f[k] for k in components[:3]) for f in (ref, alt))
    export_ref, export_alt = (sum(f[k] for k in components[3:]) for f in (ref, alt))
    water = {k: _flux(ref[k], alt[k]) for k in components}
    water.update(
        measured_evapotranspiration=_flux(evap_ref, evap_alt),
        total_measured_water_loss=_flux(evap_ref + export_ref, evap_alt + export_alt),
    )

    return dict(
        clock=dict(
            days=int(demand.shape[0]),
            steps=int(demand.size),
            first_istp=int(ref["istp"][0, 0]),
            final_istp=int(ref["istp"][-1, -1]),
            initial_limit_gap=float(e[0, 0]),
            initial_humrel_gap=float(alt["humrel"][0, 0] - ref["humrel"][0, 0]),
            previous_limit_out={k: _lag_check(f, "limit", "limit_out") for k, f in (("ref", ref), ("alt", alt))},
            previous_end_humrel={k: _lag_check(f, "humrel", "end_humrel") for k, f in (("ref", ref), ("alt", alt))},
        ),
        demand=dict(
            total_mm=float(demand.sum()),
            positive_steps=int((demand > 0).sum()),
            light_steps=int(light.sum()),
            alternative_potential_mm=float(alt["potential"].sum()),
        ),
        limit=dict(
            **_errors(e),
            exact_difference=_exposure(e != 0, demand),
            positive_limit_flip=_exposure((ref["limit"] > 0) != (alt["limit"] > 0), demand),
            routing_gate_flip=_exposure((ref["limit"] > MIN_SECHIBA) != (alt["limit"] > MIN_SECHIBA), demand),
            potential_weighted_mae=_ratio((np.abs(e) * demand).sum(), demand.sum()),
            potential_weighted_abs_gap_mm=float((np.abs(e) * demand).sum()),
            potential_weighted_signed_gap_mm=float((e * demand).sum()),
            output_error=_errors(alt["limit_out"] - ref["limit_out"]),
        ),
        supply=dict(
            **_errors(alt["humrel"] - ref["humrel"]),
            gate=_exposure(missed | false, demand),
            missed=_exposure(missed, demand),
            false=_exposure(false, demand),
            light_gate_steps=int(((missed | false) & light).sum()),
            missed_light_supply_steps=int((missed & light).sum()),
            false_light_supply_steps=int((false & light).sum()),
            end_humrel_error=_errors(alt["end_humrel"] - ref["end_humrel"]),
        ),
        roots=dict(
            **_errors(alt["roots"] - ref["roots"]),
            support_error_steps=int(wrong_root.sum()),
            support_error_day_ends=int(wrong_root[:, -1].sum()),
            missed_layer_steps=missed_root.sum(axis=(0, 1)).tolist(),
            false_layer_steps=false_root.sum(axis=(0, 1)).tolist(),
            following_step_potential=_exposure(wrong_root.ravel()[:-1], demand.ravel()[1:]),
            following_step_transpir=_exposure(wrong_root.ravel()[:-1], ref_transp),
        ),
        final_mc=dict(
            **_errors(alt["final_mc"] - ref["final_mc"]),
            final_profile_gap=(alt["final_mc"][-1, -1] - ref["final_mc"][-1, -1]).tolist(),
        ),
        water_mm=water,
        gpp_gC_m2=_flux(ref["gpp"], alt["gpp"]),
        energy=dict(
            # Flux errors in W/m2; integrated totals and gaps in MJ/m2.
            sensible=_flux(ref["sensible"], alt["sensible"], 1800 / 1e6),
            latent=_flux(ref["latent"], alt["latent"], 1800 / 1e6),
            turbulent=_flux(ref["latent"] + ref["sensible"], alt["latent"] + alt["sensible"], 1800 / 1e6),
            surface_temp_K=_errors(alt["surface_temp"] - ref["surface_temp"]),
        ),
    )
