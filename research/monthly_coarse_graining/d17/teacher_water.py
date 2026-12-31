"""Cross-check Compact d16_v1 receipts without mistaking demand for soil debit.

See bc34a304 d16_formal/producer.assess and df0319fd renewal/events,
source_water/ledger.warnings and renewal/witness.balance. No model update here.
"""

import numpy as np

from .split import require

# df0319fd renewal/events.BITS. The six balances are soil, canopy,
# evaporation, energy, snow, combined, followed by invalid state.
SOIL, SNOW, TOTAL = 1 << 18, 1 << 22, 1 << 23
FATAL = (1 << 19) | (1 << 20) | (1 << 21) | (1 << 24)
SNOW_PATH = (1 << 6) - 1  # layer, entering snow, liquid, refreeze, melt, snowfall
EPS = 1e-8


def check(m, aux, soil_peak, rain, snow, solid):
    """Validate the exact producer diagnostic and the independently recorded interval checks."""
    n = len(rain)
    bits = aux["bits"]
    peak = aux["water_peak"]
    require(
        bits.shape == solid.shape == (n, 48)
        and bits.dtype.kind in "iu"
        and m["after"] - m["before"] == 48 * n
        and peak.shape == soil_peak.shape == (n,)
        and snow.shape == (n + 1,),
        "water schema",
    )
    require(
        np.all(np.isfinite((rain, soil_peak, peak))) and (peak >= 0).all() and (soil_peak >= 0).all(),
        "water numbers",
    )
    require(not (bits & FATAL).any(), "invalid Compact interval")
    flags = m["flags"]
    require(bool(solid.any()) == flags["solid_input"], "snow flag")
    np.testing.assert_array_equal((bits & (1 << 5)) != 0, solid > 0)
    warned = np.flatnonzero(bits & (SOIL | SNOW | TOTAL)) + m["before"] + 1
    require(
        bool(warned.size) == flags["water_warning"] == (not m["strict_water"])
        and sorted(e["k"] for e in m["water_events"]) == warned.tolist(),
        "water warning clocks",
    )
    np.testing.assert_array_equal((bits & TOTAL).any(axis=1), peak >= EPS)
    np.testing.assert_array_equal((bits & SOIL).any(axis=1), soil_peak >= EPS)
    original = float(abs(rain).max())
    require(abs(original - m["rain_residual_mm"]) <= 1e-10, "producer rain residual")
    # Snow alone can be independently closed from these fields.
    snow_delta = np.diff(snow) + aux["sub"] - solid.sum(1)
    snow_residual = snow_delta + aux["melt"]
    snow_days = ((bits & SNOW_PATH) != 0).any(1) | (snow[:-1] != 0) | (snow[1:] != 0)
    require(
        np.isfinite(snow_residual).all() and np.all((abs(snow_residual) < EPS) | (bits & SNOW).any(axis=1)),
        "snow water balance",
    )
    # On an active snow path the 54 fields give bare demand, not the
    # ae_ns charge including subsinksoil (transition.solve, hydrol_soil 5843).
    # Retain the discrepancy for diagnosis. Never infer a new warning from
    # that incomplete balance or waive a non-snow day's volume check.
    reconstructed = abs(rain + snow_delta)
    unmatched = reconstructed > 48 * peak + EPS
    require(not (unmatched & ~snow_days).any(), "unattributed teacher water residual")
    return dict(
        teacher_ledger_mm=float(reconstructed.max()),
        rain_ledger_mm=original,
        producer_water_peak=float(peak.max()),
        snow_residual_mm=float(abs(snow_residual).max()),
        incomplete_flux_days=int((unmatched & snow_days).sum()),
        water_events=m["water_events"],
    )
