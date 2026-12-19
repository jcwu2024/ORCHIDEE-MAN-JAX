import json

import numpy as np
import pytest

from research.monthly_coarse_graining.coupled_metrics import SCALARS, summarize


def frames():
    f = {k: np.zeros((2, 48)) for k in SCALARS}
    f.update(
        istp=np.arange(718321, 718417).reshape(2, 48),
        roots=np.zeros((2, 48, 11)),
        final_mc=np.full((2, 48, 11), 0.2),
    )
    return f


def connect(f):
    for inlet, outlet in (("limit", "limit_out"), ("humrel", "end_humrel")):
        f[outlet].ravel()[:-1] = f[inlet].ravel()[1:]


def test_coupled_coincidence_uses_consumed_limit_and_next_step_roots():
    ref, alt = frames(), frames()
    for f in (ref, alt):
        f["potential"][0, 47] = 1
        f["potential"][1, :2] = 3, 2
        f["swdown"][0, 47] = 1
        f["swdown"][1, :2] = 1, 1e-8
    alt["limit"][0, [1, 47]] = 0.4, 0.2
    alt["limit"][1, 0] = 0.1
    ref["humrel"][0, 47] = 0.1
    alt["humrel"][1, 0] = 0.1
    alt["humrel"][1, 1] = 1e-8  # At the source threshold, gate remains closed.
    ref["roots"][0, 47, 1] = 1
    alt["roots"][0, 47, 2] = 1
    ref["roots"][1, 47, 3] = 1  # No following step is observed.
    ref["transpir"][1, 0] = 2
    alt["transpir"][:] = ref["transpir"]
    connect(ref)
    connect(alt)
    alt["limit_out"][1, 47] = 0.8  # Computed, but never consumed in these frames.

    out = summarize(ref, alt)
    assert out["clock"]["previous_limit_out"]["alt"] == dict(compared_steps=95, mismatches=0, max_abs=0)
    assert out["clock"]["previous_end_humrel"]["alt"]["mismatches"] == 0
    assert out["limit"]["exact_difference"]["steps"] == 3
    assert out["limit"]["exact_difference"]["positive_weight_error_steps"] == 2
    assert out["limit"]["exact_difference"]["fraction_of_weight"] == pytest.approx(4 / 6)
    assert out["limit"]["potential_weighted_mae"] == pytest.approx(0.5 / 6)
    assert out["limit"]["potential_weighted_abs_gap_mm"] == pytest.approx(0.5)
    assert out["limit"]["output_error"]["max_abs"] == pytest.approx(0.8)
    assert out["supply"]["missed_light_supply_steps"] == 1
    assert out["supply"]["false_light_supply_steps"] == 1
    assert out["supply"]["gate"]["steps"] == 2
    assert out["roots"]["support_error_steps"] == 2
    assert out["roots"]["support_error_day_ends"] == 2
    assert out["roots"]["missed_layer_steps"][1] == 1
    assert out["roots"]["false_layer_steps"][2] == 1
    assert out["roots"]["following_step_potential"]["steps"] == 1
    assert out["roots"]["following_step_potential"]["weight_on_error_steps_mm"] == 3
    assert out["roots"]["following_step_transpir"]["fraction_of_weight"] == 1
    json.dumps(out, allow_nan=False)


def test_water_carbon_and_energy_totals_and_cancellation():
    ref, alt = frames(), frames()
    alt["bare"][0, 47] = 2
    alt["bare"][1, 0] = -2
    alt["wet"][1, 0] = -1
    alt["drain"][0, 0] = 0.25
    alt["runoff"][0, 0] = 0.5
    ref["gpp"][0, 0] = ref["gpp"][1, 0] = 1
    alt["gpp"][0, 0] = 1.5
    alt["gpp"][1, 0] = 0.5
    alt["sensible"][0, 0] = 10
    alt["sensible"][1, 0] = -10
    alt["latent"][1, 0] = 5

    out = summarize(ref, alt)
    w = out["water_mm"]
    assert w["bare"]["total_gap"] == 0
    assert w["bare"]["absolute_step_gap"] == w["bare"]["absolute_daily_gap"] == 4
    assert w["bare"]["peak_abs_cumulative_gap"] == 2
    assert w["bare"]["cancellation_fraction"] == 1
    assert w["measured_evapotranspiration"]["total_gap"] == -1
    assert w["total_measured_water_loss"]["total_gap"] == -0.25
    assert out["gpp_gC_m2"]["absolute_step_gap"] == 1
    assert out["gpp_gC_m2"]["relative_total_gap"] == 0
    assert out["energy"]["sensible"]["max_abs"] == 10
    assert out["energy"]["sensible"]["absolute_step_gap"] == pytest.approx(0.036)
    assert out["energy"]["latent"]["total_gap"] == pytest.approx(0.009)
    assert out["energy"]["turbulent"]["total_gap"] == pytest.approx(0.009)
    assert out["limit"]["potential_weighted_mae"] is None
    assert out["limit"]["exact_difference"]["fraction_of_weight"] is None
    assert w["bare"]["relative_total_gap"] is None
    json.dumps(out, allow_nan=False)


def test_clock_and_forcing_checks_and_midnight_boundary():
    ref, alt = frames(), frames()
    alt["limit_out"][0, 47] = 0.5
    out = summarize(ref, alt)
    assert out["clock"]["previous_limit_out"]["alt"]["mismatches"] == 1
    assert out["clock"]["previous_limit_out"]["alt"]["max_abs"] == 0.5
    alt["istp"][1] += 1
    with pytest.raises(ValueError, match="contiguous"):
        summarize(ref, alt)
    alt["istp"] = ref["istp"] + 48
    with pytest.raises(ValueError, match="clocks"):
        summarize(ref, alt)
    alt["istp"] = ref["istp"].copy()
    alt["swdown"][0, 0] = 10
    with pytest.raises(ValueError, match="forcing"):
        summarize(ref, alt)
