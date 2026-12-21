import json

import numpy as np
import pytest

from research.monthly_coarse_graining.bridge_excess_score import ARMS, DAYS, FLOOR_TOL, PREDICTORS, score


def data(n=1):
    shape = (n, len(ARMS), DAYS, 2)
    sites = ["01", "02"][:n]
    target = np.ones(shape)
    baseline = target.copy()
    lit = np.ones(shape, dtype=bool)
    pred = {name: target.copy() for name in PREDICTORS}
    return sites, target, baseline, lit, pred


def level(result, mode, period="lit", floor="all", arm="all"):
    return next(
        r for r in result["levels"] if (r["mode"], r["period"], r["floor"], r["arm"]) == (mode, period, floor, arm)
    )


def response(result, mode, period="lit", arm="all"):
    return next(r for r in result["responses"] if (r["mode"], r["period"], r["arm"]) == (mode, period, arm))


def test_gate_uses_only_lit_four_arm_response_and_coupled_levels():
    sites, target, baseline, lit, predictions = data()
    target[:, 1:, ...] += np.asarray([1, 2, 3, 4])[None, :, None, None]
    baseline.fill(-1)
    predictions["coupled"] = target.copy()
    predictions["physical"] = target.copy()
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    gate = result["gate"]
    assert gate["pass"] is True and gate["complete"] is True
    assert gate["old_level_mae"] == 4 and gate["coupled_level_mae"] == 0
    assert gate["old_response_mae"] == 2.5 and gate["coupled_response_mae"] == 0
    assert gate["level_rows"] == 5 and gate["response_rows"] == 4
    assert gate["level_steps"] == 5 * 730 * 2 and gate["response_steps"] == 4 * 730 * 2
    assert level(result, "floor")["bias"] == -3
    assert level(result, "floor")["rmse"] == 3
    assert response(result, "weather")["predicted_abs"] == 0
    assert level(result, "physical")["teacher_inputs"] is True
    assert level(result, "coupled")["teacher_inputs"] is False
    assert all(r["level_mae"] == 0 for r in result["sites"] if r["mode"] == "coupled")
    assert len(result["levels"]) == 7 * 2 * 3 * 6
    assert len(result["responses"]) == 7 * 2 * 5
    assert len(result["sites"]) == 7
    json.dumps(result, allow_nan=False)


def test_levels_are_station_then_arm_equal_and_undefined_bins_are_blank():
    sites, target, baseline, lit, predictions = data(2)
    lit.fill(False)
    lit[0, :, 0, 0] = True
    lit[1, :, :10, 0] = True
    target[0, 0, 0, 0] = -FLOOR_TOL
    target[0, 1, 0, 0] = 0
    baseline = target + np.array([2, 10])[:, None, None, None]
    baseline[0, 1, 0, 0] += 4
    result = score(71, sites, ARMS, target, baseline, lit, predictions)
    row = level(result, "old")
    assert row["sites"] == row["defined_sites"] == 2
    assert row["defined_rows"] == 10 and row["steps"] == 55
    assert row["bias"] == pytest.approx(6.4) and row["mae"] == pytest.approx(6.4)
    assert row["rmse"] == pytest.approx(6.4)
    at = level(result, "old", floor="at")
    assert at["defined_sites"] == 1 and at["defined_rows"] == 2 and at["steps"] == 2
    assert at["mae"] == pytest.approx(4)
    missing = level(result, "old", floor="at", arm="vc110")
    assert missing["sites"] == 2 and missing["defined_sites"] == missing["defined_rows"] == missing["steps"] == 0
    assert missing["bias"] is None and missing["mae"] is None and missing["rmse"] is None


def test_responses_keep_both_sampled_half_hours_and_the_next_light_mask():
    sites, target, baseline, lit, predictions = data()
    target.fill(3)
    baseline.fill(3)
    target[0, 1, 0] += (2, -2)
    lit.fill(False)
    lit[0, :, 0, 0] = True
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    row = response(result, "old", arm="vc90", period="all")
    assert row["steps"] == DAYS * 2
    assert row["physical"] == row["predicted"] == row["error"] == 0
    assert row["physical_abs"] == row["error_abs"] == pytest.approx(4 / (DAYS * 2))
    row = response(result, "old", arm="vc90")
    assert row["steps"] == 1
    assert row["physical"] == row["physical_abs"] == 2
    assert row["error"] == -2 and row["error_abs"] == 2


def test_floor_tolerance_classifies_without_modifying_the_raw_target():
    sites, target, baseline, lit, predictions = data()
    target.fill(0)
    baseline.fill(0)
    target[0, 0, 0, 0] = -FLOOR_TOL / 2
    baseline[0, 0, 0, 0] = target[0, 0, 0, 0]
    lit.fill(False)
    lit[:, :, 0, 0] = True
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    old = level(result, "old", floor="at", arm="base")
    projected = level(result, "floor", floor="at", arm="base")
    assert old["mae"] == 0
    assert projected["bias"] == projected["mae"] == pytest.approx(FLOOR_TOL / 2)
    assert level(result, "old", floor="above")["mae"] is None


def test_gate_requires_strict_improvement_and_complete_lit_station_arms():
    sites, target, baseline, lit, predictions = data(2)
    baseline += 2
    predictions["coupled"] += 1
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    assert result["gate"]["level_pass"] is True and result["gate"]["response_pass"] is False
    assert result["gate"]["pass"] is False
    lit[1] = False
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    assert result["gate"]["complete"] is False and result["gate"]["pass"] is False
    assert result["gate"]["level_sites"] == 1 and result["gate"]["response_sites"] == 1
    empty = next(x for x in result["sites"] if x["site"] == "02" and x["mode"] == "old")
    assert empty["level_mae"] is None and empty["response_mae"] is None
    lit.fill(False)
    result = score(43, sites, ARMS, target, baseline, lit, predictions)
    assert result["gate"]["pass"] is False and result["gate"]["old_level_mae"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("problem", ("weather", "light", "shape", "negative_prediction", "negative_truth", "nonfinite"))
def test_invalid_score_inputs(problem):
    sites, target, baseline, lit, predictions = data()
    if problem == "weather":
        predictions["weather"][0, 1, 0, 0] += 1e-14
    elif problem == "light":
        lit[0, 1, 0, 0] = False
    elif problem == "shape":
        baseline = baseline[..., 0]
    elif problem == "negative_prediction":
        predictions["coupled"][0, 0, 0, 0] = -1e-14
    elif problem == "negative_truth":
        target[0, 0, 0, 0] = -2 * FLOOR_TOL
    else:
        baseline[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        score(43, sites, ARMS, target, baseline, lit, predictions)
