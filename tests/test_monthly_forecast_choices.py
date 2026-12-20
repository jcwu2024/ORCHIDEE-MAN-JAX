import numpy as np
import pytest

from research.monthly_coarse_graining import forecast_choices as study
from research.monthly_coarse_graining import response_choices


def trajectory(before, later=None):
    return np.concatenate(
        (np.full((1095, 6), before, dtype=float), np.full((1095, 6), before if later is None else later, dtype=float))
    )


def data(group, values, later=None):
    if later is None:
        later = values
    return {arm: trajectory(x, y) for arm, x, y in zip(study.GROUPS[group], values, later, strict=True)}


def unit_observations():
    return np.asarray(study.daily_inverse.observe(np.ones((1095, 6))))


def row(report, target, prediction, residual):
    return next(
        r for r in report["choices"] if (r["target"], r["prediction"], r["residual"]) == (target, prediction, residual)
    )


def test_frozen_groups_exclude_linked_and_joint_slow_directions():
    assert study.GROUPS == {
        "mixed": ("base", "mixed_lo", "mixed_hi"),
        "vc_fixed": ("base", "vc90", "vc110"),
        "resp": ("base", "resp_minus", "resp_plus"),
        "alloc": ("base", "alloc_minus", "alloc_plus"),
        "residence": ("base", "residence_minus", "residence_plus"),
    }


@pytest.mark.parametrize("group", study.GROUPS)
def test_multiplier_order_and_group_isolation(group):
    # The four physical multiplier responses are intentionally different.
    sensitivity = np.array([1.0, 2.0, 4.0, 8.0])
    expected = {
        "base": 0,
        "mixed_lo": -0.05 + 0.2 - 0.24 + 0.64,
        "mixed_hi": 0.05 - 0.2 + 0.24 - 0.64,
        "vc90": -0.1,
        "vc110": 0.1,
        "resp_minus": -0.3,
        "resp_plus": 0.3,
        "alloc_minus": -0.4,
        "alloc_plus": 0.4,
        "residence_minus": -0.8,
        "residence_plus": 0.8,
    }
    values = [10.0 + expected[k] for k in study.GROUPS[group]]
    physical = data(group, values)
    hybrid = data(group, values)
    physical["linked_minus"] = hybrid["linked_minus"] = object()
    report = study.evaluate(group, physical, hybrid, np.outer(unit_observations(), sensitivity))
    assert len(report["choices"]) == 12 and len(report["errors"]) == 2
    assert all(r["target"] == r["selected"] for r in report["choices"])
    assert [r["arm"] for r in report["errors"]] == list(study.GROUPS[group][1:])
    for r in report["errors"]:
        assert r["linear_hybrid_l2"] == pytest.approx(0, abs=1e-10)
        assert r["linear_physical_l2"] == pytest.approx(0, abs=1e-10)
        assert r["hybrid_physical_l2"] == 0


def test_own_baseline_bias_causes_false_update_even_with_exact_responses():
    physical = data("vc_fixed", [1, 0.5, 1.5])
    hybrid = data("vc_fixed", [1.5, 1, 2])
    jac = np.outer(unit_observations(), [5.0, 0, 0, 0])
    report = study.evaluate("vc_fixed", physical, hybrid, jac)
    for prediction in ("finite", "linear"):
        own = row(report, "base", prediction, "own")
        shared = row(report, "base", prediction, "shared")
        assert own["selected"] == "vc90" and own["fit_delta"] > 0 and own["future_delta"] > 0
        assert shared["selected"] == "base" and shared["fit_delta"] == shared["future_delta"] == 0
        assert row(report, "vc90", prediction, "shared")["fit_delta"] < 0
    assert all(r["linear_hybrid_l2"] == pytest.approx(0, abs=1e-10) for r in report["errors"])


def test_three_response_errors_use_base_sigma_and_are_pairwise():
    physical = data("alloc", [2, 1.4, 2.6])
    hybrid = data("alloc", [10, 9.8, 10.2])
    jac = np.outer(unit_observations(), [0, 0, 4.0, 0])
    report = study.evaluate("alloc", physical, hybrid, jac)
    unit = unit_observations()
    sigma = study.daily_inverse.normalize(2 * unit)
    weighted_unit_norm = np.linalg.norm(unit / sigma)
    for result in report["errors"]:
        assert result["linear_hybrid_l2"] == pytest.approx(0.2 * weighted_unit_norm)
        assert result["hybrid_physical_l2"] == pytest.approx(0.4 * weighted_unit_norm)
        assert result["linear_physical_l2"] == pytest.approx(0.2 * weighted_unit_norm)


def test_fit_weights_are_per_truth_and_future_weights_are_independent():
    physical = data("resp", [2, 1, 3], [10, 8, 15])
    hybrid = physical.copy()
    jac = np.outer(unit_observations(), [0, 1 / 0.15, 0, 0])
    report = study.evaluate("resp", physical, hybrid, jac)
    unit = unit_observations()
    expected_fit = -0.5 * np.linalg.norm(unit / study.daily_inverse.normalize(unit)) ** 2
    expected_future = -0.5 * np.linalg.norm(2 * unit / study.daily_inverse.normalize(8 * unit)) ** 2
    found = row(report, "resp_minus", "finite", "own")
    assert found["selected"] == "resp_minus"
    assert found["fit_delta"] == pytest.approx(expected_fit)
    assert found["future_delta"] == pytest.approx(expected_future)


def test_ties_have_no_physical_delta():
    physical = data("residence", [2, 1, 3])
    hybrid = data("residence", [2, 2, 2])
    report = study.evaluate("residence", physical, hybrid, np.zeros((78, 4)))
    assert len(report["choices"]) == 12
    assert all(
        r["selected"] == "tie" and r["fit_delta"] is None and r["future_delta"] is None for r in report["choices"]
    )


def test_rankings_finish_before_the_physical_future_is_projected(monkeypatch):
    physical = data("vc_fixed", [1, 0.5, 1.5], [101, 105, 120])
    hybrid = data("vc_fixed", [1, 0.5, 1.5], [400, 500, 600])
    jac = np.outer(unit_observations(), [5.0, 0, 0, 0])
    observe = study.daily_inverse.observe
    separate = response_choices.separate
    rankings = []

    def check_future(values):
        if values[0, 0] >= 100:
            assert len(rankings) == 6
            assert values[0, 0] < 400  # Only physical future values are inspected.
        return observe(values)

    def rank(*args):
        result = separate(*args)
        rankings.append(result[0])
        return result

    monkeypatch.setattr(study.daily_inverse, "observe", check_future)
    monkeypatch.setattr(response_choices, "separate", rank)
    report = study.evaluate("vc_fixed", physical, hybrid, jac)
    assert len(rankings) == 6 and len(report["choices"]) == 12

    rankings.clear()
    altered = study.evaluate(
        "vc_fixed",
        data("vc_fixed", [1, 0.5, 1.5], [101, 115, 121]),
        data("vc_fixed", [1, 0.5, 1.5], [700, 800, 900]),
        jac,
    )

    def fixed(rows):
        return [{k: v for k, v in r.items() if k != "future_delta"} for r in rows]

    assert fixed(report["choices"]) == fixed(altered["choices"])
    assert report["choices"] != altered["choices"]


def test_finite_mixed_choices_match_original_evaluator():
    physical = data("mixed", [2, 1.5, 3], [3, 4, 2])
    hybrid = data("mixed", [2.25, 1.75, 3.25])
    first, later = response_choices.observations(physical)
    old, _ = response_choices.evaluate(first, later, response_choices.observations(hybrid)[0])
    report = study.evaluate("mixed", physical, hybrid, np.zeros((78, 4)))
    for expected in old:
        for residual in ("own", "shared"):
            actual = row(report, expected["target"], "finite", residual)
            assert actual["selected"] == expected[residual]
            assert actual["fit_delta"] == expected[residual + "_fit_delta"]
            assert actual["future_delta"] == expected[residual + "_future_delta"]


def test_incomplete_group_and_invalid_jacobian_rejected():
    values = data("alloc", [2, 1, 3])
    with pytest.raises(ValueError, match="observation multiplier Jacobian"):
        study.evaluate("alloc", values, values, np.zeros((4, 78)))
    values.pop("alloc_plus")
    with pytest.raises(ValueError, match="incomplete direction group"):
        study.evaluate("alloc", values, values, np.zeros((78, 4)))
