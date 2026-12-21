"""Small calendar, boundary and response tests for B6a."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_humidity as b


def test_bound_lags_weather_and_spans_year_without_clipping_restart():
    qair = 0.01 + np.arange(366 * 48).reshape(366, 48) * 1e-7
    bound, active = b.inlet_bound(qair)
    assert not active[0, 0] and active.sum() == qair.size - 1
    assert bound[1, 0] == qair[0, -1] and bound[365, 0] == qair[364, -1]
    ref = bound.copy()
    ref[0, 0] = 0.011
    pred = ref.copy()
    pred[365, 0] -= 0.002
    projected, rows = b.quantify({}, ref, pred, bound, active, active, active)
    np.testing.assert_array_equal(projected, ref)
    assert rows[0]["below"] == 1 / (qair.size - 1)
    assert rows[0]["raise_mean"] == pytest.approx(2 / (qair.size - 1))


def test_floor_split_and_undefined_window():
    q = np.array([0.01, 0.01, 0.01])
    ref = q + np.array([0, 0, 0.0002])
    pred = q + np.array([-0.0005, 0.0001, -0.0003])
    yes = np.ones(3, dtype=bool)
    projected, rows = b.quantify({}, ref, pred, q, yes, yes, ~yes)
    np.testing.assert_allclose(projected, [0.01, 0.0101, 0.01])
    assert rows[0]["mae"] == pytest.approx(1.1 / 3)
    assert rows[0]["projected_mae"] == pytest.approx(0.3 / 3)
    assert rows[1]["at_floor"] == 1 and rows[2]["at_floor"] == 0
    assert rows[-3]["mae"] is None and rows[-3]["steps"] == 0


def test_physical_consistency_and_intervention_can_worsen_parameter_response():
    q = np.array([0.01])
    yes = np.array([True])
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="humidity"):
        b.quantify({}, q - 2e-12, q, q, yes, yes, yes)
    y = [b.quantify({}, q + i, q + i - 0.001, q, yes, yes, yes)[0] for i in (0, 0.0002)]
    assert (y[1] - y[0]).item() == 0


def test_steps_weighted_by_light_including_month_change_and_dark_days():
    x = np.zeros((365, 48))
    x[0, :2], x[30, 47], x[31, 0] = (2.0, -2.0), 3.0, -1.0
    rows = b.multiscale({}, "supply", x, np.zeros_like(x), x != 0)
    assert [r["windows"] for r in rows] == [4, 3, 2, 1, 1]
    assert [r["error_abs"] for r in rows] == [2, 1, 1, 0.5, 0.5]
    assert all(r["error"] == -0.5 and r["steps"] == 4 for r in rows)


def test_noleap_february_daily_and_multiple_years():
    x = np.zeros(2 * 365)
    x[[31, 58, 59, 365]] = [2.0, -2.0, 1.0, -1.0]
    rows = b.multiscale({}, "GPP", x, np.zeros_like(x), np.ones_like(x, dtype=bool))
    assert [r["windows"] for r in rows] == [730, 24, 2, 1]
    assert [r["physical_abs"] for r in rows] == [6 / 730, 2 / 730, 2 / 730, 0]
    assert all(r["physical"] == 0 for r in rows)
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="time axis"):
        b.multiscale({}, "GPP", x, x, np.zeros_like(x, dtype=bool))
