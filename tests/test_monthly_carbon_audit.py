"""Algebraic controls for the archived PFT14 diagnostic, without model runs."""

import numpy as np
import pytest

from research.monthly_coarse_graining.carbon_audit import isolate, withdrawals, wood_timing


def test_equal_threshold_no_charge_and_zero_gpp_reserves_only():
    parts = np.zeros((4, 12))
    parts[:3, 0] = 0.6
    parts[:3, 5] = 0.2
    draw = withdrawals(np.array([1.0, 0.5, 0.0, 1.0]), parts)
    expected = np.zeros_like(parts)
    expected[1, [0, 5]] = [0.3, 0.1]
    expected[2, 7] = 0.8
    np.testing.assert_allclose(draw, expected, atol=1e-15)


def test_same_total_crossing_the_daily_cap():
    # Daily available amounts 0.1 and 1.2, monthly total after demand 1.2.
    result = isolate(np.array([0.5, 1.5]), np.array([0.5, 0.3]), 1.2 - 0.28 * 1.3)
    assert result["totals"] == pytest.approx(0.028)
    assert result["both"] == pytest.approx(0.0, abs=1e-14)


def test_one_sided_demand_gives_no_monthly_bias():
    result = isolate(np.array([0.5, 1.5]), np.array([0.1, 0.2]), 1.7 * 0.72)
    assert result["totals"] == pytest.approx(0.0, abs=1e-14)


def test_internal_conversion_does_not_add_wood():
    stock = np.zeros((2, 12))
    stock[0, 1] = 730.0
    stock[1, 1] = 729.0 * 0.99
    stock[1, 3] = 0.99
    np.testing.assert_allclose(wood_timing(stock, np.zeros((1, 12)), 0.01), [0.0, 0.0], atol=1e-13)
    stock[1, 3] += 1.0
    with pytest.raises(AssertionError):
        wood_timing(stock, np.zeros((1, 12)), 0.01)
