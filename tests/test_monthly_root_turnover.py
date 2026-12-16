"""Algebra and sample definitions for annual and daily offline diagnostics."""

import numpy as np
import pytest

from research.monthly_coarse_graining.summarize_roots import masks
from research.monthly_coarse_graining.turnover_audit import endpoint, rate, root_rule


def test_annual_flags_do_not_merge_zeros_or_require_coincidence_across_years():
    e = masks(np.array([[-0.2, 0.0, -0.2]]), np.array([[3.0, 0.0, 1e-8]]), np.array([[2.0, 0.0, 4.0]]))
    np.testing.assert_array_equal(e["negative_near_gpp"], [[False, False, True]])
    np.testing.assert_array_equal(e["near_zero_gpp"], [[False, True, False]])


def test_allocation_switch_and_residual_sign():
    x = root_rule(0.1, np.array([0.63, 0.64, 0.65, 1.0]))
    assert x[0] > 0 and abs(x[1]) < 1e-14 and x[2] < 0
    assert x[-1] == pytest.approx(-0.075)


def test_four_cohorts_apply_to_remaining_stock_in_order():
    assert rate(np.array([365.0]), np.array([1.0])) == 0
    actual = rate(np.array([730.0, 730.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.0, 0.0]))
    assert actual == pytest.approx(1 - (1 - 0.5 / 730.0) ** 2, abs=1e-15)


def test_month_end_weights_include_the_input_day():
    result = endpoint(np.array([100.0, 50.0]), np.array([[3.0, 2.0], [4.0, 1.0]]), 0.01, np.array([0.05, 0.0]))
    np.testing.assert_allclose(result, ((np.array([103.0, 52.0]) * 0.99 * 0.95) + [4.0, 1.0]) * 0.99)
