"""Checks on monthly aggregation and offline substitutions only."""

import numpy as np
import pytest

from research.monthly_coarse_graining.response_audit import DAYS, cosine, monthly
from research.monthly_coarse_graining.root_feedback import substitutes
from research.monthly_coarse_graining.turnover_audit import endpoint


def test_noleap_uses_all_days_and_weights_by_count():
    x = np.column_stack((np.arange(1, 366), np.arange(365) ** 2))
    out = monthly(x)
    assert out[1, 0] == 45.5
    assert out[-1, 0] == 350
    np.testing.assert_allclose(np.average(out, axis=0, weights=DAYS), x.mean(0))
    with pytest.raises(ValueError):
        monthly(x[1:])


def test_cosine_preserves_direction_and_uses_month_lengths():
    x = np.ones(12)
    y = x.copy()
    y[1] = -1
    assert cosine(x, y) == pytest.approx((365 - 2 * 28) / 365)
    assert cosine(x, -3 * x) == pytest.approx(-1)
    assert cosine(np.stack([x, x], axis=1), np.stack([x, -x], axis=1)) == pytest.approx(0)
    with pytest.raises(ValueError):
        cosine(x, np.zeros_like(x))


def test_hold_light_or_resource_only():
    x = substitutes(np.array([0.11, 0.10, 0.10]), np.array([0.60, 0.69, 0.69]), np.array([1.0, 1.0, 0.0]))
    assert x["control"][1] < 0 < x["start_light"][1]
    assert x["mean_resource"][1] < 0 < x["both"][1]
    assert x["control"][0] == x["start_light"][0]
    assert x["mean_resource"][0] == x["both"][0]
    assert all(flow[2] == 0 for flow in x.values())


def test_end_credit_differs_from_gross_credit_even_when_stock_is_zero():
    # Two hypothetical charges, zero floor, no subsequent recovery.
    loss = np.array([0.1, 0.1])
    charges = np.array([-2.0, -1.0])
    credits = np.array([1.0, 1.0])
    raw = endpoint(1.0, charges, 0.0, loss)
    carried = endpoint(0.0, credits, 0.0, loss)
    assert raw + carried == pytest.approx(0)
    assert -raw == pytest.approx(1.71)
    assert -raw < credits.sum()
