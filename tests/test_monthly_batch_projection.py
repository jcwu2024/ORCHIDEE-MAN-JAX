"""Partition the displacement of the baseline without rerunning either model."""

import numpy as np
import pytest

from research.monthly_coarse_graining.batch_projection import regimes, resolve


def test_exact_zeros_negative_days_and_direction():
    p = np.array([1, 0, 0, 1, 0, -1, 1e-20])
    h = np.array([1, 0, 1, 0, -1, 1, 1e-20])
    assert {k: int(v.sum()) for k, v in regimes(p, h).items()} == {
        "both_positive": 2,
        "both_zero": 1,
        "only_physical": 1,
        "only_hybrid": 1,
        "negative": 2,
    }


def test_split_monthly_mean_uses_all_days_in_the_month():
    p = np.ones((3, 365, 6))
    p[0, 0, 0] = 0
    h = p.copy()
    h[0, 0, 0] += 2.0
    h[0, 1, 0] += 1.0
    result = resolve(p, h, p)
    assert result["projection"] == pytest.approx(1.0)
    assert result["only_hybrid_GPP"] == pytest.approx(2 / 3)
    assert result["both_positive_GPP"] == pytest.approx(1 / 3)
    assert result["both_positive_days"] == 1094 and result["only_hybrid_days"] == 1
    assert result["cost_change"] < 0
    opposite = resolve(p, h, 2 * h - p)
    assert opposite["projection"] == pytest.approx(-1.0)
    assert opposite["cost_change"] > 0


def test_midpoint_and_stock_diagnostic():
    p = np.ones((3, 365, 6))
    h = p.copy()
    h[0, 364, 2] += 1
    result = resolve(p, h, 2 * p - h)
    assert result["AGB"] == result["projection"] == 0.5
    assert result["cost_change"] == 0
    with pytest.raises(ValueError, match="zero candidate"):
        resolve(p, h, h)
    with pytest.raises(ValueError, match="three complete"):
        resolve(p[:2], h, h)


def test_respiration_components_sum_before_aggregation():
    p = np.ones((3, 365, 6))
    p[1, :31, 0] = 0
    h = p.copy()
    h[1, :31, 4] += 5.0
    h[1, :31, 5] -= 1.0
    parts = resolve(p, h, p)
    assert parts["both_zero_Ra"] == pytest.approx(1.0)
    assert parts["both_zero_GPP"] == parts["AGB"] == parts["BGB"] == 0.0
