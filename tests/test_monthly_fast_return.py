"""Low-cost checks of local proposals and scoring against original model outputs."""

import numpy as np
import pytest

from research.monthly_coarse_graining.fast_assim import PARAMS
from research.monthly_coarse_graining.fast_linear import cost, step
from research.monthly_coarse_graining.fast_return import aggregate, proposal


def test_monthly_physical_stock_and_flux():
    daily = [dict(day=i, AGB=i, BGB=2 * i, GPP=10, NPP=3) for i in range(1, 91)]
    np.testing.assert_allclose(aggregate(daily), [16, 32, 310, 93, 45.5, 91, 280, 84, 75, 150, 310, 93])
    with pytest.raises(ValueError):
        aggregate(daily[:-1])


def test_physical_correction_respects_direction_and_bounds():
    base, y, sigma = np.array([1.0, 2.0]), np.array([2.0, 1.0]), np.array([1.0, 2.0])
    assert proposal(1.1, base, y, np.array([1.5, 1.0]), sigma) == pytest.approx(1.06)
    assert proposal(0.9, base, y, y, sigma) == pytest.approx(0.9)
    assert proposal(1.1, base, y, base * 2 - y, sigma) == 1.0
    assert proposal(1.1, base, base, y, sigma) == 1.0
    assert proposal(1.1, base, y, base + 5 * (y - base), sigma) == pytest.approx(1.15)
    assert proposal(0.98, base, y, base + 5 * (y - base), sigma) == pytest.approx(0.97)


def test_bounded_quadratic_update_preserves_inactive_parameters():
    jac = np.eye(4)
    base = np.array([0.99, 2.0, 3.0, 4.0])
    y = np.ones(4)
    obs = (lambda v: v, np.array([2.0, 0.0, 1.05, 2.0]), np.full(4, 0.1))
    q = step(base, jac, y, obs, [PARAMS[2], PARAMS[0], PARAMS[1]])
    np.testing.assert_allclose(q, [1 / 0.99, 0.9, 1.025, 1])
    assert cost(q, obs, q) < cost(y, obs, y)
    with pytest.raises(ValueError):
        step(base, jac, y, obs, [PARAMS[0], PARAMS[0]])
    with pytest.raises(ValueError):
        step(base, jac, y, obs, PARAMS, prior=0)
