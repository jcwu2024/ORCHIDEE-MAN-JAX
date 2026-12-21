"""Alternative monthly and annual reductions must use the no-leap source calendar."""

from hashlib import sha256

import numpy as np
import pytest

from research.monthly_coarse_graining import batch_recheck as audit


def test_monthly_flux_and_annual_carry():
    d = np.zeros((3, 365, 6))
    d[0, 30, 0] = 31
    d[1, 31, 0] = 28
    d[2, 58, 4] = 28
    d[2, 59, 5] = 31
    d[1, 363, 2:4] = 100
    d[1, 364, 2:4] = [8, 9]
    actual = audit.vector(d)
    expected = np.zeros((3, 26))
    expected[0, 0] = expected[1, 1] = expected[2, 13] = expected[2, 14] = 1
    expected[1, 24:] = [8, 9]
    np.testing.assert_array_equal(actual, expected)


def test_uninformative_days_and_year_end_scales():
    zero = np.zeros((6, 365, 6))
    delta = zero.copy()
    delta[:, :, 3] = 3
    delta[:, :, 0] = 0.25
    assert audit.score(delta, zero) == pytest.approx(4 / 6)
    assert audit.score(delta, delta) == pytest.approx(2 / 6)
    delta[:, -1, 3] = 0
    assert audit.score(delta, zero) == pytest.approx(1 / 6)


def test_three_way_costs_use_target_weight_and_both_error_floors():
    target = np.zeros((3, 26))
    target[:, 12:24] = 10
    target[:, 25] = 20
    candidates = np.stack([target] * 3)
    candidates[0, 1, 0] = 0.01
    candidates[0, 2, 24] = 0.25
    candidates[2, 2, 12] += 1
    candidates[2, 2, 25] += 2
    values = audit.costs(candidates, target)
    np.testing.assert_allclose(values, [1.0, 0.0, 4.0])
    assert audit.choice(values) == "mixed_lo"
    assert audit.choice(np.array([1.0, 1.0 - 1e-10, 1.1])) == "tie"


def test_forecast_archive_rejects_bad_hash_or_clock(tmp_path):
    path = tmp_path / "daily.npz"
    np.savez(path, obs=np.ones((365, 6)), clock=np.arange(365))
    with pytest.raises(ValueError, match="changed"):
        audit.obs(path, "incorrect", 1)
    with pytest.raises(AssertionError):
        audit.obs(path, sha256(path.read_bytes()).hexdigest(), 1)
