"""Small deterministic tests for the saved local diagnostic."""

import numpy as np
import pytest

from research.monthly_coarse_graining import null_projection as projection


def test_nominal_orthogonal_projection_and_direction():
    design = np.r_[np.eye(4), np.zeros((1, 4))]
    r = np.array([1.0, 2.0, 0.0, 0.0, 2.0])
    final = np.array([-0.1, -0.2, 0.0, 0.0])
    bounds = np.array([[0.8, 0.5, 0.8, 0.7], [1.2, 1.5, 1.2, 1.3]])
    result = projection.local_projection(r, design, final, bounds)
    np.testing.assert_allclose(result["linear_delta"], [-1.0, -2.0, 0.0, 0.0])
    assert result["projected_energy"] == pytest.approx(5)
    assert result["remaining_energy"] == pytest.approx(4)
    assert result["explained_fraction"] == pytest.approx(5 / 9)
    assert result["initial_half_squared_cost"] == pytest.approx(4.5)
    assert result["initial_gradient_inf"] == pytest.approx(2)
    assert result["cosine_linear_to_final"] == pytest.approx(1)
    assert result["rank"] == 4 and not result["linear_q_within_bounds"]
    assert projection.cosine(final, -final) == pytest.approx(-1)


def test_whitening_and_prior_augmentation():
    y = np.zeros(78)
    residual = y.copy()
    residual[0:2] = [3.0, 4.0]
    sigma = np.full(78, 2.0)
    jac = np.zeros((78, 4))
    jac[0, 0] = 2.0
    jac[1, 1] = 2.0
    prior = np.full(4, 0.5)
    lower = np.diag(np.r_[3.0, 2.0, np.ones(76)])
    delta = np.array([-0.3, -0.2, 0.0, 0.0])
    result = projection.diagnose(
        residual * sigma,
        jac,
        y,
        sigma,
        dict(main=delta, metric=delta),
        lower,
        prior,
        np.array([[0, 0, 0, 0], [2, 2, 2, 2]]),
    )
    nominal, whitened, augmented = (
        result[key] for key in ("nominal", "whitened_observation_only", "whitened_with_prior")
    )
    np.testing.assert_allclose(nominal["linear_delta"], [-3.0, -4.0, 0.0, 0.0])
    np.testing.assert_allclose(whitened["linear_delta"], nominal["linear_delta"])
    expected = np.array([-3 / 37, -4 / 17, 0.0, 0.0])
    np.testing.assert_allclose(augmented["linear_delta"], expected)
    assert nominal["explained_fraction"] == pytest.approx(1)
    assert whitened["explained_fraction"] == pytest.approx(1)
    assert augmented["initial_energy"] == pytest.approx(5)  # zero prior residual at q=1
    assert augmented["initial_energy"] == whitened["initial_energy"]
    assert augmented["initial_gradient_inf"] == whitened["initial_gradient_inf"]
    assert augmented["rank"] == 4 and whitened["rank"] == 2
    data_left = (1 + expected[0] / 3) ** 2 + (2 + expected[1] / 2) ** 2
    prior_energy = np.sum((expected / prior) ** 2)
    assert augmented["explained_fraction"] == pytest.approx(1 - (data_left + prior_energy) / 5)
    assert result["observation_energy_reduction_at_augmented_delta"]["whitened"] == pytest.approx(1 - data_left / 5)


def test_zero_residual_and_rank_deficiency():
    a = np.zeros((5, 4))
    a[0, :2] = [1.0, 1.0]
    bounds = np.array([[0, 0, 0, 0], [2, 2, 2, 2]])
    rank_one = projection.local_projection(np.array([2.0, 0, 0, 0, 0]), a, np.ones(4), bounds)
    assert rank_one["rank"] == 1 and rank_one["condition"] is None
    np.testing.assert_allclose(rank_one["linear_delta"], [-1, -1, 0, 0])
    zero = projection.local_projection(np.zeros(5), a, np.zeros(4), bounds)
    assert zero["explained_fraction"] is None and zero["cosine_linear_to_final"] is None
    np.testing.assert_array_equal(zero["linear_delta"], np.zeros(4))
    outside = projection.local_projection(np.array([0.0, 1, 0, 0, 0]), a, np.ones(4), bounds)
    assert outside["explained_fraction"] == 0.0 and outside["cosine_linear_to_final"] is None


def test_initial_history_detects_wrong_scale_or_gradient():
    calculated = dict(initial_half_squared_cost=2.0, initial_gradient_inf=3.0)
    first = dict(q=[1.0] * 4, cost=2.0, grad_inf=3.0)
    item = dict(diagnostics=dict(history=[first]))
    audit = dict(solver=dict(initial_cost=2.0))
    check = projection.initial_check(calculated, item, audit)
    assert check["absolute_cost_difference"] == check["absolute_grad_inf_difference"] == 0.0
    first["grad_inf"] += 1
    with pytest.raises(AssertionError):
        projection.initial_check(calculated, item, audit)
