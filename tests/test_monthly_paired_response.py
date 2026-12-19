"""Tests of the same-station intervention objective and the sampling plan."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import paired_fit as pairs
from research.monthly_coarse_graining import paired_response as response


def test_common_error_cancels_and_growth_endpoints_are_not_daily_means():
    with jax.enable_x64(True):
        observed = jnp.ones((2, 365, 6), dtype=jnp.float64)
        np.testing.assert_array_equal(response.carbon_change(observed + 2.0, observed), [0, 0])
        y = observed.at[1, :, 0].add(0.05).at[1, 364, 2].add(0.05)
        y = y.at[0, 1, 2].add(80.0)
        np.testing.assert_allclose(response.carbon_change(y, observed), [0.5 / 4, 0.5 / 2], rtol=1.0e-12)
        with pytest.raises(ValueError):
            response.carbon_change(observed[:, :1], observed[:, :1])


def test_parameter_response_gradient_matches_two_sided_change():
    with jax.enable_x64(True):
        truth = jnp.ones((2, 365, 6), dtype=jnp.float64)

        def f(x):
            return response.carbon_change(truth.at[1, :, 1].add(x), truth).sum()

        x, h = 0.012, 1e-5
        g = jax.grad(f)(x)
        np.testing.assert_allclose(g, (f(x + h) - f(x - h)) / (2 * h), rtol=1e-9)
        assert float(g) > 0


def test_supply_response_sign_uses_soft_supervision_only():
    q = jnp.zeros((2, 5, 48))
    truth = q.at[1].set(1)

    def f(x):
        return response.water_change(q.at[1].set(x), q + 1, truth).mean()

    assert float(jax.grad(f)(0.0)) < 0 and float(f(4.0)) < float(f(-4.0))


def test_training_directions_and_schedule():
    plan = list(pairs.paired_steps(["a", "b"], ["b"], 8, 17, 2))
    assert plan == list(pairs.paired_steps(["a", "b"], ["b"], 8, 17, 2))
    all_pairs = [key for _, batch in plan for key in batch]
    assert len(all_pairs) == 72 and not any(key[1].startswith("mixed") for key in all_pairs)
    for name in pairs.directions.ARMS:
        if name != "base":
            assert all_pairs.count(("b", name)) == 1 and ("a", name) not in all_pairs
    assert all_pairs.count(("a", "vc90")) == 8
