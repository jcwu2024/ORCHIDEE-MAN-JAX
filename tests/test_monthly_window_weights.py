"""Check the analytic ratios against the actual carbon objective on synthetic arrays."""

import numpy as np
import pytest

from research.monthly_coarse_graining import window_weights as w


def test_scale_floor_and_positive_mask():
    obs = np.zeros((w.PREFIX * 4, 6))
    wet = np.ones((len(obs), 1))
    fields, profile = w.weight_diagnostic(obs, wet)
    assert all(r["quadratic"] == 0.25 and r["ratio"] == 1 for r in fields.values())
    assert profile["positive_weight"] == 0.25
    with pytest.raises(ValueError):
        w.weight_diagnostic(obs[: w.PREFIX], wet)


def test_prefix_cost_matches_the_original_huber_terms():
    import jax

    from research.monthly_coarse_graining.daily_joint import carbon_terms

    truth = np.ones((w.PREFIX * 4, 6))
    truth[w.PREFIX :, 0] = 2.0
    actual = truth.copy()
    actual[: w.PREFIX, 0] += 0.01
    scales, _ = w.weight_diagnostic(truth, truth)
    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64():
        short = np.asarray(carbon_terms(actual[: w.PREFIX], truth[: w.PREFIX]))
        long = np.asarray(carbon_terms(actual, truth))
    np.testing.assert_allclose(long[:3] / short[:3], scales["GPP"]["quadratic"], rtol=1e-10)
