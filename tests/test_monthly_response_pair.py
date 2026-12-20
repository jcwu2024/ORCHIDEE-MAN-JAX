"""Lightweight tests of paired supervision, independent of live scientific archives."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import checked_fit, response_preflight, shared_score
from research.monthly_coarse_graining import response_pair as study


def test_complete_deterministic_schedule_and_nominal_weights():
    sites = [f"site-{i}" for i in range(29)]
    tasks = study.schedule(sites, 10, 17)
    assert len(tasks) == 1160 and tasks == study.schedule(sites, 10, 17)
    assert tasks != study.schedule(sites, 10, 43)
    for k in range(10):
        visits = Counter()
        for i in range(4):
            rows = tasks[k * 116 + i * 29 : k * 116 + (i + 1) * 29]
            assert all(e == k + 1 and len(p) == 1 for e, p in rows)
            assert sorted(p[0][0] for _, p in rows) == sorted(sites)
            for _, p in rows:
                name, arm = p[0]
                visits[name, arm] += 4
                visits[name, "base"] += 1
        assert visits == Counter({(name, arm): 4 for name in sites for arm in study.ARMS})
    for invalid in ([], ["a", "a"]):
        with pytest.raises(ValueError):
            study.schedule(invalid, 1, 17)


def test_independent_numpy_periods_and_shared_bias_cancellation():
    rng = np.random.default_rng(111)
    physical = rng.normal(1.1, 1.7, (2, 2190, 6))
    predicted = physical + rng.normal(size=physical.shape) * 7
    with jax.enable_x64():
        expected = response_preflight.reference_delta(predicted, physical)
        result = study.response_terms(jnp.asarray(predicted), jnp.asarray(physical))
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
        common = rng.normal(size=physical.shape[1:])
        np.testing.assert_allclose(
            study.response_terms(jnp.asarray(predicted + common), jnp.asarray(physical)), result, atol=1e-14, rtol=1e-12
        )
        np.testing.assert_allclose(
            study.response_terms(jnp.asarray(physical + common), jnp.asarray(physical)), 0, atol=1e-28
        )


def test_floors_calendar_huber_and_both_trajectories_differentiated():
    # No change in the Teacher. Residuals of 1/2 scale in February
    # and 2 scales at the final year-end must remain finite.
    with jax.enable_x64():
        original = jnp.zeros((2, 730, 6))
        trial = original.at[1, 31:59, 0].set(shared_score.FLOOR[0] * 0.5)
        trial = trial.at[1, 729, 2].set(2.0).at[1, 728, 3].set(5e4)
        losses = study.response_terms(trial, original)
        np.testing.assert_allclose(losses, [0.125 / 24, 0, 1.5 / 2, 0, 0, 0], atol=1e-15)
        g = np.asarray(jax.grad(lambda x: study.response_terms(x, original).sum())(trial))
        np.testing.assert_array_equal(g[0], -g[1])
        assert g[1, 729, 2] == 0.5 and g[1, 728, 3] == 0
        assert np.count_nonzero(g[1]) == 29
        np.testing.assert_allclose(g[1, 31:59, 0], 0.5 / (24 * 28 * shared_score.FLOOR[0]))
        np.testing.assert_array_equal(study.response_terms(original, original), 0)


@pytest.mark.parametrize("shape", [(2, 364, 6), (2, 365, 5), (2, 0, 6), (1, 365, 6), (365, 6)])
def test_invalid_trajectory(shape):
    with pytest.raises(ValueError, match="full noleap years"):
        study.response_terms(np.zeros(shape), np.zeros(shape))


def test_checks_on_second_arm_survive_differentiation():
    def raw(p, x):
        def one(v):
            checkify.check(v > 0, "nonpositive second sample")
            return p * v

        return jax.lax.map(one, x).sum()

    run = jax.jit(checkify.checkify(jax.value_and_grad(checked_fit.preserve_checks(raw))))
    err, (value, grad) = run(2.0, jnp.array([2.0, 3.0]))
    assert err.get() is None and value == 10 and grad == 5
    error, _ = run(2.0, jnp.array([2.0, -1.0]))
    assert "nonpositive" in error.get()
