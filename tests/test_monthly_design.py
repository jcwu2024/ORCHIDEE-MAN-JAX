"""Test the research contrasts without accessing station outputs or changing parameters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.long_window_probe import cuts, objective
from research.monthly_coarse_graining.within_month import describe


def test_response_totals_allow_cancellation():
    delta = np.r_[np.zeros(1), np.ones(14), -np.ones(16)]
    result = describe(delta)
    assert (result["early"], result["late"], result["net"], result["absolute"]) == (14, -16, -2, 30)
    assert (result["peak_cumulative"], result["minimum_cumulative"]) == (14, -2)
    with pytest.raises(ValueError):
        describe(delta[:-1])


def test_gradient_boundaries_preserve_partial_end_group():
    np.testing.assert_array_equal(np.flatnonzero(cuts(43, 10)), [10, 20, 30, 40])
    assert not cuts(43, 43).any()
    assert cuts(43, 1).sum() == 42
    with pytest.raises(ValueError):
        cuts(43, 0)


def test_identical_months_with_different_spans_and_correct_full_gradient():
    with jax.enable_x64():
        w = dict(
            w0=jnp.zeros((1, 2)),
            b0=jnp.zeros(2),
            w1=jnp.zeros((2, 2)),
            b1=jnp.zeros(2),
            w2=jnp.zeros((2, 3)),
            b2=jnp.zeros(3),
        )
        initial = jnp.array(
            [180.0, 200, 340, 380, 720, 100, 3, 0, 72, 14, 105, 21, 2.9, 160, 330, 490, 835, 0.24, 0.22, 0.19, 0.35]
        )
        p = jnp.array([0.24, 15, 0.03, 60])
        x = jnp.tile(jnp.array([0.0, 12.0, 24.0, 25.0]), (2, 365, 1))
        target = jnp.zeros((24, 4))

        def score(b, flags):
            return objective(dict(w, b2=w["b2"].at[0].set(b)), initial, p, x, target, jnp.ones(4), flags)

        derivative = jax.jit(jax.value_and_grad(score, has_aux=True))
        (v, y), g = derivative(0.0, cuts(2, 2))
        (u, z), local = derivative(0.0, cuts(2, 1))
        np.testing.assert_array_equal(y, z)
        assert v == u and abs(g - local) > 1e-5
        h = 1e-6
        a = derivative(h, cuts(2, 2))[0][0]
        b = derivative(-h, cuts(2, 2))[0][0]
        np.testing.assert_allclose(g, (a - b) / (2 * h), rtol=1e-5)
