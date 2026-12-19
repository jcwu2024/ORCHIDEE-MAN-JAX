import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.daily_evap import split


def scalar_source(ae, limit, fraction, bare):
    """Independent scalar transcription of the source branching and order."""
    result = []
    for lim, value in zip(limit, bare, strict=True):
        if ae > 1e-8:
            if lim > 1e-8:
                ae = value * lim / lim
            else:
                ae = 0.0 if ae > 1000.0 * ae else ae * value / ae
        elif fraction > 1e-8:
            ae = value * lim / lim if lim > 1e-8 else value * fraction / fraction
        result.append(ae)
    return np.asarray(result)


@pytest.mark.parametrize("initial,fraction", [(0.0, 0.0), (-0.2, 0.0), (0.4, 0.0), (0.0, 0.25)])
def test_source_gates_and_signed_values(initial, fraction):
    limit = np.tile(np.array([0.0, 1e-8, 0.3, -0.1]), 12)
    bare = np.tile(np.array([-0.02, 0.4, 0.0, 1e-8]), 12)
    h = np.tile(np.array([0.0, 1e-8, 1.00001e-8, 0.4]), 12)
    tr = np.tile(np.array([-0.1, 0.3, -0.2, 0.4]), 12)
    actual, uptake = split(initial, limit, fraction, bare, h, tr)
    np.testing.assert_array_equal(actual, scalar_source(initial, limit, fraction, bare))
    np.testing.assert_array_equal(uptake, np.where(h > 1e-8, tr, 0.0))


def test_day_seam_and_unsafe_shortcut():
    z, positive = np.zeros(48), np.ones(48)
    first, _ = split(-0.1, z, 0.0, positive, positive, positive)
    second, _ = split(first[-1], z, 0.0, positive, positive, positive)
    np.testing.assert_array_equal(first, np.full(48, -0.1))
    np.testing.assert_array_equal(second, first)
    assert not np.array_equal(first, positive)


def test_directional_derivatives_agree_away_from_gates():
    limit = jnp.full((48,), 0.2)
    bare = jnp.full((48,), 0.1)
    h = jnp.full((48,), 0.5)
    tr = jnp.full((48,), 0.2)
    x = (jnp.asarray(0.1), limit, jnp.asarray(0.4), bare, h, tr)
    d = jax.tree.map(lambda y: jnp.full_like(y, 0.001), x)

    def f(*args):
        a, b = split(*args)
        return jnp.concatenate((a, b))

    y, tangent = jax.jvp(f, x, d)
    _, back = jax.vjp(f, *x)
    grad = back(jnp.ones_like(y))
    dot = sum(jnp.vdot(a, b) for a, b in zip(grad, d, strict=True))
    assert np.isfinite(tangent).all() and all(np.isfinite(g).all() for g in grad)
    np.testing.assert_allclose(tangent.sum(), dot, atol=1e-11, rtol=1e-11)
