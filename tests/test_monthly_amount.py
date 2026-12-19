import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.amount_fit import illuminated


def test_illumination_uses_previous_emission_and_calendar_month():
    z = jnp.zeros((730, 48))
    # New Year's first step and the following dawn in the new calendar month.
    truth = z.at[364, -1].set(0.6).at[365, 5].set(0.2).at[366, 1].set(0.1)
    light = z.at[365, 0].set(30.0).at[365, 6].set(70.0).at[366, 2].set(22.0)
    pred = z.at[364, -1].set(0.4).at[365, 5].set(0.1).at[366, 1].set(0.4)
    val = illuminated(pred, truth, light)
    expected = [0.5 * (0.04 + 0.01 + 0.09) / 3 / 0.2**2, 0.5 * (0.15**2 + 0.3**2) / 2 / 0.15**2, 0.0]
    np.testing.assert_allclose(val, expected, atol=1e-15)
    g = jax.grad(lambda y: illuminated(y, truth, light).sum())(pred)
    assert np.count_nonzero(g) == 3 and g[364, -1] < 0 and g[366, 1] > 0


def test_dark_and_unsupplied_and_unused_last_have_no_amount_gradient():
    z = jnp.zeros((365, 48))
    pred = jnp.full_like(z, 0.5)
    ref = z.at[0, 0].set(1.0e-8).at[1, 1].set(0.7).at[-1, -1].set(0.2)
    light = z.at[0, 0].set(35.0).at[0, 1].set(8.0)
    value, jac = jax.value_and_grad(lambda y: illuminated(y, ref, light).sum())(pred)
    np.testing.assert_array_equal(jac, z)
    assert value == 0
    with pytest.raises(ValueError):
        illuminated(z[:-1], z[:-1], z[:-1])


def test_monthly_errors_do_not_cancel_across_boundary():
    z = jnp.zeros((365, 48))
    pred = z.at[30, 0].set(0.3).at[31, 0].set(0.1)
    truth = z.at[30, 0].set(0.2).at[31, 0].set(0.2)
    lit = z.at[30, 1].set(5.0).at[31, 1].set(5.0)
    parts = illuminated(pred, truth, lit)
    np.testing.assert_allclose(parts, 0.005 / np.square([0.20, 0.15, 0.10]), rtol=1e-12)
