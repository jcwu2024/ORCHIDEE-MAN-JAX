"""Source min gate, masks and signed-flux target reconstruction."""

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import diffuco as df
from research.monthly_coarse_graining import bare_target as target


def test_extract_unique_and_censored_source_limit():
    limit = jnp.array([0.0, 0.001, 0.3, 0.65, 0.9, 0.002, 1.0])
    b2 = jnp.array([0.0, 0.2, 0.1, 0.2, 0.05, 0.4, 0.0])
    b3 = jnp.array([0.0, 0.2, 0.3, 0.15, 0.1, 0.599, 0.0])
    veg = jnp.stack((jnp.zeros_like(b2), jnp.ones_like(b2)), axis=1)

    def pft(x):
        return jnp.stack((jnp.zeros_like(x), x), axis=1)

    beta = df.diffuco_bare_cwrr_beta(limit, pft(b2), pft(b3), veg).vbeta4
    energy = jnp.full_like(limit, 0.2)
    got = jax.jit(target.extract)(energy, 0.02, 0.01, b2 * energy, beta * energy, b3 * energy)
    expected = np.array([True, True, True, False, False, False, False])
    np.testing.assert_array_equal(got.valid, expected)
    np.testing.assert_array_equal(got.censored, ~expected)
    np.testing.assert_array_equal(got.eligible, True)
    np.testing.assert_allclose(got.limit[expected], limit[expected], atol=1e-14, rtol=0.0)
    np.testing.assert_array_equal(got.limit[~expected], 0.0)
    np.testing.assert_allclose(got.effective_bare, beta, atol=1e-14, rtol=0.0)
    assert np.all(np.asarray(got.effective_bare[~expected]) <= np.asarray(limit[~expected]) + 1e-14)


def test_signed_saturated_and_small_energy_rows_are_masked():
    energy = jnp.array([-0.02, 0.0, 1e-7, 0.05, 0.05, 0.05, 0.05, 0.05])
    qsatt = jnp.array([0.02, 0.02, 0.02, 0.01, 0.01, 0.01000000001, 0.02, 0.02])
    qair = jnp.array([0.01, 0.01, 0.01, 0.02, 0.01, 0.01, 0.01, 0.01])
    wet = jnp.array([-0.005, 0.0, 1e-8, 0.005, 0.005, 0.005, -0.005, 0.005])
    bare = jnp.array([-0.005, 0.0, 1e-8, 0.005, 0.005, 0.005, 0.005, -0.005])
    got = target.extract(energy, qsatt, qair, wet, bare, jnp.zeros_like(bare))
    np.testing.assert_array_equal(got.valid, False)
    np.testing.assert_array_equal(got.censored, False)
    np.testing.assert_array_equal(got.limit, 0.0)


def test_grid_floor_and_near_cap_are_separate_gates():
    energy = jnp.ones(5)
    bare = jnp.array([0.0, 0.0005, 0.002, 0.4, 0.5])
    wet = jnp.array([0.0, 0.0, 0.0, 0.2999999, 0.4])
    transp = jnp.array([0.0, 0.0, 0.0, 0.3, 0.2])
    got = target.extract(energy, 0.02, 0.01, wet, bare, transp)
    # All-zero post-COMB beta has unique limit zero on this source grid:
    # a positive limit >=1e-3 could never activate the tiny-beta clearing.
    np.testing.assert_array_equal(got.valid, [True, False, True, False, False])
    np.testing.assert_array_equal(got.censored, [False, False, False, True, False])
    np.testing.assert_array_equal(got.eligible, [True, True, True, True, False])


def test_mask_and_target_vectorize_source_half_hours():
    energy = jnp.full((2, 48), 0.02)
    bare = 0.3 * energy
    wet, tr = 0.1 * energy, 0.2 * energy
    qsat = jnp.full((2, 48), 0.02).at[1, 20].set(0.005)
    got = jax.jit(target.extract)(energy, qsat, 0.01, wet, bare, tr)
    expected = np.ones((2, 48), dtype=bool)
    expected[1, 20] = False
    np.testing.assert_array_equal(got.valid, expected)
    np.testing.assert_allclose(got.limit, np.where(expected, 0.3, 0.0), atol=1e-14, rtol=0.0)


def test_nonfinite_values_never_admit_a_target():
    energy = jnp.array([jnp.nan, jnp.inf, 0.02, 0.02, 0.02])
    qsatt = jnp.array([0.02, 0.02, jnp.nan, 0.02, 0.02])
    wet = jnp.array([0.0, 0.0, 0.0, jnp.nan, 0.0])
    bare = jnp.array([0.0, 0.0, 0.0, 0.0, jnp.inf])
    got = target.extract(energy, qsatt, 0.01, wet, bare, 0.0)
    np.testing.assert_array_equal(got.valid, False)
    np.testing.assert_array_equal(got.censored, False)
    np.testing.assert_array_equal(got.limit, 0.0)
