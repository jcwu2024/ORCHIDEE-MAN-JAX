"""Archive-free checks for causal decoding of the root diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.daily_decode_probe import bulk_readout, root_history, split_light


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_all_dry_carries_numeric_weights_and_lost_layers_cannot_return():
    initial = jnp.array([0.2, 0.7, 0.1, 0.0])
    availability = jnp.array([[0, 0, 0, 1], [1, 3, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1]])
    result = root_history(initial, availability)
    np.testing.assert_allclose(result, [initial, [0.25, 0.75, 0, 0], [0.25, 0.75, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]])
    np.testing.assert_array_equal(root_history(jnp.zeros(4), availability), 0)


def test_exact_wilt_has_same_clip_tangent_as_active_layer_until_next_step():
    initial = jnp.array([0.5, 0.5])

    def weights(x):
        factors = jnp.stack([jnp.clip(x, 0.0, 1.0), jnp.ones_like(x)], axis=1)
        return root_history(initial, factors)

    # The layer on the boundary is included in this step's normalization.
    # jnp.clip gives the boundary half the one-sided derivative in JAX.
    values, grads = jax.jvp(weights, (jnp.zeros(2),), (jnp.ones(2),))
    np.testing.assert_array_equal(values, [[0, 1], [0, 1]])
    np.testing.assert_allclose(grads, [[0.5, -0.5], [0.0, 0.0]])


def test_first_bit_wins_and_last_bit_still_breaks_ties():
    initial = jnp.ones(3) / 3
    f = jnp.ones((48, 3)).at[0, 0].set(0).at[-1, 1].set(0)
    result = root_history(initial, f)
    np.testing.assert_array_equal(result[-1], [0, 0, 1])
    np.testing.assert_array_equal(result[:47], np.tile([0, 0.5, 0.5], (47, 1)))
    g = f.at[15:, 1:].set(0)
    np.testing.assert_array_equal(root_history(initial, g)[:15], result[:15])
    np.testing.assert_array_equal(root_history(result[14], f[15:]), result[15:])
    with pytest.raises(ValueError, match="one x64 day"):
        root_history(initial, jnp.ones((49, 3)))


def test_reverse_mode_through_dry_steps_and_handoff():
    initial = jnp.array([0.1, 0.9])
    factors = jnp.array([[0.2, 0.3], [0.0, 0.0], [0.0, 0.0], [0.8, 0.6]])

    def whole(f):
        return root_history(initial, f)[:, 0].sum()

    def split(f):
        first = root_history(initial, f[:2])
        return first[:, 0].sum() + root_history(first[-1], f[2:])[:, 0].sum()

    expected = jnp.array([[3.6, -2.4], [0.0, 0.0], [0.0, 0.0], [0.6 / 1.4**2, -0.8 / 1.4**2]])
    for loss in (whole, split):
        np.testing.assert_allclose(jax.grad(loss)(factors), expected, atol=1e-12)


def test_diagnostics_and_tangent_match_stepping_under_dry_flags():
    from research.monthly_coarse_graining.interface_water_cost import paths

    dz = np.r_[0.0, 2.0 ** np.arange(10)] * (2000 / 1023)
    zz = np.cumsum(dz)
    rng = np.random.default_rng(36)
    roots = jnp.full((2, 11), 1 / 11)
    moisture = jnp.array(rng.uniform(0.05, 0.069, size=(2, 48, 11)))
    flags = jnp.array(rng.integers(0, 2, size=(2, 48)), dtype=jnp.float64)
    tangent = jnp.array(rng.normal(size=moisture.shape))

    def call(fn):
        return jax.jvp(lambda x: fn(x, roots, moisture, flags, tangent), (1.0,), (1.0,))

    ref = call(paths(dz, zz)[1])
    got = call(bulk_readout(dz))
    for expected, value in zip(jax.tree.leaves(ref), jax.tree.leaves(got), strict=True):
        np.testing.assert_allclose(value, expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_array_equal(got[0][0].us[flags > 0], 0)


def test_half_day_timing_and_disjoint_light_rejection():
    early, late = split_light(np.array([[0, 1, 2, 0], [1, 1, 1, 0], [1, 1, 1, 1]]))
    np.testing.assert_array_equal(early, [[0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]])
    np.testing.assert_array_equal(late, [[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    with pytest.raises(ValueError, match="daylight"):
        split_light(np.array([[1, 0, 1, 0]]))
