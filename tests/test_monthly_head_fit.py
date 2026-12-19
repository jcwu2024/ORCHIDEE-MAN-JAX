"""Small checks on the allocation-moisture projection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import head_fit as head


def test_frozen_columns_have_exact_forward_but_keep_carried_state_gradient():
    p = dict(out=(jnp.arange(52.0).reshape((2, 26)), jnp.arange(26.0)), trunk=jnp.array(0.5))
    z0 = jnp.asarray(1.0)

    def original(p, z):
        w, b = p["out"]
        for _ in range(3):
            z = z * p["trunk"] + jnp.mean(w * z + b) / 100.0
        return z

    def masked(p, z):
        return original(head.projected(p), z)

    with jax.enable_x64():
        params = jax.tree.map(lambda v: jnp.asarray(v, dtype=jnp.float64), p)
        z0 = z0.astype(jnp.float64)
        a, (g, d) = jax.value_and_grad(original, argnums=(0, 1))(params, z0)
        b, (m, e) = jax.value_and_grad(masked, argnums=(0, 1))(params, z0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(d, e)
    assert float(g["trunk"]) != 0.0
    assert head.compare_trees(g, m)["nonzero"] == 33
    with pytest.raises(AssertionError):
        head.compare_trees(g, g)


def test_rooted_output_shape_is_not_accepted_as_a_direct_decoder():
    with pytest.raises(ValueError, match="decoder columns"):
        head.projected(dict(out=(jnp.zeros((24, 34)), jnp.zeros(34))))


def test_parameter_projection_rejects_detached_active_subtree():
    p = dict(out=(np.zeros((2, 26)), np.zeros(26)))
    with pytest.raises(ValueError, match="no active"):
        head.compare_trees(p, p)
