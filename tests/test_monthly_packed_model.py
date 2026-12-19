from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import packed_compare as compare
from research.monthly_coarse_graining import packed_model as packed
from research.monthly_coarse_graining import rooted_boundary as rooted
from research.monthly_coarse_graining import rooted_model


def decoder_inputs():
    p = rooted.initialize(seed=17, width=8, memory=12)
    scale = net.Scale(jnp.asarray(0.0), jnp.asarray(1.0))
    norm = net.Norm(scale, scale, scale)
    rng = np.random.default_rng(715)
    memory = jnp.asarray(rng.normal(size=12))
    roots = jnp.r_[0.0, jnp.ones(10) / 10]
    features = jnp.asarray(rng.normal(size=8))
    code = net.Code(jnp.asarray(rng.normal(size=(48, 8))), jnp.asarray(rng.normal(size=24)))
    return p, norm, memory, roots, jnp.asarray(0.5), features, code, jnp.full(48, 0.01)


def assert_tree_close(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(np.asarray(x) == 0, np.asarray(y) == 0)


def test_decoder_forward_and_jvp_follow_original_without_mutation():
    with jax.enable_x64():
        args = decoder_inputs()
        original_uptake = rooted.uptake
        old = jax.jit(rooted.decode)(*args)
        new = jax.jit(packed.decode)(*args)
        assert_tree_close(old, new)
        direction = jnp.linspace(-0.01, 0.01, args[2].size)

        def derivative(fn):
            def call(m):
                return fn(args[0], args[1], m, *args[3:])

            return jax.jit(lambda m, v: jax.jvp(call, (m,), (v,)))(args[2], direction)

        assert_tree_close(*[derivative(fn) for fn in (rooted.decode, packed.decode)])
        assert rooted.uptake is original_uptake


def test_public_begin_encode_and_input_gate():
    assert packed.begin is rooted_model.begin and packed.encode is rooted_model.encode
    with pytest.raises(ValueError, match="four parameters"):
        packed.scan(None, None, jnp.ones(3), SimpleNamespace(end_clock=jnp.ones(1)), None, None)


def test_comparison_records_discrete_failures_and_first_index():
    a = {"x": np.array([1.0, 2.0]), "clock": np.array([48, 96])}
    b = {"x": np.array([1.0, 2.01]), "clock": np.array([48, 96])}
    evidence = compare.compare_fields(a, b)
    assert evidence["failures"] == 1
    assert evidence["fields"]["x"]["first_failure"] == [1]
    gate = {"supply": np.array([[True, False]])}
    changed = {"supply": np.array([[False, True]])}
    assert compare.compare_masks(gate, changed)["supply"] == {"changes": 2, "days": 1, "first_day": 1}


def test_matrix_comparison_detects_gradient_change():
    a = np.ones((78, 4))
    b = a.copy()
    b[4, 2] = -1
    result = compare.compare_matrix(a, b)
    assert result["failures_by_axis"] == [0, 0, 1, 0]
    assert result["sign_changes"] == [0, 0, 1, 0]
