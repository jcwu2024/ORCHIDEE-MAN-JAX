"""Analytic checks of the streamed reduction and the adjoint at block boundaries."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_joint
from research.monthly_coarse_graining import training_stream as stream


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64(True):
        yield


def test_sparse_profile_denominator_is_global_even_across_dry_blocks():
    profile = np.array([0.0, 0.0, 1.0, 0.0, 2.0, 3.0])[:, None, None]
    target = SimpleNamespace(end=SimpleNamespace(shumdiag=profile))
    w = stream.reductions(target, 2)
    np.testing.assert_array_equal(w[:, 7], [0.0, 1.0 / 3, 2.0 / 3])
    np.testing.assert_allclose(w.sum(0), 1.0)
    profile.fill(0.0)
    assert (stream.reductions(target, 2)[:, 7] == 0.0).all()
    with pytest.raises(ValueError):
        stream.reductions(target, 4)


def test_global_carbon_vjp_preserves_cross_year_flux_and_endpoint_scales():
    obs = jnp.asarray(np.random.default_rng(3).normal(size=(730, 6)))
    ref = jnp.arange(730 * 6, dtype=jnp.float64).reshape(730, 6) / 500.0
    d, parts, stats = stream.carbon(obs, ref, 0.0)
    expected = jax.grad(lambda x: daily_joint.carbon_terms(x, ref).mean())(obs)
    np.testing.assert_allclose(d, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(parts, daily_joint.carbon_terms(obs, ref), atol=1e-13, rtol=0)
    np.testing.assert_array_equal(stats[2:4], obs[-1, 2:4])


def test_full_adjoint_includes_first_memory_and_ignores_discrete_state():
    p = jnp.array(0.72)

    def begin(q):
        return (q * q, jnp.asarray(True), jnp.array(0))

    def evolve(q, s):
        return (q * s[0] + 1, ~s[1], s[2] + 1)

    def total(q):
        x = evolve(q, begin(q))
        y = evolve(q, x)
        return x[0] ** 2 + y[0] ** 2

    def local(q, s, bar):
        x = evolve(q, s)
        return x[0] ** 2 + stream.dot_state(x, bar)

    adj = jax.grad(local, argnums=(0, 1), allow_int=True)
    x = begin(p)
    y = evolve(p, x)
    g2, carry = adj(p, y, (0.0, False, 0))
    g1, carry = adj(p, x, carry)
    g0 = jax.grad(lambda q: stream.dot_state(begin(q), carry))(p)
    assert abs(float(g0)) > 1
    np.testing.assert_allclose(g0 + g1 + g2, jax.grad(total)(p), rtol=0, atol=1e-12)


def test_short_final_block_is_not_silently_padded():
    x = dict(obs=np.arange(365), pairs=np.arange(730).reshape(365, 2))
    assert stream.slice_time(x, 4, 73)["obs"][0] == 292
    np.testing.assert_array_equal(stream.slice_time(x, 4, 73)["pairs"][-1], x["pairs"][-1])
