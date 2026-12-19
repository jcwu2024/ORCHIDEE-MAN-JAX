"""Candidate near-leaf extension: source boundary, strict rejects and regular AD."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import compact_carbon as c
from research.monthly_coarse_graining import leaf_tail as t
from research.monthly_coarse_graining.leaf_tail_check import native_day, values


def sample(leaf, daily_gpp=0.0):
    stocks = jnp.ones(12).at[0].set(leaf).at[7].set(1e-8)
    carbon = jnp.concatenate(
        (stocks, jnp.array([6.0, 1600.0, 1620.0, 1640.0, 1700.0]), jnp.array([0.1, 0.2, 0.3, 0.4]))
    )
    lai = 0.0153 * leaf
    state = c.CompactCarbonState(
        carbon,
        jnp.asarray(0.8),
        jnp.full(11, 298.0),
        jnp.full(11, 0.8),
        jnp.asarray(298.0),
        jnp.asarray(lai),
        jnp.asarray(15.0),
        jnp.asarray(24.85),
        jnp.asarray(30.0),
        1 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    forcing = c.CompactCarbonForcing(
        jnp.full(48, daily_gpp / 48),
        jnp.full(48, 298.0),
        jnp.full(48, 0.8),
        jnp.full((48, 11), 298.0),
        jnp.full((48, 11), 0.8),
    )
    params = jnp.array([50.0, 0.001, 0.2, 99.0])
    geo = c.CarbonGeometry(jnp.full(11, 1 / 11), jnp.full(11, 1 / 11))
    return state, forcing, params, geo


@pytest.mark.parametrize("leaf", [1.01e-8, 0.99e-8, 1e-12])
def test_positive_depleted_leaf_matches_native_local_source(leaf):
    state, forcing, params, geo = sample(leaf)
    new, diag = t.carbon_step(state, forcing, params, geo)
    assert bool(diag.valid)
    assert 0.0 < float(new.carbon[0]) < 1e-8
    native, _ = native_day(state, forcing, params, geo, diag.resource)
    for name, value in values(new, diag).items():
        np.testing.assert_allclose(value, native[name], atol=1e-10, rtol=1e-10, err_msg=name)
    np.testing.assert_allclose(new.carbon[0], native["carbon"][0], atol=0.0, rtol=1e-12)
    assert abs(float(diag.balance)) < 1e-8
    assert not bool(c.carbon_step(state, forcing, params, geo)[1].valid)


@pytest.mark.parametrize(
    "case",
    [
        "zero",
        "negative_leaf",
        "negative_gpp",
        "positive_gpp",
        "invalid_water",
        "zero_heartwood",
        "empty_fraction",
        "unrepresented",
    ],
)
def test_unsupported_tail_retains_checked_failure(case):
    leaf = {"zero": 0.0, "negative_leaf": -1e-8, "unrepresented": 1e-200}.get(case, 0.99e-8)
    gpp = {"negative_gpp": -1e-7, "positive_gpp": 1e-7}.get(case, 0.0)
    state, forcing, params, geo = sample(leaf, gpp)
    if case == "invalid_water":
        forcing = forcing._replace(vegstress=forcing.vegstress.at[0].set(1.1))
    if case == "zero_heartwood":
        state = state._replace(carbon=state.carbon.at[3:5].set(0.0).at[10:12].set(0.0))
    if case == "empty_fraction":
        state = state._replace(carbon=state.carbon.at[17:].set(0.0))

    def checked(s, f, p, g):
        new, diag = t.carbon_step(s, f, p, g)
        checkify.check(diag.valid, "unsupported daily plant transition")
        return new, diag

    err, (_, diag) = checkify.checkify(checked)(state, forcing, params, geo)
    assert not bool(diag.valid)
    assert "unsupported daily plant transition" in err.get()
    with pytest.raises(checkify.JaxRuntimeError):
        err.throw()


def test_normal_path_value_and_physical_derivatives_remain_unchanged():
    state, forcing, params, geo = sample(40.0, daily_gpp=0.5)
    directions = jnp.eye(4)
    weights = jnp.arange(1.0, 22.0)

    def f(kernel, q):
        return kernel(state, forcing, params * q, geo)[0].carbon

    for q in (jnp.ones(4), jnp.array([0.9, 1.15, 0.9, 1.1]), jnp.array([1.1, 0.85, 1.1, 0.9])):
        old = jax.jit(lambda x: f(c.carbon_step, x))(q)
        new = jax.jit(lambda x: f(t.carbon_step, x))(q)
        np.testing.assert_allclose(new, old, atol=1e-10, rtol=0.0)
    q = jnp.ones(4)
    old_rows = jax.vmap(lambda v: jax.jvp(lambda x: f(c.carbon_step, x), (q,), (v,))[1])(directions)
    new_rows = jax.vmap(lambda v: jax.jvp(lambda x: f(t.carbon_step, x), (q,), (v,))[1])(directions)
    no = jax.grad(lambda x: weights @ f(c.carbon_step, x))(q)
    nn = jax.grad(lambda x: weights @ f(t.carbon_step, x))(q)
    np.testing.assert_allclose(new_rows, old_rows, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(nn, no, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(new_rows @ weights, nn, atol=1e-9, rtol=1e-9)
