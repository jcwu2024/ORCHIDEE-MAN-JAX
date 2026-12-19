"""Source-signed GPP, reserve compensation and unchanged ordinary branch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import negative_gpp as candidate
from research.monthly_coarse_graining.leaf_tail_check import native_day, values


def sample(gpp, reserve=25.0):
    stock = jnp.ones(12).at[0].set(40.0).at[7].set(reserve)
    vector = jnp.concatenate((stock, jnp.array([6.0, 30.0, 220.0, 400.0, 800.0, 0.1, 0.2, 0.3, 0.4])))
    lai = 0.0153 * vector[0]
    s = carbon.CompactCarbonState(
        vector,
        jnp.asarray(0.8),
        jnp.full(11, 298.0),
        jnp.full(11, 0.8),
        jnp.asarray(298.0),
        lai,
        jnp.asarray(15.0),
        jnp.asarray(24.85),
        jnp.asarray(30.0),
        1 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    signed = jnp.zeros(48).at[5].set(gpp - 0.001).at[29].set(0.001)
    f = carbon.CompactCarbonForcing(
        signed, jnp.full(48, 298.0), jnp.full(48, 0.8), jnp.full((48, 11), 298.0), jnp.full((48, 11), 0.8)
    )
    p = jnp.array([50.0, 0.001, 0.2, 99.0])
    g = carbon.CarbonGeometry(jnp.full(11, 1 / 11), jnp.full(11, 1 / 11))
    return s, f, p, g


@pytest.mark.parametrize("reserve", [25.0, 1e-8])
def test_signed_reserve_source_and_closure(reserve):
    s, f, p, g = sample(-0.02, reserve)
    new, diag = candidate.carbon_step(s, f, p, g)
    want, stages = native_day(s, f, p, g, diag.resource)
    assert bool(diag.valid)
    assert not bool(carbon.carbon_step(s, f, p, g)[1].valid)
    np.testing.assert_allclose(diag.gpp, f.gpp.sum(), atol=1e-15, rtol=0)
    assert float(diag.gpp) < 0 and int(diag.negative_half_hours) == 1
    assert float(diag.resp_growth) == float(diag.available_carbon) == 0.0
    assert abs(float(diag.balance)) < 1e-10
    np.testing.assert_allclose(diag.npp, diag.gpp - diag.resp_maint, atol=1e-15, rtol=0)
    for k, v in values(new, diag).items():
        np.testing.assert_allclose(v, want[k], atol=1e-10, rtol=0.0, err_msg=k)
    if reserve == 1e-8:
        assert float(stages["npp_stock"][7]) == 1e-8
        assert float(diag.resp_maint) < 0.0
    else:
        assert float(stages["npp_stock"][7]) < reserve
        assert float(diag.resp_maint) > 0.0


@pytest.mark.parametrize("gpp", [0.0, 0.2])
def test_ordinary_path(gpp):
    state, forcing, params, geometry = sample(gpp)
    if gpp == 0.0:
        forcing = forcing._replace(gpp=jnp.zeros_like(forcing.gpp))
    old = jax.jit(carbon.carbon_step)(state, forcing, params, geometry)
    new = jax.jit(candidate.carbon_step)(state, forcing, params, geometry)
    assert bool(old[1].valid) and bool(new[1].valid)
    if gpp == 0.0:
        assert float(old[1].gpp) == float(new[1].gpp) == 0.0
    for x, y in zip(jax.tree.leaves(old), jax.tree.leaves(new), strict=True):
        np.testing.assert_array_equal(x, y)


def test_cancellation_preserves_source_fold_sign():
    # A mathematical cancellation is not guaranteed to be an exact zero
    # after the source seconds-based fold under x64 compilation.
    args = sample(0.0)
    old = jax.jit(carbon.carbon_step)(*args)[1]
    new = jax.jit(candidate.carbon_step)(*args)[1]
    assert bool(new.valid)
    assert np.sign(float(new.gpp)) == np.sign(float(old.gpp))
    assert float(new.gpp) == float(old.gpp)
    assert bool(old.valid) == (float(old.gpp) >= 0.0)


@pytest.mark.parametrize("reserve", [25.0, 1e-8])
def test_negative_gpp_conserves_tangent_through_reserve_and_credit(reserve):
    state, _, _, _ = sample(-0.02, reserve)
    parts = jnp.ones(12, dtype=state.carbon.dtype) * 0.01
    residence = 99.0

    def f(gpp):
        new, budget = candidate.negative_day(state.carbon, gpp, parts, jnp.asarray(0.8), jnp.array([0.2, residence]))
        return jnp.stack((new[7], budget.npp, budget.maintenance))

    center = jnp.asarray(-0.02)
    tangent = jax.jvp(f, (center,), (jnp.ones_like(center),))[1]
    _, back = jax.vjp(f, center)
    reverse = back(jnp.ones(3))[0]
    expected = [1 - 1 / (365 * residence), 1.0, 0.0] if reserve == 25.0 else [0.0, 0.0, 1.0]
    np.testing.assert_allclose(tangent, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(reverse, sum(expected), atol=1e-12, rtol=0)


@pytest.mark.parametrize("case", ["leaf", "heartwood", "water", "allocation", "nonfinite"])
def test_original_stock_and_forcing_gates(case):
    s, f, p, g = sample(-0.02)
    if case == "leaf":
        s = s._replace(carbon=s.carbon.at[0].set(1e-9), lai=jnp.asarray(1.53e-11))
    if case == "heartwood":
        s = s._replace(carbon=s.carbon.at[3].set(0.0))
    if case == "water":
        f = f._replace(vegstress=f.vegstress.at[1].set(1.1))
    if case == "allocation":
        p = p.at[2].set(0.81)
    if case == "nonfinite":
        f = f._replace(gpp=f.gpp.at[7].set(jnp.nan))

    def checked(a, b, c, d):
        new, diag = candidate.carbon_step(a, b, c, d)
        checkify.check(diag.valid, "unsupported daily plant transition")
        return new, diag

    error, (_, diag) = checkify.checkify(checked)(s, f, p, g)
    assert not bool(diag.valid)
    with pytest.raises(checkify.JaxRuntimeError, match="unsupported daily plant transition"):
        error.throw()
