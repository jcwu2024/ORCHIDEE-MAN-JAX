"""Synthetic complete first-day and continuation checks for the D3 hybrids."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_monthly_compact_exchange as exchange_cases
from jax.experimental import checkify

from research.monthly_coarse_graining import (
    bridge_origin_loss,
    compact_carbon,
    daily_joint,
    large_boundary,
    large_loss,
    large_model,
    projection_fit,
)
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining.compact_driver import Atmosphere, Days
from research.monthly_coarse_graining.compact_prepare import Column, Fast, Site

template = exchange_cases.template


class Soil(NamedTuple):
    mc: object
    roots: object
    us: object


class Water(NamedTuple):
    soil: Soil
    store: object


class Thermal(NamedTuple):
    stempdiag: object


class Heat(NamedTuple):
    njsc: object
    veget_max: object


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def inputs(template, n=4):
    # Source C3 parameters from the existing portable unit fixture, and
    # an empty synthetic PFT14 column with its distinct initial root support.
    cold_roots = jnp.r_[0.0, 1.0 + 2.79e-10, jnp.zeros(9)]
    annual_roots = jnp.r_[0.0, jnp.ones(10) / 10]
    soil = Water(Soil(jnp.full(11, 0.3), cold_roots, jnp.zeros(11)), jnp.asarray(0.0))
    thermal = Thermal(jnp.full((1, 11), 298.15))
    fast = Fast(soil, thermal, None, jnp.array(298.15), jnp.array(0.014), jnp.array(25.0), jnp.array(0.0))
    plant = compact_carbon.CompactCarbonState(
        jnp.zeros(21),
        jnp.array(0.0),
        jnp.zeros(11),
        jnp.zeros(11),
        jnp.array(300.0),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(30.0),
        jnp.array(1.0),
        jnp.array(True),
    )
    column = Column(fast, plant, jnp.array(0.9), jnp.array(0))
    seed = jnp.array(
        [30.0, 25.0, 15.0, 40.0, 15.0, 30.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    diaglev = np.linspace(0.01, 2.0, 11)
    site = Site(
        None,
        Heat(jnp.array([2]), jnp.array([[0.0, 1.0]])),
        None,
        template,
        compact_carbon.geometry_from_diaglev(diaglev),
        annual_roots,
        jnp.array(2.45),
        jnp.array(0.8),
        jnp.full((1, 584), -0.03),
        jnp.asarray(np.r_[0.0, diaglev]),
        jnp.ones((1, 14)),
        dict(
            control_inudate_min=0.15,
            agb_agr_ven_all_st=100.0,
            agb_agr_ven_all_pn=100.0,
            h_agr_max_st=5.0,
            h_agr_max_pn=1.0,
        ),
        {},
    )

    def v(x):
        return jnp.full((n, 48), x)

    sunlight = v(500.0).at[:, 16:32].set(0.0)
    air = Atmosphere(
        v(2.0), v(10.0), v(1.0), v(0.5), v(0.012), v(298.0), v(1005.0), v(0.0), v(380.0), sunlight, v(375.0)
    )
    met = jnp.zeros((n, 48, 13))
    year = jnp.arange(n) % (365 if n >= 365 else 2) == 0
    days = Days(air, met, year, 48 * jnp.arange(1, n + 1))
    norm = net.Norm(
        net.Scale(jnp.zeros(13).at[-1].set(375.0), jnp.ones(13)),
        net.Scale(jnp.float64(0.0), jnp.float64(0.001)),
        net.Scale(jnp.full(11, 295.0), jnp.ones(11)),
    )
    return norm, site, column, jnp.array([65.0, 0.03, 0.25, 40.0]), seed, days


def subset(days, start, end):
    return jax.tree.map(lambda a: a[start:end], days)


@pytest.mark.parametrize("architecture", large_boundary.ARCHITECTURES)
def test_unroll_and_chunked_continuation_agree_across_a_root_reset(template, architecture):
    p = large_boundary.initialize(architecture)
    norm, site, column, params, seed, days = inputs(template)

    def unroll(p, dates, *, signed=True, trace=True, remat=True):
        return large_loss.unroll(p, norm, site, column, params, seed, dates, signed=signed, trace=trace, remat=remat)

    err, (end, (daily, pred)) = jax.jit(checkify.checkify(unroll))(p, days)
    err.throw()
    np.testing.assert_array_equal(daily.clock, days.end_clock)
    np.testing.assert_array_equal(daily.obs[0, jnp.array([0, 1, 4, 5])], 0.0)
    np.testing.assert_array_equal(daily.active[0], 0)
    assert daily.obs[0, 2] > 0 and daily.obs[0, 3] > 0 and end.plant.lai > 0
    assert np.all(np.asarray(daily.carbon.valid))
    np.testing.assert_allclose(daily.carbon.balance, 0.0, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(pred.roots[:2, 2:], 0.0)
    assert np.all(np.asarray(pred.roots[2:, 2:]) > 0.0)
    np.testing.assert_allclose(end.humrel, pred.end.humrel[-1, -1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(end.qsurf, pred.end.qsurf[-1, -1], atol=1e-12, rtol=0)
    assert end.clock == 192

    err, (first, (first_day, first_pred)) = checkify.checkify(unroll)(p, subset(days, 0, 1))
    err.throw()
    np.testing.assert_allclose(first_day.obs[0], daily.obs[0], atol=1e-12, rtol=0)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a[0], b[0], atol=1e-12, rtol=0), first_pred, pred)
    # Exercise continuation from an existing state with re-encoding and no teacher input.
    err, (tail_end, (later, later_pred, _)) = checkify.checkify(
        lambda: large_model.hybrid_continue(site, first, params, subset(days, 1, 4), p, norm, remat=False, trace=True)
    )()
    err.throw()
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-8, rtol=0), end, tail_end)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a[1:], b, atol=1e-8, rtol=0), daily, later)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a[1:], b, atol=1e-8, rtol=0), pred, later_pred)
    if large_boundary.is_original(p):
        err, actual = checkify.checkify(bridge_origin_loss.unroll)(p, norm, site, column, params, seed, days)
        err.throw()
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-8, rtol=0), actual, (end, (daily, pred)))
    else:
        err, plain = checkify.checkify(lambda: unroll(p, days, trace=False, remat=False))()
        err.throw()
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-8, rtol=0), plain, (end, daily))
        broken = days._replace(end_clock=days.end_clock.at[-1].add(48))
        err, _ = checkify.checkify(unroll)(p, broken)
        assert "non-consecutive source clock" in err.get()


@pytest.mark.parametrize("architecture", ("wide", "lstm"))
def test_signed_branch_and_strict_rejection(template, architecture):
    p = large_boundary.initialize(architecture)
    norm, site, column, params, seed, days = inputs(template)
    err, (state, _) = checkify.checkify(large_loss.unroll)(p, norm, site, column, params, seed, subset(days, 0, 1))
    err.throw()
    # Low, positive light keeps the source C3 path active while producing
    # negative assimilation. Sufficient carried reserve makes the signed
    # stock debit admissible.
    state = state._replace(plant=state.plant._replace(carbon=state.plant.carbon.at[7].set(40.0)))
    day = subset(days, 1, 2)
    day = day._replace(air=day.air._replace(swdown=jnp.full_like(day.air.swdown, 0.001)))

    def forecast(signed):
        return large_model.hybrid_continue(site, state, params, day, p, norm, signed=signed, trace=False)

    err, (end, records) = checkify.checkify(lambda: forecast(True))()
    err.throw()
    assert records.obs[0, 0] < 0.0 and records.carbon.valid[0] and end.plant.carbon[7] < 40.0
    np.testing.assert_allclose(records.carbon.balance, 0.0, atol=1e-8, rtol=0)
    err, _ = checkify.checkify(lambda: forecast(False))()
    assert "unsupported plant transition" in err.get()


@pytest.mark.parametrize("architecture", ("wide", "lstm"))
def test_autonomous_parameter_jvp_matches_finite_difference(template, architecture):
    p = large_boundary.initialize(architecture)
    norm, site, column, params, seed, days = inputs(template)

    def terminal(q):
        end, daily = large_loss.unroll(p, norm, site, column, q, seed, days, trace=False)
        return jnp.r_[daily.obs[:, :4].reshape(-1), end.memory[:4]]

    direction = jnp.array([0.1, 0.0001, 0.001, 0.1])
    err, (value, tangent) = jax.jit(checkify.checkify(lambda q: jax.jvp(terminal, (q,), (direction,))))(params)
    err.throw()
    assert np.isfinite(value).all() and np.isfinite(tangent).all()
    assert np.linalg.norm(tangent) > 0.0
    eps = 1e-4
    checked = checkify.checkify(terminal)
    err, plus = checked(params + eps * direction)
    err.throw()
    err, minus = checked(params - eps * direction)
    err.throw()
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * eps), atol=1e-7, rtol=1e-5)


def test_full_year_objective_reuses_all_15_terms(template):
    p = large_boundary.initialize("lstm")
    norm, site, column, params, seed, days = inputs(template, n=365)
    err, (_, (daily, pred)) = jax.jit(checkify.checkify(large_loss.unroll))(p, norm, site, column, params, seed, days)
    err.throw()
    target = daily_joint.Target(daily.obs, pred.end, pred.moisture, pred.roots)
    err, (loss, (parts, stats)) = jax.jit(checkify.checkify(large_loss.objective))(
        p, norm, site, column, params, seed, days, target
    )
    err.throw()
    expected, (components, original_stats) = projection_fit.original(daily, pred, target, norm)
    np.testing.assert_allclose(loss, expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(parts, components, atol=1e-8, rtol=0)
    np.testing.assert_allclose(stats[:8], original_stats, atol=1e-8, rtol=0)
    assert parts.shape == (15,) and stats.shape == (9,)


@pytest.mark.parametrize("architecture", ("wide", "lstm"))
def test_recomputed_autonomous_weight_gradient_matches_unrecomputed_jvp(template, architecture):
    from research.monthly_coarse_graining import checked_fit

    p = large_boundary.initialize(architecture)
    norm, site, column, params, seed, days = inputs(template)

    def objective(weights, *, remat=True):
        _, (daily, pred) = large_loss.unroll(weights, norm, site, column, params, seed, days, remat=remat)
        return daily.obs[:, :4].mean() + pred.moisture.mean() + pred.logit.mean()

    reverse = jax.jit(checkify.checkify(jax.value_and_grad(checked_fit.preserve_checks(objective))))
    err, (value, grad) = reverse(p)
    err.throw()
    assert np.isfinite(value) and all(np.isfinite(g).all() for g in jax.tree.leaves(grad))
    direction = jax.tree.map(lambda a: jnp.full_like(a, 0.01), p)
    dot = sum(jnp.vdot(g, d) for g, d in zip(jax.tree.leaves(grad), jax.tree.leaves(direction), strict=True))

    def jvp(weights):
        return jax.jvp(lambda q: objective(q, remat=False), (weights,), (direction,))

    err, (other_value, tangent) = jax.jit(checkify.checkify(jvp))(p)
    err.throw()
    assert np.isfinite(tangent) and abs(tangent) > 0.0
    np.testing.assert_allclose(value, other_value, atol=1e-10, rtol=0)
    np.testing.assert_allclose(dot, tangent, atol=1e-7, rtol=1e-7)
