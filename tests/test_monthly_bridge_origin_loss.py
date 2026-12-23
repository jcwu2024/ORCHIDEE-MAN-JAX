"""Small synthetic checks independent of cold station packets and physical rollouts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_origin_loss as origin
from research.monthly_coarse_graining import checked_fit, daily_fit, daily_joint, projection_fit
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary as decoder


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def normalizer():
    return net.Norm(
        net.Scale(jnp.zeros(13), jnp.ones(13)),
        net.Scale(jnp.float64(0.0), jnp.float64(0.001)),
        net.Scale(jnp.full(11, 295.0), jnp.ones(11)),
    )


def test_conditional_uses_cold_roots_first_and_keeps_canopy_year_flag():
    p, norm = decoder.initialize(seed=5, width=3, memory=4), normalizer()
    cold_roots = jnp.r_[0.0, 1.0 + 2.79e-10, jnp.zeros(9)]
    annual_roots = jnp.r_[0.0, jnp.ones(10) / 10]
    year = jnp.array([True, False, True, False])
    initial_h = jnp.float64(0.0)
    sample = daily_fit.Sample(
        jnp.zeros(47),
        jnp.zeros((4, 48, 13)),
        jnp.full((4, 48), 0.018),
        jnp.ones((4, 8)).at[:, -1].set(year),
        None,
        None,
        None,
    )
    codes = net.encode(p, norm, sample.weather)
    memory, roots, h = jnp.tanh(net.dense(p["initial"], sample.initial)), cold_roots, initial_h
    outputs = []
    for i in range(4):
        code = jax.tree.map(lambda a: a[i], codes)
        memory, pred = decoder.decode(
            p, norm, memory, annual_roots if i and year[i] else roots, h, sample.plant[i], code, sample.qair[i]
        )
        roots, h = pred.roots, pred.end.humrel[-1]
        outputs.append(pred)
    expected = jax.tree.map(lambda *a: jnp.stack(a), *outputs)
    np.testing.assert_array_equal(expected.roots[0, 2:], 0.0)
    assert np.any(np.asarray(expected.roots[2, 2:]) > 0.0)
    sample = sample._replace(target=expected.end, moisture=expected.moisture, roots=expected.roots)
    checked = checkify.checkify(origin.conditional)
    err, (loss, (terms, stats)) = checked(p, norm, sample, cold_roots, annual_roots, initial_h, year)
    err.throw()
    expected_terms = decoder.losses(expected, sample.target, norm, sample.moisture, sample.roots)
    np.testing.assert_allclose(terms, expected_terms, atol=1e-12, rtol=0)
    np.testing.assert_allclose(loss, expected_terms.mean(), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(stats, [0, 0])
    bad_initial = cold_roots.at[1].add(1e-7)
    assert "cold root geometry" in checked(p, norm, sample, bad_initial, annual_roots, initial_h, year)[0].get()
    bad_annual = annual_roots.at[1].add(5e-10)
    assert "annual root geometry" in checked(p, norm, sample, cold_roots, bad_annual, initial_h, year)[0].get()


class Days(NamedTuple):
    signal: object
    end_clock: object
    new_year: object


class State(NamedTuple):
    memory: object
    clock: object


class Carbon(NamedTuple):
    valid: object
    balance: object


class Daily(NamedTuple):
    obs: object
    carbon: Carbon
    clock: object


@pytest.fixture
def toy_model(monkeypatch):
    """Exercise the real stitching/checkify/AD with a tiny tracked recurrence."""
    calls = []

    def transition(state, day, p, offset):
        checkify.check(state.clock + 48 == day.end_clock, "toy non-consecutive source clock")
        h = p * state.memory + day.signal + offset
        c = Carbon(jnp.asarray(True), jnp.float64(0.0))
        daily = Daily(jnp.stack((h, day.new_year.astype(h.dtype))), c, day.end_clock)
        return State(h, day.end_clock), (daily, h * 2, h * 3)

    def first(site, column, params, seed, day, p, norm):
        assert day.end_clock.ndim == 0
        checkify.check(column.clock == 0, "toy clock zero")
        checkify.check(day.new_year, "toy inaugural year")
        state, output = transition(column, day, p, seed)
        return state, *output[:2]

    def encode(p, norm, days):
        calls.append(("encode", len(days.end_clock)))
        return days

    def scan(mode, offset):
        def run(site, initial, params, days, p, norm, *, trace, remat):
            calls.append((mode, trace, remat))

            def step(state, day):
                state, out = transition(state, day, p, offset)
                return state, out if trace else out[0]

            return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, days)

        return run

    monkeypatch.setattr(origin.cold, "hybrid_first", first)
    monkeypatch.setattr(origin.rooted_model, "encode", encode)
    monkeypatch.setattr(origin.rooted_model, "scan", scan("unsigned", 1.0))
    monkeypatch.setattr(origin.signed_rooted, "scan", scan("signed", -1.0))
    return calls


def inputs():
    days = Days(jnp.arange(1.0, 5.0), 48 * jnp.arange(1, 5), jnp.array([True, False, True, False]))
    return State(jnp.float64(0.0), jnp.asarray(0)), jnp.ones(4), jnp.float64(4.0), days


@pytest.mark.parametrize("signed", [True, False])
def test_unroll_stitches_first_day_and_suffix_without_detaching(toy_model, signed):
    column, params, seed, days = inputs()
    w = jnp.float64(0.6)

    def full(p, *, trace=True, remat=True):
        return origin.unroll(p, None, None, column, params, seed, days, signed=signed, trace=trace, remat=remat)

    err, (end, (daily, pred)) = checkify.checkify(full)(w)
    err.throw()
    assert toy_model == [("encode", 3), ("signed" if signed else "unsigned", True, True)]

    def oracle(p):
        value = jnp.float64(1.0) + seed
        for signal in (2.0, 3.0, 4.0):
            value = p * value + signal + (-1.0 if signed else 1.0)
        return value

    np.testing.assert_array_equal(daily.clock, days.end_clock)
    np.testing.assert_array_equal(daily.obs[:, 1], days.new_year)
    np.testing.assert_array_equal(pred, daily.obs[:, 0] * 2)
    np.testing.assert_allclose(end.memory, oracle(w), atol=1e-12, rtol=0)
    err, plain = checkify.checkify(lambda p: full(p, trace=False, remat=False))(w)
    err.throw()
    jax.tree.map(np.testing.assert_array_equal, plain, (end, daily))
    assert toy_model[-1] == ("signed" if signed else "unsigned", False, False)

    def terminal(p):
        return full(p)[0].memory

    err, (value, gradient) = checkify.checkify(jax.value_and_grad(checked_fit.preserve_checks(terminal)))(w)
    err.throw()
    np.testing.assert_allclose((value, gradient), jax.value_and_grad(oracle)(w), rtol=0, atol=1e-12)
    err, (value, tangent) = checkify.checkify(lambda p: jax.jvp(terminal, (p,), (jnp.float64(1.0),)))(w)
    err.throw()
    np.testing.assert_allclose((value, tangent), jax.value_and_grad(oracle)(w), rtol=0, atol=1e-12)


def test_unroll_accepts_one_day_and_propagates_late_clock_error(toy_model):
    column, params, seed, days = inputs()
    day = jax.tree.map(lambda a: a[:1], days)
    checked = checkify.checkify(origin.unroll)
    err, (end, (daily, pred)) = checked(0.6, None, None, column, params, seed, day)
    err.throw()
    assert not toy_model and end.clock == 48
    assert daily.obs.shape == (1, 2) and pred.shape == (1,)
    broken = days._replace(end_clock=days.end_clock.at[-1].add(48))
    err, _ = checked(0.6, None, None, column, params, seed, broken)
    assert "toy non-consecutive source clock" in err.get()
    empty = jax.tree.map(lambda a: a[:0], days)
    with pytest.raises(ValueError, match="nonempty trajectory"):
        checked(0.6, None, None, column, params, seed, empty)


def test_objective_reuses_full_baseline_terms_and_checks_day_validity(monkeypatch):
    n = 365
    norm = normalizer()
    humidity = jnp.full((n, 48), 0.8)
    soil = jnp.full((n, 48, 11), 0.7)
    fields = net.Fields(humidity, humidity * 0.02, humidity, jnp.full_like(soil, 295.0), soil)
    roots = jnp.tile(jnp.r_[0.0, jnp.ones(10) / 10], (n, 1))
    pred = decoder.Prediction(fields, humidity, soil, soil, jnp.full((n, 11), 0.3), roots)
    daily = Daily(
        jnp.ones((n, 6)).at[0, 0].set(0.0).at[3, 0].set(-0.2),
        Carbon(jnp.ones(n, dtype=bool), jnp.zeros(n)),
        48 * jnp.arange(1, n + 1),
    )
    target = daily_joint.Target(jnp.ones((n, 6)), fields, pred.moisture, roots)

    def unroll(p, norm, site, column, params, seed, days):
        return None, (daily, pred)

    monkeypatch.setattr(origin, "unroll", unroll)
    checked = checkify.checkify(origin.objective)
    err, (loss, (parts, stats)) = checked(None, norm, None, None, None, None, None, target)
    err.throw()
    expected, (expected_parts, expected_stats) = projection_fit.original(daily, pred, target, norm)
    np.testing.assert_array_equal(loss, expected)
    np.testing.assert_array_equal(parts, expected_parts)
    np.testing.assert_array_equal(stats[:8], expected_stats)
    assert parts.shape == (15,) and stats.shape == (9,) and stats[-1] == 1
    daily = daily._replace(carbon=daily.carbon._replace(balance=daily.carbon.balance.at[-1].set(1e-8)))
    err, _ = checked(None, norm, None, None, None, None, None, target)
    assert "invalid daily plant or live carbon" in err.get()
