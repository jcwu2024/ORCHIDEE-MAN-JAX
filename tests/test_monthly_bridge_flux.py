import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_flux as b
from research.monthly_coarse_graining import bridge_flux_control as control
from research.monthly_coarse_graining import bridge_flux_fit as fit

DZ = np.r_[0.0, 2.0 ** np.arange(10)] * (2000.0 / 1023.0)


def setup(seed=43):
    parent = b.parent.initialize(b.day.initialize(seed), seed)
    return (
        parent,
        b.initialize(parent, seed),
        b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13))),
    )


def synthetic(days=4):
    rng = np.random.default_rng(43)
    weather = rng.normal(size=(days, 1, 48, 13))
    plant = rng.uniform(size=(days, 1, 5, 8))
    plant[..., -1] = 0
    plant[0, ..., -1] = 1
    plant[-1, ..., -1] = 1
    reset = np.array([[0.0, *([0.1] * 10)]])
    initial = b.State(
        np.full((1, 5, 11), 0.082),
        np.tile(reset[:, None], (1, 5, 1)),
        np.ones((1, 5)),
        np.zeros((1, 5, 32)),
        np.tile(reset[:, None], (1, 5, 1)),
    )
    x = b.Inputs(weather, plant, reset, initial)
    target = b.day.Target(
        np.full((days, 1, 5, 48), 0.6),
        np.full((days, 1, 5, 48), 0.48),
        np.full((days, 1, 5, 48, 11), 0.48),
        np.full((days, 1, 5, 11), 0.064),
        np.tile(reset[None, :, None], (days, 1, 5, 1)),
    )
    return x, b.Target(
        b.parent.Target(target, np.full(target.profile.shape, 0.064)), np.full(target.profile.shape, 0.001)
    )


def test_route_observes_lag_strict_gate_and_preserves_dry_column():
    old = jnp.full(11, 0.2)
    anchor = old * 0.9
    wet = jnp.ones(11).at[3].set(0.0)
    q = jnp.zeros(11).at[-1].set(2.0)
    us = jnp.array([0.0, 0.4, 0.1] + [0.0] * 8)
    gain = jnp.full(11, 0.5)
    args = (anchor, wet, q, -0.1, gain, jnp.ones(11))
    candidate, u = b.route(old, us, *args)
    np.testing.assert_allclose(u[:3], [0.0, -0.08, -0.02])
    np.testing.assert_allclose(candidate[:4], [0.19, 0.23, 0.20, b.day.WILT])
    assert candidate[-1] == b.day.SATURATION
    for entering, expected in ((1e-8, 0.0), (np.nextafter(1.0e-8, np.inf), -0.1)):
        _, u = b.route(old, jnp.zeros_like(us).at[4].set(entering), *args)
        assert u[4] == expected
    dry = jnp.full(11, 0.024)
    proposal, u = b.route(old, us, dry, -jnp.ones(11), *args[2:])
    np.testing.assert_array_equal(proposal, dry)
    assert u[1] < 0


def test_mass_differences_across_midnight_and_derivatives():
    # The first node has width 0.5; midnight does not reset the previous water amount.
    dz = np.r_[0.0, np.ones(10)]
    mc = jnp.arange(96 * 11, dtype=jnp.float64).reshape(2, 48, 11)
    initial = jnp.full(11, -2.0)
    u = jnp.full_like(mc, 0.025)
    actual = b.effective(mc, initial, u, dz)
    np.testing.assert_allclose(actual[0, 0, 0], 1.025)
    np.testing.assert_allclose(actual[1, 0, 0], 5.525)
    np.testing.assert_allclose(actual[1, 0, 3], 11.025)
    np.testing.assert_allclose(actual.sum((0, 1)), (mc[-1, -1] - initial) * b.widths(dz) + u.sum((0, 1)))
    grad = jax.grad(lambda m: b.effective(m, initial, u, dz)[1, 0, 3])(mc)
    assert grad[0, -1, 3] == -1 and grad[1, 0, 3] == 1 and np.count_nonzero(grad) == 2


def test_equal_parent_when_off_and_year_clock_when_on():
    parent, p, norm = setup()
    x, _ = synthetic()
    old = b.parent.Inputs(*x[:3], b.parent.State(*x.initial[:4]))
    baseline = jax.jit(b.parent.predict)(parent, norm, DZ, old, True)
    fn = jax.jit(b.predict)
    aux, coupled = (jax.device_get(fn(p, norm, DZ, x, k)) for k in (False, True))
    for k, v in baseline._asdict().items():
        control.difference(v, getattr(aux.water, k), k)
    np.testing.assert_array_equal(aux.anchor, aux.water.mc)
    np.testing.assert_array_equal(coupled.candidate, coupled.water.mc)
    np.testing.assert_array_equal(aux.anchor[0], coupled.anchor[0])
    assert np.abs(aux.water.mc - coupled.water.mc).max() > 1e-5
    for value in (aux, coupled):
        for j in range(5):
            checks = control.audit(x, value, 0, j, DZ)
            assert "year_first" in checks and max(checks.values()) < 1.0e-10
    # The plant requests a new-year reset. The first uptake still comes from the last us.
    changed = x.initial.us.copy()
    changed[0, 0] = 0.0
    changed[0, 0, 2] = 1.0
    alt = fn(p, norm, DZ, x._replace(initial=x.initial._replace(us=changed)), True)
    assert alt.uptake[0, 0, 0, 0, 2] == alt.demand[0, 0, 0, 0] != 0
    assert np.count_nonzero(alt.uptake[0, 0, 0, 0]) == 1
    np.testing.assert_array_equal(coupled.uptake[:, :, 1:], alt.uptake[:, :, 1:])
    altered = x.weather.copy()
    altered[-1] += 0.01
    future = fn(p, norm, DZ, x._replace(weather=altered), True)
    for v, w in zip(jax.tree.leaves(coupled), jax.tree.leaves(future), strict=True):
        np.testing.assert_array_equal(v[:-1], w[:-1])


def test_equal_training_rosters_and_cutoff():
    for seed in b.SEEDS:
        stages = list(b.schedule(seed))
        assert [len(order) for _, order in stages] == [2117, 580, 232, 58]
        assert sum(len(order) for _, order in stages) == b.STEPS
        assert sum(order.size * length * 5 for length, order in stages) == b.DAYS == 1693600
        for length, order in stages:
            np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(58 * 1460 // length))
    with pytest.raises(ValueError, match="out of training period"):
        b.extract({}, {}, {}, np.array([58]), 1460)


def test_both_feedback_settings_have_repeatable_full_gradients():
    parent, p, norm = setup()
    state = fit.initial(parent, 43)
    assert sum(v.size for v in jax.tree.leaves(p)) == b.PARAMETERS == 38349
    data = synthetic()
    step = jax.jit(b.update)
    for mode in b.MODES:
        args = (state, norm, DZ, data, *fit.switches(mode))
        a, c = step(*args), step(*args)
        assert fit.origin.receipt(a) == fit.origin.receipt(c)
        row = np.array(a[1])[None]
        stats = fit.stats(row, mode)
        assert stats["grad_norm"] > 0 and stats["update_norm"] > 0 and len(b.TERMS) == 28
        assert np.linalg.norm(a[0][0]["flux_out"][0][:, 12:] - p["flux_out"][0][:, 12:]) > 0
        for field in ("total", "mean_gain", "mixed", "oversaturated", "root_sum"):
            bad = row.copy()
            bad[0, b.FIELDS.index(field)] += 2.0
            with pytest.raises((ValueError, AssertionError)):
                fit.stats(bad, mode)


def test_q_derivative_across_three_days():
    _, p, norm = setup(71)
    x, _ = synthetic()
    result = control.gradient(p, norm, DZ, x)
    assert np.abs(result["ad"]) > 1.0e-10
    assert len(result["differences"]) == 3
    assert min(v["abs_error"] for v in result["differences"] if not v["changed"]) < 1e-7
