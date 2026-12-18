"""Causality, training windows, gradients and physics interventions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.causal_water import support
from research.monthly_coarse_graining.fit_water import draw, restore, save
from research.monthly_coarse_graining.retained_water import build
from research.monthly_coarse_graining.water_decoder import Dawn, Day, Scale, Scaling, init, rollout, weather_code


@pytest.fixture
def tiny():
    with jax.enable_x64():
        dz = jnp.r_[0.0, 2000.0 * 2.0 ** jnp.arange(10) / 1023.0]
        soil, _ = support(jnp.full(11, 0.2), jnp.r_[0.0, jnp.full(10, 0.1)], dz, False)
        state = Dawn(soil, jnp.array(0.1))
        # A shortened day exercises the identical inner scan with a wet, stable column.
        one = jnp.ones((2, 5))
        weather = jnp.asarray(np.random.default_rng(52).normal(size=(2, 5, 13)))
        day = Day(weather, -0.002 * one, 0.005 * one, 0.1 * one, 0.2 * one, one)

        def scale(n):
            return Scale(jnp.zeros(n), jnp.ones(n))

        norm = Scaling(scale(13), scale(34), scale(24), jnp.r_[1.0, jnp.full(11, 0.01), 1.0])
        yield dz, state, day, norm


def test_shared_start_and_windows(tmp_path, tiny):
    _, _, _, norm = tiny
    p, feedback = init(41, False), init(41, True)
    for k, v in p.items():
        jax.tree.map(np.testing.assert_array_equal, v, feedback[k])
    path = tmp_path / "roundtrip.npz"
    h = save(path, feedback, norm)
    restored = restore(path, h, 41, True, norm)
    jax.tree.map(np.testing.assert_array_equal, restored, (feedback, norm))
    with pytest.raises(ValueError, match="checkpoint hash"):
        restore(path, "corrupt", 41, True, norm)
    pytest.importorskip("optax")
    starts = draw(17, [101, 7], 7, 4, 100)
    assert np.all((starts[:, :3] >= 0) & (starts[:, :3] <= 94))
    assert np.all(starts[:, 3] == 101)
    np.testing.assert_array_equal(starts, draw(17, [101, 7], 7, 4, 100))


@pytest.mark.parametrize("feedback", [False, True])
def test_prefix_and_actual_feedback(tiny, feedback):
    dz, state, day, norm = tiny
    p = init(17, feedback)

    def simulate(data):
        return rollout(p, norm, dz, state, data)[1]

    run = jax.jit(simulate)
    q, out = run(day)
    assert q.shape == (2, 5, 13)
    assert jnp.all((q[..., 0] >= 0) & (q[..., 0] <= 1)) and jnp.all(q[..., 11] >= 0)
    assert out.feasible.all() and np.max(np.abs(out.balance)) < 1e-11
    future = day._replace(weather=day.weather.at[0, 3:].add(10.0), demand=day.demand.at[0, 3:].multiply(2))
    q1, out1 = run(future)
    np.testing.assert_array_equal(q1[0, :3], q[0, :3])
    np.testing.assert_array_equal(out1.soil.mc[0, :3], out.soil.mc[0, :3])
    assert not np.array_equal(q1[0, 3:], q[0, 3:])
    q2, out2 = run(day._replace(net=day.net.at[0, 2].add(0.001)))
    np.testing.assert_array_equal(q2[0, :2], q[0, :2])
    assert np.array_equal(q2[0], q[0]) == (not feedback)
    assert not np.array_equal(out2.soil.mc[0, 2], out.soil.mc[0, 2])
    assert not np.array_equal(q2[1, 0], q[1, 0])


def test_cross_day_gradient_and_zero_future_sensitivity(tiny):
    dz, state, day, norm = tiny
    p = init(83, True)

    def result(shift):
        changed = day._replace(net=day.net.at[0, 1].add(shift), weather=day.weather.at[0, 3:].add(shift))
        final, (q, _) = rollout(p, norm, dz, state, changed)
        return jnp.stack([q[0, 0, 3], final.soil.mc[0]])

    @jax.jit
    def differentiate(t):
        return jax.jvp(result, (t,), (jnp.ones_like(t),))

    _, d = differentiate(0.0)
    assert d[0] == 0 and abs(d[1]) > 1e-3
    eps = 1e-6
    fd = (differentiate(eps)[0] - differentiate(-eps)[0]) / (2 * eps)
    np.testing.assert_allclose(fd, d, rtol=1e-6, atol=1e-9)


def test_bare_only_cannot_modify_soil_under_prescribed_exchange(tiny):
    dz, state, days, norm = tiny
    day = jax.tree.map(lambda a: a[0], days)
    day = day._replace(net=day.net.at[0].set(0.62))
    run = jax.jit(build("b_only", dz, dz.cumsum()))
    p = init(17, True)
    code = weather_code(p, norm, days.weather)[0]
    low = run(p, norm, state, day, code, day.potential)[1]
    changed = dict(p, out=(p["out"][0], p["out"][1] + 1.5))
    high = run(changed, norm, state, day, code, day.potential)[1]
    np.testing.assert_array_equal(low.soil.mc, high.soil.mc)
    np.testing.assert_array_equal(low.drain, high.drain)
    assert np.any(np.abs(low.limit - high.limit) > 1e-3)
    assert np.max(abs(high.balance)) < 1e-10


def test_later_recorded_dawn_is_not_an_input():
    pytest.importorskip("optax")
    from research.monthly_coarse_graining.decoder_learning import Sample, windows

    record = np.array([1.0, 2.0, np.nan])
    x = windows(Sample(record, np.arange(3), np.arange(3)), np.array([0]), 3)
    np.testing.assert_array_equal(x.dawn, [1.0])
    np.testing.assert_array_equal(x.days, [[0, 1, 2]])


def test_virtual_readout_uses_corrected_demand_only_when_enabled(tiny):
    from research.monthly_coarse_graining.bare_trial import initial, inputs, readout

    _, state, days, _ = tiny
    p = initial(17)
    norm = Scale(jnp.zeros(14), jnp.ones(14))
    mc = jnp.broadcast_to(state.soil.mc, (*days.net.shape, 11))

    def predict(pen, active):
        return readout(p, norm, inputs(mc, days.potential, pen, days.bare, active))

    a = days.potential.at[0, 1].set(0.0)
    b = a.at[0, 2].multiply(0.5)
    np.testing.assert_array_equal(predict(a, False), predict(b, False))
    diff = np.asarray(predict(a, True) - predict(b, True))
    assert np.isfinite(diff).all() and np.nonzero(diff)[1].tolist() == [2]


def test_retained_diffusion_accounts_for_rain_once(tiny):
    dz, state, days, norm = tiny
    day = jax.tree.map(lambda a: a[0], days)
    day = day._replace(net=day.net.at[0].set(0.8))
    p = init(41, True)
    code = weather_code(p, norm, days.weather)[0]
    step = jax.jit(build("alpha_b", dz, dz.cumsum()))
    _, out = step(p, norm, state, day, code, day.potential)
    assert 0 < out.runoff[0] < 0.8
    assert np.max(abs(out.balance)) < 1e-10
    # The reintroduced solve is independent of all discarded output channels.
    w, b = p["out"]
    _, other = step(dict(p, out=(w, jnp.asarray(b).at[1:12].add(5))), norm, state, day, code, day.potential)
    jax.tree.map(np.testing.assert_array_equal, out, other)
