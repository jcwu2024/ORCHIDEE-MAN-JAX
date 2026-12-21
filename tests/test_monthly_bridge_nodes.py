import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_nodes as b
from research.monthly_coarse_graining import bridge_nodes_control as control
from research.monthly_coarse_graining import bridge_nodes_fit as fit

DZ = np.r_[0.0, 2.0 ** np.arange(10)] * (2000.0 / 1023.0)


def setup(seed=43):
    parent = b.day.initialize(seed)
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
        np.full((1, 5, 11), 0.082), np.tile(reset[:, None], (1, 5, 1)), np.ones((1, 5)), np.zeros((1, 5, 32))
    )
    x = b.Inputs(weather, plant, reset, initial)
    target = b.day.Target(
        np.full((days, 1, 5, 48), 0.6),
        np.full((days, 1, 5, 48), 0.48),
        np.full((days, 1, 5, 48, 11), 0.48),
        np.full((days, 1, 5, 11), 0.064),
        np.tile(reset[None, :, None], (days, 1, 5, 1)),
    )
    return x, b.Target(target, np.full((*target.profile.shape,), 0.064))


def test_shape_and_representable_dry_column():
    raw = np.zeros((48, 23))
    raw[:24, 11 + 4 : 22] = 2.0
    raw[24:, -1] = -8.0
    mc, v, _ = b.trajectory(jnp.asarray(raw), jnp.zeros(11), jnp.ones(11))
    assert mc.shape == (48, 11)
    np.testing.assert_array_equal(mc[:24, :4], b.day.WILT)
    assert np.all(mc[:24, 4:] > b.day.WILT)
    assert np.all(mc[24:] < b.day.WILT) and np.all(mc > 0)
    np.testing.assert_array_equal(np.ptp(np.asarray(mc[24:]), axis=-1), 0)
    direct = b.diagnostic.profile(mc, DZ)
    assert np.all(direct[:24, 3] > 0)
    np.testing.assert_array_equal(direct[:24, :3], 0.0)
    np.testing.assert_array_equal(direct[24:], 0.0)
    np.testing.assert_array_equal(b.neighbors(v) > 0, direct > 0)
    far = raw.copy()
    far[:, :11] = 50.0
    high, _, _ = b.trajectory(jnp.asarray(far), jnp.zeros(11), jnp.ones(11))
    assert np.max(high) <= 0.41
    np.testing.assert_allclose(high[:24, 4:], 0.41, rtol=0.0, atol=1e-12)


def test_pilot_state_and_actual_paths():
    parent, p, norm = setup()
    assert sum(v.size for v in jax.tree.leaves(p)) == b.PARAMETERS
    x, _ = synthetic()
    original = b.day.decode(
        parent,
        b.net.encode(parent, norm, x.weather[0, 0]),
        x.plant[0, 0, 0],
        x.initial.mc[0, 0],
        x.reset[0],
        x.initial.h[0, 0],
        True,
    )
    fn = jax.jit(b.predict)
    a, c = (jax.device_get(fn(p, norm, DZ, x, mode)) for mode in (False, True))
    for k in ("h", "growth", "roots", "wet", "amount"):
        control.compare(getattr(original, k), getattr(a, k)[0, 0, 0], k)
    np.testing.assert_array_equal(a.mc[0], c.mc[0])
    for out, key in ((a, "direct"), (c, "profile")):
        for j in range(5):
            profile = getattr(out, key)[:, 0, j]
            entry = np.vstack((x.reset, out.roots[:-1, 0, j]))
            entry[-1] = x.reset[0]
            for name, row in zip(("roots", "h", "growth"), control.e.root_replay(entry, profile), strict=True):
                control.compare(getattr(out, name)[:, 0, j], row, name)
    assert np.max(abs(a.h[0] - c.h[0])) > 1e-6
    assert np.max(abs(a.mc[1:] - c.mc[1:])) > 1e-8


def test_initialization_size_and_no_leakage():
    _, p, norm = setup()
    x, _ = synthetic()
    fn = jax.jit(b.predict)
    baseline = fn(p, norm, DZ, x, True)
    changed = x.plant.copy()
    changed[:, 0, 1, :-1] += 1.0
    other = fn(p, norm, DZ, x._replace(plant=changed), True)
    for first, second in zip(baseline, other, strict=True):
        np.testing.assert_array_equal(first[:, :, 0], second[:, :, 0])
    delta = x.weather.copy()
    delta[-1] += 0.1
    other = fn(p, norm, DZ, x._replace(weather=delta), True)
    for first, second in zip(baseline, other, strict=True):
        np.testing.assert_array_equal(first[:-1], second[:-1])
    with pytest.raises(ValueError, match="out of training period"):
        b.extract({}, {}, np.array([58]), 1460)


def test_both_objectives_finite_full_gradients_and_repeat():
    parent, _, norm = setup()
    data = synthetic()
    state = fit.initial(parent, 43)
    step = jax.jit(b.update)
    for mode in b.MODES:

        def perform():
            return step(state, norm, DZ, data, *fit.switches(mode))

        a = perform()
        c = perform()
        assert fit.origin.receipt(a) == fit.origin.receipt(c)
        stats = fit.stats(np.asarray(a[1])[None], mode)
        assert np.isfinite(stats["total"]) and stats["grad_norm"] > 0 and stats["update_norm"] > 0
        v = np.asarray(a[1]).copy()
        v[b.FIELDS.index("mixed")] = 1.0
        with pytest.raises((AssertionError, RuntimeError, ValueError)):
            fit.stats(v[None], mode)
    assert sum(len(q) for _, q in b.schedule(43)) == b.STEPS


def test_three_day_derivative_and_roots():
    _, p, norm = setup(71)
    x, _ = synthetic()
    result = control.gradient(p, norm, DZ, x)
    assert abs(result["ad"]) > 1e-9
    assert max(row["abs_error"] for row in result["differences"]) < 1e-6
    info = control.clock(p, norm, DZ, x, 4)
    assert info["resets"] == 10
    assert all(max(v.values()) < 1e-10 for v in info["roots"].values())
