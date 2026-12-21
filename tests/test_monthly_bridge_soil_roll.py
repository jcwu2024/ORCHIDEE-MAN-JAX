from hashlib import sha256

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_roll as roll


def test_real_window_shapes_and_complete_coverage():
    assert sha256(roll.PLAN.read_bytes()).hexdigest() == roll.PROTOCOL
    a = list(roll.schedule(43))
    assert len(a) == 8 and sum(len(r) for _, r in a) == 5974
    assert roll.N == 423400
    for (n, q), (_, z) in zip(a, roll.schedule(43), strict=True):
        np.testing.assert_array_equal(q, z)
        np.testing.assert_array_equal(np.sort(q.flatten()), np.arange(58 * 1460 // n))
        ids = roll.indices(q[0], n)
        assert ids.shape == (n, q.shape[1], 5)
        np.testing.assert_array_equal(np.diff(ids, axis=2), 1460)
        np.testing.assert_array_equal(np.diff(ids, axis=0), 1)
        assert ids.min() >= 0 and ids.max() < roll.N
    assert not np.array_equal(a[0][1], next(roll.schedule(71))[1])
    for w in ([-1], [58], [0.0]):
        with pytest.raises(ValueError):
            roll.indices(w, 1460)


def test_contrast_uses_each_trajectories_own_base_and_matches_arms():
    y = np.arange(2 * 5 * 3, dtype=float).reshape(2, 1, 5, 3)
    pred = y + np.array([5.0, 10.0])[:, None, None, None]
    assert roll.contrasts(pred, y, 1.0) == 0
    pred[:, :, 0, :] += 2
    assert roll.contrasts(pred, y, 1.0) == 1.5
    with pytest.raises(ValueError):
        roll.contrasts(pred[:, :, 1:], y[:, :, 1:], 1.0)


def example():
    rng = np.random.default_rng(7)
    weather = rng.standard_normal((3, 1, 48, 13))
    plant = np.zeros((3, 1, 5, 8))
    plant[1, ..., -1] = 1.0
    reset = np.array([[0.0] + [0.1] * 10])
    mc = np.full((3, 1, 5, 11), 0.066)
    roots = np.broadcast_to(reset, mc.shape).copy()
    roots[:, :, :, 1] = 0
    roots[:, :, :, 2] = 0.2
    truth = roll.Water(mc, roots, np.full((3, 1, 5), 0.6))
    return roll.Inputs(weather, plant, truth, reset)


def test_dawn_rule_shielding_and_equal_one_day_predictions():
    with jax.enable_x64(True):
        day = roll.day
        p = day.initialize(43)
        norm = day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
        x = example()
        dv = jax.jit(roll.predict)
        pred = dv(p, norm, x, False)
        direct = dv(p, norm, x, True)
        modified = jax.tree.map(lambda a: np.concatenate([a[:1], np.full_like(a[1:], 0.01)]), x.truth)
        other = dv(p, norm, x._replace(truth=modified), False)
        jax.tree.map(np.testing.assert_array_equal, pred, other)
        for i in (0, 1):
            d = day.Dawn(
                np.repeat(x.weather[i], 5, axis=0),
                x.plant[i, 0],
                x.truth.mc[i, 0],
                np.tile(x.reset, (5, 1)) if i else x.truth.roots[0, 0],
                x.truth.h[i, 0],
            )
            expected = day.predict(p, norm, d, True)
            for t in [direct, pred] if not i else [direct]:
                for a, b in zip(t, expected, strict=True):
                    np.testing.assert_allclose(a[i, 0], b, rtol=0.0, atol=1e-11)
        assert not np.allclose(pred.mc[-1], direct.mc[-1])


def test_cross_day_storage_derivative_and_independent_arms():
    with jax.enable_x64(True):
        p = roll.day.initialize(71)
        norm = roll.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
        x = jax.tree.map(jnp.asarray, example())

        def terminal(initial, give_back):
            mc = x.truth.mc.at[0, 0, 0, 3].set(initial)
            out = roll.predict(p, norm, x._replace(truth=x.truth._replace(mc=mc)), give_back)
            return out.z[-1, 0, :, 3]

        d = jax.jit(jax.jacfwd(terminal))
        f = jax.jit(terminal)
        g = d(0.066, False)
        fd = (f(0.066 + 1e-7, False) - f(0.066 - 1e-7, False)) / 2e-7
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)
        assert abs(g[0]) > 1e-7
        np.testing.assert_array_equal(g[1:], 0.0)
        np.testing.assert_array_equal(d(0.066, True), 0.0)
