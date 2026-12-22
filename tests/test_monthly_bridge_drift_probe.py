from types import SimpleNamespace

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_drift_probe as probe


def test_frozen_trajectory_reproduces_both_original_entrances_and_preserves_memory():
    b = probe.b
    rng = np.random.default_rng(9)
    n = 4
    dz = np.r_[0.0, 2.0 ** np.arange(10)] * (2000 / 1023)
    seed = 43
    p = b.initialize(b.parent.initialize(b.day.initialize(seed), seed), seed)
    norm = b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    code = b.encode(p, norm, rng.normal(size=(n, 48, 13)))
    plant = rng.uniform(size=(n, 8))
    plant[:, -1] = [1, 0, 0, 1]
    reset = np.r_[0.0, [0.1] * 10]
    init = b.State(np.full(11, 0.12), reset, np.asarray(1.0), np.zeros(32), reset)
    known = probe.old.Morning(np.array([init.mc] * n), np.array([reset] * n), np.ones(n), np.array([reset] * n))
    known.mc[1:] += 0.1
    known.roots[2] = np.eye(11)[5]
    sun = np.zeros((n, 48))
    take = np.full((n, 48), -0.002)
    fn = jax.jit(probe.rollout)
    for name in ("free", "day", "known_take", "dark_off"):
        result = jax.device_get(fn(p, dz, code, plant, init, reset, known, sun, take, probe.switches(name)))
        probe.validate_trace(result)
        if name == "dark_off":
            np.testing.assert_array_equal(result.take, 0.0)
        elif name == "known_take":
            assert np.max(np.minimum(abs(result.take - take), abs(result.take))) < 1e-10
            assert result.take[0, 0] < 0
        else:
            if name == "free":
                y, _, memory, end = probe.old.rollout_free(p, dz, code, plant, init, reset, True)
            else:
                y, _, memory, end = probe.old.rollout_day(p, dz, code, plant, known, init.memory, reset, True)
            for left, right in zip(
                result,
                (y.water.h, y.water.mc[:, -1], y.water.roots, end, memory, y.uptake.sum(-1), y.uptake.sum(1)),
                strict=True,
            ):
                np.testing.assert_allclose(left, right, atol=1e-10, rtol=0)


def test_morning_factorial_and_paired_supply_across_years():
    x = probe.b.State(3.0, 4.0, 5.0, 6.0, 7.0)
    y = probe.old.Morning(30.0, 40.0, 50.0, 70.0)
    for i, name in enumerate(probe.CASES):
        flags = probe.switches(name)
        rec = probe.replace(x, y, flags)
        expected = (
            30.0 if i < 8 and i & 1 else 3.0,
            40.0 if i < 8 and i & 2 else 4.0,
            50.0 if i < 8 and i & 4 else 5.0,
            6.0,
            70.0 if i < 8 and i & 4 else 7.0,
        )
        np.testing.assert_array_equal(rec, expected)
    a = np.array([-1.0, -2.0, -3.0])
    sun = np.array([0.0, 1e-8, 1e-7])
    np.testing.assert_array_equal(probe.demand_for(a, sun, a, probe.switches("dark_off")), [0.0, 0.0, -3.0])


def test_amounts_and_supply_keep_separate_light_clocks():
    sun = np.eye(48)[[0, 47]]
    h = np.zeros_like(sun)
    x = SimpleNamespace(h=h, mc=np.zeros((2, 11)), roots=np.zeros((2, 11)))
    y = SimpleNamespace(h=h.copy(), mc=x.mc, roots=x.roots, take=h.copy())
    y.h[0, 0] = 0.3
    y.h[1, 46] = 0.7
    y.take[0, 0] = -1.0
    y.take[1, 46] = -2.0
    a = probe.daily_packet(probe.e.next_light(sun), sun, x, y, h, np.ones(11), (h, h))
    for key, values in dict(
        lit_steps=[0, 1],
        h_abs=[0, 0.7],
        response_abs=[0, 0.7],
        u_dark_abs=[0, 2],
        u_when_zero_abs=[1, 2],
        u_negative=[1, 2],
        u_dark_bias=[0, -2],
    ).items():
        np.testing.assert_allclose(a[:, probe.DAILY.index(key)], values, rtol=0, atol=1e-12)
