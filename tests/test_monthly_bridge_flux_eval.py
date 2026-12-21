import jax
import numpy as np

from research.monthly_coarse_graining import bridge_flux_eval as c


def set_windows(monkeypatch, n):
    windows = dict(early=slice(0, 1), late=slice(1, n), full=slice(0, n))
    for module in (c, c.e, c.parent):
        monkeypatch.setattr(module, "WINDOWS", windows)


def sample(n=3):
    dz = np.r_[0.0, 2.0 ** np.arange(10)] * (2000 / 1023)
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    us = np.r_[0.0, 0.25, 0.25, np.zeros(8)]
    initial = c.b.State(np.full(11, 0.065), reset, np.array(0.5), np.zeros(c.b.HIDDEN), us)
    weather = np.zeros((n, 48, 13))
    plant = np.zeros((n, 8))
    plant[:, 0] = 1.0
    plant[:, 1] = 0.5
    plant[0, -1] = 1.0
    nodes = np.full((n, 48, 11), 0.064)
    nodes[1:] = 0.066
    ref = jax.device_get(c.parent.diagnostic.replay(nodes, dz, reset, plant[:, -1] > 0))
    target = c.e.Output(ref.h, ref.growth, ref.profile, nodes[:, -1], ref.roots)
    _, step_us, _, _ = c.flux.root_steps(ref.profile, reset, reset, ref.roots, plant[:, -1] > 0)
    teacher_us = np.vstack((initial.us, step_us[:-1, -1]))
    teacher = c.teacher_state(initial, target, teacher_us)
    return dz, initial, weather, plant, nodes, target, teacher


def test_free_and_daily_flux_replay_and_morning_us(monkeypatch):
    set_windows(monkeypatch, 3)
    dz, initial, weather, plant, nodes, target, teacher = sample()
    p0 = c.parent.b.initialize(c.parent.b.day.initialize(43), 43)
    p = c.b.initialize(p0, 43)
    norm = c.parent.b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    code = c.b.encode(p, norm, weather)
    first_code = jax.tree.map(lambda v: v[0], code)
    free_fn, day_fn = jax.jit(c.rollout_free), jax.jit(c.rollout_day)
    independent = jax.jit(c.independent_profile)
    single = jax.jit(c.b.decode)
    width = c.thickness(dz)
    for coupled in (False, True):
        first_state, first = jax.device_get(single(p, dz, first_code, plant[0], initial, initial.roots, coupled))
        free = jax.device_get(free_fn(p, dz, code, plant, initial, initial.roots, coupled))
        day = jax.device_get(day_fn(p, dz, code, plant, teacher, initial.memory, initial.roots, coupled))
        for condition, (pred, entry, memory, end_us) in (("free", free), ("day", day)):
            proof, fields, diag = c.validate_prediction(
                pred,
                entry,
                memory,
                end_us,
                first_state,
                first,
                np.asarray(independent(pred.water.mc, dz)),
                initial,
                teacher,
                plant,
                initial.roots,
                width,
                coupled,
                condition,
            )
            assert proof["flux"]["us_seams"]["transitions"] == 2
            assert proof["flux"]["uptake"]["max_abs"] <= 1e-8
            np.testing.assert_array_equal(entry.memory[1:], memory[:-1])
            np.testing.assert_allclose(
                fields["q_actual"].sum(1), (pred.water.mc[:, -1] - entry.mc) * width + pred.uptake.sum(1), atol=1e-10
            )
            assert diag["gain_hist"][-1].sum() == 3 * 48 * 11
            np.testing.assert_array_equal(pred.water.mc, pred.candidate if coupled else pred.anchor)
        np.testing.assert_array_equal(free[1].us[1:], free[3][:-1])
        np.testing.assert_array_equal(day[1].us, teacher.us)
        np.testing.assert_allclose(free[0].uptake[0], day[0].uptake[0], atol=1e-10, rtol=0)


def test_new_year_keeps_previous_us_and_signed_uptake():
    dz, initial, weather, plant, *_ = sample(2)
    p0 = c.parent.b.initialize(c.parent.b.day.initialize(43), 43)
    p = c.b.initialize(p0, 43)
    norm = c.parent.b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    code = c.b.encode(p, norm, weather)
    # Put entry us on a layer absent from the annually reset roots.
    old = initial._replace(us=np.r_[0.0, 0.0, 0.5, np.zeros(8)], roots=np.r_[0.0, 0.0, 1.0, np.zeros(8)])
    reset = np.r_[0.0, 1.0, np.zeros(9)]
    _, pred = jax.device_get(c.b.decode(p, dz, jax.tree.map(lambda x: x[0], code), plant[0], old, reset, False))
    assert pred.uptake[0, 2] == pred.demand[0]
    np.testing.assert_array_equal(pred.uptake[0, np.arange(11) != 2], 0.0)
    np.testing.assert_array_equal(pred.water.roots[2:], 0.0)


def test_statistics_distinguish_step_and_daily_cancellation(monkeypatch):
    set_windows(monkeypatch, 2)
    truth = np.zeros((2, 48, 1))
    model = truth.copy()
    model[0, :2, 0] = [2, -2]
    model[1, :2, 0] = [1, 2]
    moments = c.statistics(truth, model)
    values = dict(zip(c.STAT_FIELDS, moments[-1, 0], strict=True))
    assert values["error_sum"] == 3 and values["error_abs"] == 7
    assert values["daily_error_abs"] == 3 and values["error_square"] == 13
    assert values["prefix_max_abs"] == 3 and values["daily_prefix_max_abs"] == 3


def test_teacher_q_uses_actual_adjacent_nodes_and_rejects_dry_uptake():
    import pytest

    dz, initial, _, _, nodes, target, _ = sample(2)
    width = c.thickness(dz)
    uptake = np.zeros_like(nodes)
    # Small differences between independently saved B8 and B13a endpoints must
    # not alter the source B14a adjacent-node definition of Q.
    slight = target.mc.copy()
    slight[0, 2] += 1e-9
    physical = c.source_values(target._replace(mc=slight), nodes, uptake, initial, width)
    expected = nodes[1, 0] * width - nodes[0, -1] * width
    np.testing.assert_array_equal(physical["q_actual"][1, 0], expected)
    dry = target.h.copy()
    dry[0, 0] = 1e-8
    uptake[0, 1, 2] = 0.1
    with pytest.raises(AssertionError):
        c.source_values(target._replace(h=dry), nodes, uptake, initial, width)
