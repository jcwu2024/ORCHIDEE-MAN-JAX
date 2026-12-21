import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_budget_eval as c


def example():
    n = 3
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    initial = c.b.State(np.full(11, 0.2), reset, np.array(0.6), np.array(-0.02))
    plant = np.zeros((n, 8))
    plant[:, :2] = [1.0, 0.5]
    plant[0, -1] = 1.0
    rain = np.array([0.0, 3.0, 1.0])
    weather = np.zeros((n, 48, 13))
    scale = c.b.Scale(
        np.linspace(1, 100, 11),
        np.array([0.1, 0.5, 1.0, 1.0, 0.1, 0.3]),
        np.ones(6),
        np.linspace(0.2, 2, 11),
        np.array(5.0),
    )
    roots = np.tile(reset, (n, 1))
    target = c.e.Output(
        np.full((n, 48), 0.7), np.full((n, 48), 0.4), np.ones((n, 48, 11)) * 0.5, np.full((n, 11), 0.25), roots
    )
    ledger = np.tile(np.array([0.1, 0.2, 0.3, 0.4, 0.01, 0.2]), (n, 1))
    teacher = c.previous(initial, target, ledger)
    return initial, plant, rain, weather, scale, target, teacher


def test_free_scan_and_teacher_entry_have_a_common_first_day(monkeypatch):
    windows = {"early": slice(0, 2), "late": slice(2, 3), "full": slice(0, 3)}
    monkeypatch.setattr(c, "WINDOWS", windows)
    monkeypatch.setattr(c.e, "WINDOWS", windows)
    initial, plant, rain, weather, scale, target, teacher = example()
    norm = c.b.day.normalization(dict(weather_center=np.zeros(13), weather_divisor=np.ones(13)))
    p = c.b.initialize(c.b.day.initialize(43), scale, 43)
    code = c.b.net.encode(p, norm, weather)
    reset = initial.roots
    first = jax.device_get(
        c.b.decode(p, scale, jax.tree.map(lambda v: v[0], code), plant[0], initial, reset, rain[0], True)[1]
    )
    free, free_entry = jax.device_get(jax.jit(c.rollout_free)(p, scale, code, plant, initial, reset, rain, True))
    day, day_entry = jax.device_get(jax.jit(c.rollout_day)(p, scale, code, plant, teacher, reset, rain, True))
    for condition, output, entrance in (("free", free, free_entry), ("day", day, day_entry)):
        raw, proof = c.verify_prediction(
            output, entrance, first, initial, teacher, target, plant, reset, rain, scale, condition, True
        )
        assert proof["budget"]["projected"] and proof["budget"]["residual_max_abs"] <= 1e-8
        np.testing.assert_allclose(raw["entry_mc"][0], initial.mc, rtol=0, atol=0)
    np.testing.assert_array_equal(free_entry.mc[1:], free.water.mc[:-1])
    np.testing.assert_array_equal(free_entry.store[1:], free.ledger[:-1, 0])
    np.testing.assert_array_equal(day_entry.mc, teacher.mc)
    np.testing.assert_array_equal(day_entry.store, teacher.store)


def test_independent_budget_rejects_tampered_deficit_and_accepts_open():
    initial, plant, rain, _, scale, target, teacher = example()
    width = scale.thickness
    store = np.array([-0.03, 0.1, 0.1])
    wet = np.array([0.0, 0.2, 0.1])
    ledger = np.column_stack((store, wet, [-0.1, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.1, 0.1, 0.1]))
    mc = target.mc
    raw = dict(
        mc=mc,
        raw_mc=mc.copy(),
        entry_mc=teacher.mc,
        entry_h=teacher.h,
        entry_roots=teacher.roots,
        entry_store=teacher.store,
        ledger=ledger,
        raw_ledger=ledger.copy(),
    )
    raw.update({k: v for k, v in c.budget_values(raw, rain, width).items() if k in ("ground", "residual", "imbalance")})
    capacity = 0.4 * plant[:, 0] * plant[:, 1]
    assert not c.check_budget(raw, rain, capacity, scale, False)["projected"]
    raw["imbalance"] = raw["imbalance"] + 0.01
    with pytest.raises(ValueError, match="independent ledger"):
        c.check_budget(raw, rain, capacity, scale, False)
