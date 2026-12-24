from collections import namedtuple

import numpy as np
import pytest

from research.monthly_coarse_graining.multisoil_grad import checkpoints, compare, run_case


def test_stock_uses_last_day_and_flux_includes_establishment():
    daily = np.arange(24.0).reshape(4, 6)
    x = checkpoints(daily, (2, 4))
    np.testing.assert_array_equal(x, [[3, 4, 8, 9, 7, 8], [9, 10, 20, 21, 13, 14]])


def test_one_bad_axis_cannot_be_hidden_by_larger_fluxes():
    x = np.zeros((4, 3, 6))
    x[0] = 1e6
    y = x.copy()
    y[2, 1, 5] = 1e-5
    gap = compare(x, y, atol=1e-6, rtol=1e-4)
    assert gap["misses"] == 1 and not gap["ok"] and gap["worst"] == [2, 1, 5]
    with pytest.raises(ValueError):
        compare(x, x[0], atol=1e-6, rtol=1e-4)
    x[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        compare(x, y, atol=1e-6, rtol=1e-4)


def test_tangent_includes_perturbed_first_day_and_crosses_once(monkeypatch):
    import jax
    import jax.numpy as jnp

    from research.monthly_coarse_graining import multisoil_grad as g
    from research.monthly_coarse_graining.compact_driver import Days

    Column = namedtuple("Column", "clock")
    start = {"column": Column(0), "params": np.arange(1.0, 5.0)}
    days = Days(None, None, np.arange(367) % 365 == 0, np.arange(1, 368) * 48)

    def linear(q, initial, first, tail):
        values = initial["params"] * q
        cold = jnp.sum(values) * first.new_year
        output = jnp.full((367, 6), cold + jnp.sum(tail.new_year))
        return output, (jnp.ones((366, 5)), tail.end_clock[-1])

    monkeypatch.setattr(g, "forward", linear)
    with jax.enable_x64(True):
        record = run_case(start, days)
        assert record["passed"] and record["prefix_days"] == [7, 28, 365, 367]
        np.testing.assert_allclose(record["base"], 11.0)
        np.testing.assert_allclose(np.asarray(record["jvp"])[:, -1, 3], start["params"])
    g.checked.cache_clear()


def test_class_2_host_guard_binds_only_verified_raw_table():
    from types import SimpleNamespace

    import jax

    from research.monthly_coarse_graining import compact_water as water
    from research.monthly_coarse_graining.multisoil_grad_static import production_start

    Site = namedtuple("Site", "water heat")
    dz = np.asarray([0, 10, 20, 30, 50, 90, 150, 250, 350, 450, 600], dtype=np.float64)
    with jax.enable_x64(True):
        heat = SimpleNamespace(njsc=np.array([2]))
        clean = Site(water.build_config(dz, dz.cumsum(), njsc=[2]), heat)
        original = dict(site=clean)
        prepared = production_start(original)
        assert type(prepared["site"].water) is water.StaticUSDA2
        assert type(original["site"].water) is water.WaterConfig
        assert type(jax.tree.map(lambda x: x, prepared)["site"].water) is water.StaticUSDA2
        with pytest.raises(ValueError):
            production_start(prepared)
        with pytest.raises(ValueError):
            production_start({"site": Site(water.build_config(dz, dz.cumsum(), njsc=[1]), heat)})


def test_native_gradient_prefix_keeps_later_failures_separate():
    from research.monthly_coarse_graining.multisoil_grad_native import comparison

    a = np.zeros((364, 6))
    x = np.zeros((4, 364, 6))
    b, y = a.copy(), x.copy()
    b[28, 4], y[2, -1, 3] = 2e-8, -1e-7
    early = comparison(a, b, b, x, y, 28)
    full = comparison(a, b, b, x, y, 364)
    assert all(v["ok"] for v in early.values())
    assert full["native_control"]["ok"]
    assert full["daily"]["misses"] == full["directions"]["misses"] == 1
    assert full["directions"]["worst"] == [2, 363, 3]
    with pytest.raises(ValueError):
        comparison(a[:28], b[:28], b[:28], x[:, :28], y[:, :28], 364)
