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


def test_direct_native_reopens_the_original_binding_and_never_rewrites_the_deck(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver import reference_layout
    from research.monthly_coarse_graining import multisoil_grad_native as gn
    from research.monthly_coarse_graining import native_return

    folder = tmp_path / "native-01" / "1961"
    folder.mkdir(parents=True)
    manifest = folder / "used_run.def"
    deck = b"fixture"
    manifest.write_bytes(deck)
    proof = dict(deck=gn.sha(deck), parameter_readback=[1, 2, 3, 4], arjv=1.5, site="station")
    opened = []

    def context(config, *, year, used_run_def_path, reference_run_dir):
        opened.append((used_run_def_path, year))
        return SimpleNamespace(binding=SimpleNamespace(run_id=str(used_run_def_path)))

    monkeypatch.setattr(d, "prepare_paper_1961_driver_context", context)
    monkeypatch.setattr(d, "_source_clock_setup", lambda ctx: ctx)
    monkeypatch.setattr(d, "_paper_native_initialization_context", lambda ctx, year: ctx)
    monkeypatch.setattr(native_return, "effective", lambda ctx, p, a: (p, a))
    monkeypatch.setattr(
        reference_layout, "resolve_paper_landpoint_reference", lambda root, site: SimpleNamespace(output_dir=root)
    )
    _, _, checks = gn.native_context(tmp_path, folder, proof, deck)
    assert checks["run_id"] == str(manifest)
    with pytest.raises(ValueError):
        gn.native_context(tmp_path, folder, proof, b"changed")
    assert opened == [(manifest, 1961)] and manifest.read_bytes() == deck


def test_only_one_constant_cell_is_passed_to_salinity_control():
    from research.monthly_coarse_graining.multisoil_grad_native import static_salinity

    series = np.full((28, 48, 1), 12.5)
    np.testing.assert_array_equal(static_salinity(series, 28), [12.5])
    series[:, 2] = 14.0
    with pytest.raises(AssertionError):
        static_salinity(series, 28)
    with pytest.raises(ValueError):
        static_salinity(series[:1], 28)
