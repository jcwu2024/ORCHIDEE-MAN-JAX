"""Synthetic tree, clock, conditioning and AD checks on the M96 mineral branch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_monthly_large_model as cases
from jax.experimental import checkify

from research.monthly_coarse_graining import (
    bridge_origin_data,
    checked_fit,
    compact_water,
    daily_fit,
    large_boundary,
    large_loss,
    large_runtime,
    multisoil_net,
    teacher50_data,
)
from research.monthly_coarse_graining import daily_boundary as net

template = cases.template


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def mineral(site, code):
    dz = jnp.asarray([0.0, 10.0, 20.0, 30.0, 50.0, 90.0, 150.0, 250.0, 350.0, 450.0, 600.0])
    heat = site.heat._replace(njsc=jnp.asarray([code]))
    water = compact_water.build_config(dz, dz.cumsum(), njsc=[code])
    return site._replace(heat=heat, water=water)


def test_properties_and_admission():
    f = jax.jit(checkify.checkify(multisoil_net.features))
    rows = []
    for code in (1, 2, 3, 4, 5, 7):
        error, row = f(jnp.array([code]))
        error.throw()
        raw = multisoil_net.properties([code])
        ks, alpha, n, residual, saturated, field, wilt, quartz, capacity = raw
        assert ks > 0 and alpha > 0 and n > 1
        assert 0 < residual <= wilt < field < saturated < 1
        assert 0 < quartz < 1 and capacity > 1e6
        assert np.isfinite(row).all()
        rows.append(row)
    np.testing.assert_array_equal(rows[1], np.zeros(9))
    assert np.unique(rows, axis=0).shape == (6, 9)
    for code in (0, 6, 8, -1, 12, 13):
        assert f(jnp.array([code]))[0].get()
    for code in (1, [1.0], [1, 2]):
        with pytest.raises(ValueError, match="USDA"):
            multisoil_net.features(code)


def synthetic(template, code, n):
    norm, site, column, params, seed, days = cases.inputs(template, n=n)
    site = mineral(site, code)
    sample = daily_fit.Sample(
        net.initial_vector(column),
        net.atmosphere(days),
        days.air.qair,
        jnp.full((n, 8), 0.1).at[:, -1].set(days.new_year),
        net.Fields(
            jnp.ones((n, 48)),
            days.air.qair,
            jnp.ones((n, 48)),
            jnp.full((n, 48, 11), 297.0),
            jnp.ones((n, 48, 11)),
        ),
        jnp.ones((n, 11)),
        jnp.broadcast_to(site.initial_roots, (n, 11)),
    )
    case = bridge_origin_data.Case(site, column, params, seed, days)
    return norm, teacher50_data.Example(case, params, sample, jnp.zeros((n, 6)))


def test_conditional_gradient_and_missing_soil(template):
    p = large_boundary.initialize("m96_soil")
    assert sum(a.size for a in jax.tree.leaves(p)) == large_runtime.COUNTS["m96_soil"]
    norm, example = synthetic(template, 7, 4)
    case = example.case
    site = case.site
    bad = site._replace(heat=site.heat._replace(njsc=jnp.array([1])))
    with pytest.raises(ValueError, match="inconsistent mineral"):
        multisoil_net.item(example._replace(case=case._replace(site=bad)), "conditional")
    args = multisoil_net.item(example, "conditional")
    np.testing.assert_array_equal(args[-1], [7])
    assert multisoil_net.item(example, "joint")[0] is site
    with pytest.raises(ValueError, match="requires site"):
        large_loss.conditional(p, norm, *example.item("conditional"))
    checked = checked_fit.preserve_checks(large_loss.conditional)
    fn = jax.jit(checkify.checkify(jax.value_and_grad(checked, has_aux=True)))
    error, ((loss, _), grad) = fn(p, norm, *args)
    error.throw()
    assert np.isfinite(loss) and np.isfinite(grad["soil"]).all()
    assert np.all(np.linalg.norm(grad["soil"], axis=0) > 0.0)
    assert np.all(np.linalg.norm(grad["soil"], axis=1) > 0.0)


def test_cold_and_annual_reset_with_fixed_inputs(template):
    norm, site, column, params, seed, days = cases.inputs(template)
    p = large_boundary.initialize("m96_soil")

    run = jax.jit(checkify.checkify(large_loss.unroll))
    forecasts = []
    for code in (1, 2, 3, 4, 5, 7):
        current = mineral(site, code)
        error, (end, (daily, pred)) = run(p, norm, current, column, params, seed, days)
        error.throw()
        np.testing.assert_array_equal(daily.clock, days.end_clock)
        np.testing.assert_allclose(daily.carbon.balance, 0.0, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(pred.roots[:2, 2:], 0.0)
        assert np.all(np.asarray(pred.roots[2:, 2:]) > 0.0)
        assert end.clock == 192
        forecasts.append(pred.end.stempdiag)
        if code == 2:
            old = large_boundary.initialize("m96")
            error, original = run(old, norm, current, column, params, seed, days)
            error.throw()
            jax.tree.map(
                lambda a, b: np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-12),
                original,
                (end, (daily, pred)),
            )
    for day in (0, 1, 2, 3):
        assert np.unique(np.asarray(forecasts)[:, day, 0, 0]).size == 6
    mixed = current._replace(heat=site.heat)
    error, _ = run(p, norm, mixed, column, params, seed, days)
    assert error.get()


def test_observed_material_contract_and_prefix(template, monkeypatch, tmp_path):
    """Check the receipt-to-channel mapping with in-memory synthetic inputs."""
    from research.monthly_coarse_graining import large_data, multisoil_labels, multisoil_net_probe

    probe = multisoil_net_probe
    key = next(iter(probe.common.SITES))
    code = probe.common.SITES[key]
    _, ex = synthetic(template, code, 30)
    site = ex.case.site
    materials = {k: table[code - 1] for k, table in multisoil_net.hy._HYDROL_SOIL_PARAMETER_DEFAULTS.items()}
    materials.update(
        porosity=multisoil_net.th.SMCMAX_USDA[code - 1],
        quartz=multisoil_net.th.QZ_USDA[code - 1],
        dry_solid_capacity=multisoil_net.th.SO_CAPA_DRY_NS_USDA[code - 1],
    )
    dates = ex.case.days._replace(new_year=np.arange(30) == 0)
    start = ex.case._asdict()
    del start["days"]
    fields = {k: np.zeros(30) for k in large_data.FIELDS}
    fields.update(clock=dates.end_clock, obs=ex.obs)
    labels = {"inputs": "digest", "arms": {"base": {"1965": {"report": "stamp"}}}}

    def sealed(folder, name, stage, *args):
        assert name == key
        return (labels, "pin") if stage == "labels" else (dict(materials=materials), "digest")

    def forcing(folder, name, *, last, digest, with_raw):
        assert name == key and last == 1965 and digest == "digest" and with_raw
        return start, dates, {}, digest

    def block(folder, info, params, *, through):
        assert info is labels and through == 1965
        yield through, {}, fields, None, None

    monkeypatch.setattr(probe.common, "station", lambda root, key: tmp_path)
    monkeypatch.setattr(probe.common, "verified", sealed)
    monkeypatch.setattr(probe.inputs, "load", forcing)
    monkeypatch.setattr(multisoil_labels, "read", block)
    monkeypatch.setattr(daily_fit, "sample", lambda *args: ex.sample)
    current, row = probe.load(tmp_path, key)
    assert current.case.site is site and row["block"] == "stamp"
    np.testing.assert_array_equal(row["features"], multisoil_net.features(site.heat.njsc))
    assert probe.prefix(current, probe.WINDOW).obs.shape == (7, 6)
    materials["ks"] *= 2
    with pytest.raises(AssertionError):
        probe.load(tmp_path, key)
