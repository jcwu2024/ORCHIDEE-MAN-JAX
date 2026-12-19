"""Focused calendar, local input and source-budget controls for the diagnosis."""

import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import long_transition as mod


def canopy(x):
    return mod.CanopyInputs(jnp.full(48, x), jnp.full(48, 2 * x), x, 2 * x, 3 * x, 4 * x, 5 * x)


def test_local_substitutions_keep_independent_inputs_and_grouped_area():
    a, b = canopy(1.0), canopy(7.0)
    q = mod.substitute(a, b, mod.mask_of(("humrel", "area", "tide")))
    np.testing.assert_array_equal(q.humrel, b.humrel)
    np.testing.assert_array_equal(q.qsurf, a.qsurf)
    assert q.lai == b.lai and q.veget == b.veget and q.inundation == b.inundation
    assert q.vcmax == a.vcmax and q.temp_growth == a.temp_growth
    for x, y in zip(mod.substitute(a, b, mod.mask_of(mod.LOCAL["original"])), a, strict=True):
        np.testing.assert_array_equal(x, y)
    for x, y in zip(mod.substitute(a, b, mod.mask_of(mod.LOCAL["physical"])), b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_annual_flux_totals_and_means_keep_years_separate():
    values = np.r_[np.full(365, 1.0), np.full(365, 2.0)]
    np.testing.assert_array_equal(mod.annual_values(values, total=True), [365, 730])
    np.testing.assert_array_equal(mod.annual_values(np.stack((values, values * 2), 1)), [[1, 2], [2, 4]])


def test_source_optical_levels_are_inclusive_at_exact_threshold():
    table = np.array([0.0, 0.1, 0.7, 1.0])
    lai = np.array([0.699999, 0.7, 0.700001, 1.2])
    np.testing.assert_array_equal(mod.optical_layers(lai, table), [2, 3, 3, 3])


def test_leaf_budget_discrepancy_retains_source_signs():
    def array(v):
        return np.array([[v] * 12, [v] * 12])

    a = {k: array(0.0) for k in ("allocation", "draw", "credit", "dead", "turnover")}
    b = {k: array(0.0) for k in a}
    a["allocation"] = array(1.0)
    a["draw"] = array(0.3)
    a["credit"] = array(0.05)
    b["dead"] = array(0.2)
    a["turnover"] = array(0.4)
    out = mod.prefix_leaf_budget(a, b, 2)
    np.testing.assert_allclose(out["net_difference"], 2 * (1 - 0.3 + 0.05 + 0.2 - 0.4), atol=1e-14)


def test_resource_proxy_separates_soil_humidity_temperature_and_weekly_water():
    geo = carbon.CarbonGeometry(jnp.full(11, 1 / 11), jnp.full(11, 1 / 11))
    pred = mod.resource_factors(jnp.asarray(0.99), jnp.full(11, 298.15), jnp.full(11, 0.98), geo)
    ref = mod.resource_factors(jnp.asarray(0.85), jnp.full(11, 288.15), jnp.full(11, 0.8), geo)
    np.testing.assert_allclose(pred["resource"], 0.98, atol=1e-14)
    np.testing.assert_allclose(ref["resource"], 0.4, atol=1e-14)
    np.testing.assert_allclose(mod.resource_swap(pred, ref, "soil_humidity"), 0.8, atol=1e-14)
    np.testing.assert_allclose(mod.resource_swap(pred, ref, "soil_temperature"), 0.49, atol=1e-14)
    np.testing.assert_allclose(mod.resource_swap(pred, ref, "growth_water"), 0.85, atol=1e-14)


def test_annual_control_matches_flux_sums_and_stock_endpoints():
    from research.monthly_coarse_graining.compact_run import OBS

    a = np.arange(mod.DAYS * 6, dtype=float).reshape(mod.DAYS, 6) / 100.0 + 1.0
    b = a + 0.1
    b[0, 0] = 0.0
    rows = []
    for i in range(mod.YEARS):
        s = slice(i * 365, (i + 1) * 365)

        def values(x):
            return {key: float(x[s, j].sum()) if j in (0, 1, 4, 5) else float(x[s, j][-1]) for j, key in enumerate(OBS)}

        zero = dict(
            physical=int((a[s, 0] == 0).sum()),
            predicted=int((b[s, 0] == 0).sum()),
            mismatches=int(((a[s, 0] == 0) != (b[s, 0] == 0)).sum()),
        )
        rows.append(dict(first_year=1963 + i, last_year=1963 + i, physical=values(a), predicted=values(b), zero=zero))
    assert mod.compare_annual(b, rows, a)["passed"]
    b[367, 0] += 1.0
    control = mod.compare_annual(b, rows, a)
    assert not control["passed"] and not control["rows"][1]["predicted"]["passed"]


def test_reconstructed_budget_matches_original_carbon_day():
    stocks = jnp.array(
        [
            40.0,
            12.0,
            13.0,
            20.0,
            18.0,
            17.0,
            0.5,
            0.1,
            1.0,
            0.2,
            1.0,
            0.2,
            5.0,
            25.0,
            180.0,
            400.0,
            600.0,
            0.1,
            0.2,
            0.3,
            0.4,
        ]
    )
    lai = 0.0153 * stocks[0]
    state = carbon.CompactCarbonState(
        stocks,
        jnp.asarray(0.9),
        jnp.full(11, 298.0),
        jnp.full(11, 0.9),
        jnp.asarray(298.0),
        lai,
        jnp.asarray(40.0),
        jnp.asarray(24.85),
        jnp.asarray(20.0),
        1 - jnp.exp(-lai),
        jnp.asarray(False),
    )
    forcing = carbon.CompactCarbonForcing(
        jnp.full(48, 0.04), jnp.full(48, 298.0), jnp.full(48, 0.9), jnp.full((48, 11), 298.0), jnp.full((48, 11), 0.9)
    )
    params = jnp.array([65.0, 0.01, 0.3, 90.0])
    geometry = carbon.CarbonGeometry(jnp.full(11, 1 / 11), jnp.full(11, 1 / 11))
    new, diag = carbon.carbon_step(state, forcing, params, geometry)
    assert bool(diag.valid)
    budget = mod.carbon_budget(stocks, forcing, params, geometry, diag.resource, diag.gpp)
    np.testing.assert_allclose(budget["carbon"], new.carbon, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        [budget["npp"], budget["maintenance"], budget["growth"]],
        [diag.npp, diag.resp_maint, diag.resp_growth],
        atol=1e-12,
        rtol=0.0,
    )
