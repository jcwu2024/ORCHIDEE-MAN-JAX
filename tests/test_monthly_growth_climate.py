"""Small checks for units, annual stock bookkeeping and station weighting."""

import numpy as np

from research.monthly_coarse_graining import growth_climate as weather


def test_climate_uses_half_hour_rain_depth_and_hectopascals():
    shape = (365, 48)
    data = {
        "temp_air": np.full(shape, 298.15),
        "precip_rain": np.full(shape, 0.1),
        "qair": np.full(shape, 0.01),
        "pb": np.full(shape, 1000.0),
        "swdown": np.full(shape, 166.0),
    }
    got = weather.climate(data)
    np.testing.assert_allclose(
        [got[k] for k in weather.CLIMATE],
        [25, 0, 1752, 0, 10, 3.1677777175 - 100 * 0.01 / 0.62578, 166],
        rtol=1e-9,
        atol=1e-10,
    )


def test_period_growth_removes_inherited_stock_error():
    # Carbon columns are in order GPP, NPP, maintenance, growth respiration.
    teacher = np.array([[6, 4, 10, 5, 3, 2], [10, 7, 12, 7, 3, 2], [15, 8, 12, 7, 3, 2]], dtype=float)
    model = teacher + np.array([[1, -1, 1, 1, 0, 0], [4, -2, 2, 1, 1, 0], [2, -2, 1, 0, 1, 0]])
    process = np.arange(12, dtype=float).reshape(3, 4)
    stats = weather.period_metrics(teacher, model, process, slice(1, 3))
    assert stats["stock_end_bias_AGB"] == 2
    assert stats["stock_mae_AGB"] == 3
    assert stats["growth_ref_AGB"] == 9
    assert stats["growth_bias_AGB"] == 1
    assert stats["growth_bias_BGB"] == -1
    assert stats["flux_bias_NPP"] == 0.5
    assert stats["process_mae_humrel"] == 6
    initial = weather.period_metrics(teacher, model, process, slice(0, 1))
    assert initial["growth_bias_AGB"] == 1
    assert initial["growth_ref_AGB"] == 6


def test_station_rank_statistics_handle_ties_and_constant_context():
    x = [1.0, 2.0, 2.0, 4.0, 5.0, 6.0]
    assert weather.rank_cor(x, x) == 1
    assert weather.rank_cor(x, [-v for v in x]) == -1
    assert weather.rank_cor(x, x, [0.0] * len(x)) == 1
    assert weather.rank_cor(x, x, x) is None
    rows = [{"x": a, "y": b} for a, b in zip(x, [1, 2, 2, 4, 5, -5], strict=True)]
    summary = weather.association(rows, "x", "y", "", np.arange(len(x)) < 5)
    assert 0 < summary["rho"] < 1
    assert summary["rho_trimmed"] == 1
    assert summary["rho_loo_min"] < summary["rho"] < summary["rho_loo_max"]
