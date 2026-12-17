"""Small controls for the archived PFT14 water-interface diagnostics."""

import numpy as np
import pytest

from jax_orchidee.driver.domain import _paper_model_step_swdown_from_solarang
from research.monthly_coarse_graining.water_interface import linear, phase_cases, score, shortwave, water_cases


@pytest.mark.parametrize(("lon", "lat"), [(179.0, -19.0), (-71.0, 13.0)])
def test_solar_matches_production_and_keeps_clock(lon, lat):
    forcing = np.arange(1.0, 13.0).reshape(3, 4) * 42
    kwargs = dict(split=12, dt_force=21600.0, lon=np.array([[lon]]), lat=np.array([[lat]]))
    expected = [
        _paper_model_step_swdown_from_solarang(forcing.ravel()[k // 12], model_tstep=k, **kwargs)[0, 0]
        for k in range(3 * 48)
    ]
    np.testing.assert_allclose(shortwave(forcing, lon, lat).ravel(), expected, rtol=0, atol=1e-9)
    samples = linear(np.array([[0.0, 12.0, 24.0, 36.0, 48.0]]))
    np.testing.assert_allclose(samples[0], np.arange(1, 49))


def test_shifted_water_permutations_keep_post_step_mean():
    bounds = np.array([0.35, 0.05, 0.96])
    daily = np.array([0.392, 0.562])
    light = np.tile(np.arange(48.0), (2, 1))
    paths = phase_cases(bounds, daily, light)
    for a in paths.values():
        np.testing.assert_array_equal(a[:, 0], bounds[:-1])
        np.testing.assert_allclose((a[:, 1:].sum(1) + bounds[1:]) / 48, daily)
        assert (a >= 0).all() and (a <= 1).all()
    lo, hi = paths["dim_first"], paths["bright_first"]
    np.testing.assert_allclose(np.sort(lo, axis=1), np.sort(hi, axis=1))
    assert ((lo * light).sum(1) < (hi * light).sum(1)).all()
    with pytest.raises(ValueError, match="incompatible"):
        phase_cases(bounds, np.zeros(2), light)


def test_water_clock_and_error_exclude_cancellation():
    a = np.array([0.0, 1.0, 0.5, 0.4])
    cases = water_cases(a, np.array([0.2, 0.4, 0.5]), [0, 2, 3])
    np.testing.assert_allclose(cases["linear"][:, 0], a[:-1])
    np.testing.assert_allclose(cases["linear"][0, -1], 47 / 48)
    np.testing.assert_allclose(cases["monthly"][:, 0], [0.3, 0.3, 0.5])
    report = score(np.array([1.0, 1.0, 1.0]), np.array([0.0, 2.0, 1.0]), [0, 2, 3])
    assert report["bias_pct"] == report["max_month_daily_mean"] == 0
    assert report["absolute_pct"] == pytest.approx(200 / 3)
