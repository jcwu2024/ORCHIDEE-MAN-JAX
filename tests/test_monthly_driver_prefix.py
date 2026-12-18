"""Small dependency checks for the paper forcing clock."""

from dataclasses import replace

import numpy as np

from jax_orchidee.driver.domain import PaperPointForcingCache, _forcing_model_step_from_cached_point


def _cache():
    number = np.arange(1, 9, dtype=float).reshape(-1, 1, 1)
    return PaperPointForcingCache(
        Tair=280 + number,
        PSurf=90000 + number,
        Qair=0.001 * number,
        Wind_E=number,
        Wind_N=number,
        Rainf=number * 1e-5,
        Snowf=number * 1e-6,
        SWdown=number * 20,
        LWdown=200 + number,
        Areas=np.ones((1, 1)),
        contfrac=np.ones((1, 1)),
        Height_Lev1=2.0,
        Height_Levuv=10.0,
    )


def _series(cache, field):
    return np.array(
        [
            getattr(
                _forcing_model_step_from_cached_point(
                    cache,
                    model_tstep=k,
                    split=12,
                    nb_spread=6,
                    lon=np.array([[90.0]]),
                    lat=np.array([[0.0]]),
                ),
                field,
            ).item()
            for k in range(96)
        ]
    )


def _changed(cache, field, record):
    values = getattr(cache, field).copy()
    values[record - 1] += 1.0
    return replace(cache, **{field: values})


def test_initial_predecessor_and_next_day_dependencies():
    cache = _cache()
    temp = _series(cache, "Tair")
    assert np.isclose(temp[0], (11 * 284 + 281) / 12)
    assert temp[11] == 281
    assert temp[12] == 281 + 1 / 12
    assert np.flatnonzero(_series(_changed(cache, "Tair", 4), "Tair") != temp)[0] == 0
    for field in ("Tair", "Rainf", "SWdown"):
        base = _series(cache, field)
        altered = _series(_changed(cache, field, 5), field)
        assert np.array_equal(base[:48], altered[:48])
        assert np.flatnonzero(base != altered)[0] == 48


def test_precipitation_and_shortwave_use_current_record():
    cache = _cache()
    rain = _series(cache, "Rainf")
    np.testing.assert_allclose(rain[:6], 2e-5)
    np.testing.assert_array_equal(rain[6:12], 0)
    changed = _series(_changed(cache, "Rainf", 4), "Rainf")
    assert np.flatnonzero(rain != changed)[0] == 36
