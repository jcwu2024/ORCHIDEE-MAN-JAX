"""Small invariants for rain timing comparisons without teacher data."""

import numpy as np
import pytest

from research.monthly_coarse_graining.rain_timing import allocate, rain_slots, scenarios


def test_spread_preserves_the_four_six_hour_totals():
    rates = np.array([[0.0, 1.0, 2.0, 3.0]]) / 21600
    for width in (6, 12):
        rain = rain_slots(rates, width).reshape(4, 12)
        np.testing.assert_allclose(rain.sum(axis=1), np.arange(4.0))
        np.testing.assert_array_equal(rain[:, width:], 0.0)
    with pytest.raises(ValueError):
        rain_slots(-rates, 6)


def test_allocation_has_caps_and_fallback_for_unassigned_mass():
    weights = np.zeros((4, 47))
    weights[:3, :2] = [3.0, 1.0]
    a = allocate(weights, [1.0, 1.5, 3.0, 23.5])
    np.testing.assert_allclose(a[:3, :2], [[0.75, 0.25], [1.0, 0.5], [1.0, 1.0]])
    np.testing.assert_allclose(a[2, 2:], 1 / 45)
    np.testing.assert_allclose(a[3], 0.5)
    with pytest.raises(ValueError):
        allocate(weights, [1.0, 1.0, 1.0, 48.0])


def test_rain_controls_preserve_endpoints_and_post_hydrology_mean():
    rng = np.random.default_rng(104)
    rain = rng.random((100, 4))
    rain[rain < 0.25] = 0
    entry = rng.random(101)
    mean = (entry[1:] + 47 * rng.random(100)) / 48
    result = scenarios(rain, entry, mean)
    for x in result.values():
        np.testing.assert_array_equal(x[:, 0], entry[:-1])
        np.testing.assert_allclose((x[:, 1:].sum(axis=1) + entry[1:]) / 48, mean, atol=1e-12)
        assert (x >= 0).all() and (x <= 1).all()
    assert np.any(result["pulse"] != result["shift"])
    np.testing.assert_allclose(np.sort(result["pulse"], axis=1), np.sort(result["shift"], axis=1), atol=1e-12)
