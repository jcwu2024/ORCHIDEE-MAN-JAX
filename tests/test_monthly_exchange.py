"""Tests of the single-column interception and heat diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.exchange import correction, fit_energy, interception, wind_at_2m


def test_wind_height_with_roughness_above_or_below_scalar_level():
    speed = np.array([4.0, 5.0, 0.0])
    rough = np.array([0.1, 2.7, 1.0])
    expected = np.maximum(0.1, abs(speed * np.log(2 / rough) / np.log(10 / rough)))
    np.testing.assert_allclose(wind_at_2m(speed, rough), expected, rtol=1e-6)


@pytest.mark.parametrize("start,rain,evap", [(0.0, 0.0, 0.0), (0.0, 0.01, 0.0), (0.05, 1.0, 0.02), (0.001, 0.0, 0.005)])
def test_canopy_mass_balance_with_overflow_and_depletion(start, rain, evap):
    with jax.enable_x64():
        lai = 1.1
        capacity = 0.1 * lai * (1 - np.exp(-lai))
        store, ground = interception(start, capacity, lai, rain, evap)
        assert float(store) <= capacity + 1e-12
        assert float(store + ground + evap - start) == pytest.approx(rain, abs=1e-12)
        if rain == 1.0:
            assert float(store) == pytest.approx(capacity)
        if evap > start:
            assert float(store) == pytest.approx(start - evap)


def test_no_future_calibration_rows():
    env = np.tile([299.0, 1000.0, 0.01, 120.0, 0.02, 1.0, 0.0, 390.0, 25.0], (4, 48, 1))
    keys = ("wspeed", "surface_temp", "pb", "drag", "rho", "qsat_new", "qair", "bare", "wet", "transpir")
    values = (2.0, 300.0, 1000.0, 0.02, 1.1, 0.021, 0.01, 0.001, 0.001, 0.05)
    data = {k: np.full((4, 48), v) for k, v in zip(keys, values, strict=True)}
    a = fit_energy(env, data, 3)
    for v in data.values():
        v[[0, 3]] = np.nan
    env[[0, 3]] = np.nan
    b = fit_energy(env, data, 3)
    for u, v in zip(a, b, strict=True):
        assert np.isfinite(u).all()
        np.testing.assert_array_equal(u, v)


def test_correction_endpoints():
    def adjust(beta):
        return correction(jnp.array(300.0), jnp.array(1000.0), 1.1, 0.02, beta, 0.20)

    assert float(adjust(1.0)) == pytest.approx(0.20)
    assert 0 < float(adjust(0.0)) < float(adjust(0.5)) < 0.20
