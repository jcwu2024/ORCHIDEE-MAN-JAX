"""Threshold diagnostics and reduced thermal closure without the teacher archive."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import enerbil as en
from research.monthly_coarse_graining.threshold_energy import exchange_speed, update_temperature
from research.monthly_coarse_graining.threshold_events import mask
from research.monthly_coarse_graining.threshold_gate import eligible
from research.monthly_coarse_graining.threshold_panel import compare, first_single


def test_mask_is_positive_support_only():
    r = np.zeros((4, 11))
    r[1, [1, 7]] = [1e-30, 1.0]
    r[2, 7] = 1
    r[3, 10] = 1
    np.testing.assert_array_equal(mask(r), [0, 130, 128, 1024])
    assert first_single(mask(r)) == 3
    assert first_single(mask(r[:2])) == 0


def test_initial_screen_excludes_full_and_already_single_support():
    assert eligible(510)
    assert eligible(384)
    assert not eligible(128)
    assert not eligible(2046)
    assert not eligible(0)


@pytest.mark.parametrize("day", [1, 7, 15, 31])
def test_prefix_is_in_denominator_and_month_boundaries_are_fixed(day):
    flux = np.ones((365, 2))
    flux[0] = 1000
    y = np.zeros((365 - day, 23))
    y[:, [0, 5, 13]] = 1
    y[58 - day, 0] = 0
    y[59 - day, 0] = 2
    y[59 - day, 5] = 3
    y[58 - day, 6] = 12
    y[-1, 10:12] = [11, 7]
    truth = np.full(365, 2)
    truth[:day] = 4
    result = compare(y, day, flux, [10, 8], truth, np.zeros(365))
    assert result["monthly_pct"] == pytest.approx(200 / 364)
    assert result["annual_gpp_delta"] == 0
    assert result["npp_abs"] == 2
    assert result["water_mae"] == 1
    assert result["mask_days"] == 0
    assert result["mask15"] == (2 if day < 15 else 4)
    assert result["zero_days"] == 1
    assert result["agb_error"] == 1 and result["bgb_error"] == -1


def test_surface_balance_and_linearized_saturation():
    with jax.enable_x64():
        t = 300.0
        pb = 1000.0
        q = en.qsat_moisture_qsatcalc(jnp.array([t]), jnp.array([pb]))[0]
        env = jnp.array([t, pb, q, 0.0, q, 1.5, 0.0, en.C_STEFAN * t**4, t - 273.15])
        coeff = jnp.array([0.0, 0.8, 1.0, 1.0, 2.0, 25.0])
        v = exchange_speed(env, t, q, jnp.array([2.6, 0.0016, 10.2]))
        assert 0 < v < 1

        def warm(sw):
            return update_temperature(env.at[3].set(sw), t, q, v, 0.1, coeff)

        np.testing.assert_allclose(warm(0.0), [t, q], atol=1e-12, rtol=0)
        new, linear = warm(500.0)
        slope = en.qsat_moisture_dev_qsatcalc(jnp.array([t]), jnp.array([pb]))[0]
        assert new > t
        assert float(linear - q) == pytest.approx(float(slope * (new - t)), abs=1e-13)
        assert float(jax.grad(lambda sw: warm(sw)[0])(500.0)) == pytest.approx(float(new - t) / 500.0)
