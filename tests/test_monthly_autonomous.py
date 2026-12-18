"""Synthetic tests with no teacher library, meteorological files or fitted weights."""

import numpy as np
import pytest

from research.monthly_coarse_graining.autonomous import encode, features, load_case, model
from research.monthly_coarse_graining.fast_assim import check, kernels


def synthetic():
    tree = np.array(
        [180.0, 200, 340, 380, 720, 100, 3, 0, 72, 14, 105, 21, 2.9, 160, 330, 490, 835, 0.24, 0.22, 0.19, 0.35]
    )
    w = np.tile([296.0, 101000, 0.015, 1.0, -2.0, 0.0001, 0.0, 180.0, 350.0], (365, 4, 1))
    return dict(
        initial=tree,
        params=np.array([0.24, 15, 0.03, 60]),
        env=np.array([5.0, 100.0, 31.0, 0.15, 0.45]),
        co2=np.array([340.0]),
        weather=w,
        start=1962,
    )


def test_only_forcing_inputs_and_no_future_information(tmp_path):
    case = synthetic()
    path = tmp_path / "case.npz"
    np.savez(path, **case)
    raw = load_case(path)
    features0 = features(raw["weather"], raw["co2"], raw["env"])
    raw["weather"][120:, :, 5] = 0.0
    features1 = features(raw["weather"], raw["co2"], raw["env"])
    for left, right in zip(features0, features1, strict=True):
        np.testing.assert_array_equal(left[:120], right[:120])
    assert not np.array_equal(features0[0][120:], features1[0][120:])
    np.savez(path, **case, gpp=np.zeros(365))
    with pytest.raises(ValueError, match="case fields"):
        load_case(path)


def test_radiation_and_temperature_reach_daily_drivers():
    case = synthetic()
    n = features(case["weather"], case["co2"], case["env"])[0].shape[1]
    weights = dict(
        w0=np.zeros((n, 2)),
        b0=np.zeros(2),
        w1=np.zeros((2, 2)),
        b1=np.zeros(2),
        w2=np.zeros((2, 3)),
        b2=np.zeros(3),
        mu=np.zeros(n),
        sd=np.ones(n),
        area_power=1.0,
    )
    x = encode(case, weights)
    np.testing.assert_allclose(x[:, 0], 0.5 * 4 * 180 * 0.0216)
    np.testing.assert_allclose(x[:, 1:3], 22.85)
    np.testing.assert_allclose(x[:, 3], 0.55)
    case["weather"][15, :, 7] = 0.0
    dark = encode(case, weights)
    assert dark[15, 0] == 0
    np.testing.assert_array_equal(x[:15], dark[:15])


def test_carbon_is_conditioned_on_simulated_canopy_and_conserves_mass():
    import jax

    data = synthetic()
    drivers = np.tile([5.0, 23, 24, 0.85, 1.0], (365, 1))
    with jax.enable_x64():
        fwd, _ = kernels(model)

        def forecast(q):
            return check(tuple(map(np.asarray, fwd(data["initial"], data["params"], drivers, q))))

        y = forecast(np.ones(4))
        assert y.shape == (12, 11)
        np.testing.assert_allclose(y[:, 2] - y[:, 4] - y[:, 5], y[:, 3], atol=1e-9)
        assert forecast(np.array([1.0, 1.0, 1.0, 1.01]))[0, 2] > y[0, 2]
        data["initial"][0] *= 0.9
        assert forecast(np.ones(4))[0, 2] < y[0, 2]
