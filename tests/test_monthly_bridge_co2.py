"""In-memory controls for a neural-only B22 diagnostic."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_co2 as co2


def test_only_network_co2_can_change():
    with jax.enable_x64(True):
        w = jnp.arange(3 * 48 * 13, dtype=jnp.float64).reshape(3, 48, 13)
        w = w.at[..., -1].set(jnp.array([320.0, 346.3, 387.99])[:, None])
        change = jax.jit(co2.network_input)
        for slope in co2.SLOPES.values():
            y = change(w, jnp.asarray(slope))
            np.testing.assert_array_equal(y[..., :-1], w[..., :-1])
            np.testing.assert_array_equal(y[:2], w[:2])
            np.testing.assert_allclose(y[2, :, -1], 346.3 + slope * (387.99 - 346.3), rtol=0, atol=1.0e-12)
            if slope == 1.0:
                np.testing.assert_array_equal(y, w)
        np.testing.assert_array_equal(w[2, :, -1], 387.99)
        with pytest.raises(ValueError):
            change(w[:, 1:], jnp.asarray(0.5))


def test_original_annual_input_and_training_range_are_required():
    norm = SimpleNamespace(weather=SimpleNamespace(offset=[320.38], divisor=[20.0]))
    native = np.r_[np.linspace(318.57, 346.3, 24), np.linspace(348.17, 387.99, 24)]
    cc = np.repeat(native, 365)[:, None] * np.ones((1, 48))
    np.testing.assert_array_equal(co2.check_input(cc, norm), native)
    cc[-1, -1] = 300.0
    with pytest.raises(AssertionError):
        co2.check_input(cc, norm)
    cc[-365:] = 399
    with pytest.raises(AssertionError):
        co2.check_input(cc, norm)


def test_verify_exposure_detects_physical_or_prefix_changes(monkeypatch):
    monkeypatch.setattr(co2, "TRAIN", 2)
    air = np.asarray([[317.0], [346.3], [348.3], [362.3]])
    held = np.minimum(air, co2.LIMIT)
    co2.verify_exposure(air, held, air, 0)
    co2.verify_exposure(air, air, air, 1)
    co2.verify_exposure(air, (air + held) / 2, air, 0.5)
    with pytest.raises(AssertionError):
        co2.verify_exposure(air, held, held, 0)
    with pytest.raises(AssertionError):
        co2.verify_exposure(air, held, air, 0.5)
    held[0, 0] += 1.0
    with pytest.raises(AssertionError):
        co2.verify_exposure(air, held, air, 0)


def test_registration_and_reference():
    assert co2.sha(co2.PLAN) == co2.PLAN_SHA
    assert co2.BASE.as_posix().endswith("bridge_644ca7bf/co2")
    assert set(co2.CONTROL) == {43, 71}
    assert len(co2.long.MAIN) == 8
    assert co2.TRAIN % co2.ref.BLOCK == 0
    assert co2.SLOPES == dict(full=1.0, half=0.5, hold=0.0)
