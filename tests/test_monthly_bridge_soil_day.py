import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_day as day
from research.monthly_coarse_graining import root_replay


def fake_batch():
    return day.Dawn(
        jnp.zeros((2, 48, 13)),
        jnp.zeros((2, 8)),
        jnp.full((2, 11), 0.06),
        jnp.asarray([[0.0, 0.0, *([1 / 9] * 9)]] * 2),
        jnp.array([0.5, 0.8]),
    )


def test_first_previous_and_year_boundary_inputs_are_separate_from_targets():
    # Only site zero, arm zero required.
    n = 366
    y = np.arange(n, dtype=np.float64)[None, None, :]
    x = dict(
        weather=np.zeros((1, n, 48, 13)),
        plant=np.zeros((1, 1, n, 8)),
        initial_h=np.array([-1.0]),
        initial_mc=-2 * np.ones((1, 11)),
        reset=-3 * np.ones((1, 11)),
    )
    for k, tail in (("mc", (11,)), ("roots", (11,)), ("profile", (48, 11)), ("h", (48,)), ("growth", (48,))):
        x[k] = np.broadcast_to(y.reshape(1, 1, n, *([1] * len(tail))), (1, 1, n, *tail))
    x["h"] = x["h"] + np.arange(48)[None, None, None, :] / 100
    dawn, target = day.extract(x, np.array([[0, 1], [364, 365]]))
    np.testing.assert_allclose(dawn.h, [[-1, 0.47], [363.47, 364.47]])
    np.testing.assert_array_equal(dawn.mc[..., 5], [[-2, 0], [363, 364]])
    np.testing.assert_array_equal(dawn.roots[..., 5], [[-3, 0], [363, -3]])
    np.testing.assert_array_equal(target.mc[..., 5], [[0, 1], [364, 365]])
    for bad in ([-1], [58 * 5 * 1460], [1.2]):
        with pytest.raises(ValueError):
            day.extract(x, bad)


def test_mask_does_not_read_storage_and_uptake_uses_physical_root_scan():
    b = fake_batch()
    p = day.initialize(43)
    norm = day.normalization(dict(weather_center=[0.0] * 13, weather_divisor=[1.0] * 13))
    altered = b._replace(mc=jnp.ones_like(b.mc) * 0.27)
    a, c = [day.predict(p, norm, v, False) for v in (b, altered)]
    jax.tree.map(np.testing.assert_array_equal, a, c)
    changed = day.predict(p, norm, altered, True)
    assert np.any(np.abs(changed.h - a.h) > 1e-6)
    assert np.all((changed.mc >= 0) & (changed.mc <= 0.41))
    for i in range(2):
        roots, h, growth = root_replay.day(b.roots[i], changed.profile[i])
        np.testing.assert_array_equal(changed.roots[i], roots)
        np.testing.assert_allclose(changed.h[i], h, rtol=1e-6)
        np.testing.assert_allclose(changed.growth[i], growth, rtol=1e-6)
        assert np.all(changed.roots[i, :2] == 0)


def test_positive_only_profile_loss_handles_no_wet_labels_and_dry_storage():
    b = fake_batch()
    norm = day.normalization(dict(weather_center=[0.0] * 13, weather_divisor=[1.0] * 13))
    pred = day.predict(day.initialize(71), norm, b, True)
    target = day.Target(*[jnp.zeros_like(x) for x in pred[:5]])
    v = day.losses(pred, target)
    assert len(v) == 8 and np.isfinite(v).all() and v[5] == 0
    z = day.transformed(jnp.array([0.0, 0.05695, 0.057, 0.071, 0.41]))
    assert z[1] < 0 and z[2] == 0
    np.testing.assert_allclose(z[3], np.arcsinh(1.0), atol=3e-7)
    np.testing.assert_allclose(day.WILT + day.INTERVAL * jnp.sinh(z), [0.0, 0.05695, 0.057, 0.071, 0.41], atol=1e-7)
