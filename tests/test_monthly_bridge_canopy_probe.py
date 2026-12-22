"""B24a LAI and isolated C3 diagnostic controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_canopy_probe as p


def test_layer_count_uses_exact_inclusive_boundary():
    t = np.arange(21.0) * 0.1
    lai = np.array([0.0, np.nextafter(t[2], 0.0), t[2], np.nextafter(t[2], 1.0), t[-1], 3.0])
    np.testing.assert_array_equal(p.layers(lai, t), [1, 2, 3, 3, 20, 20])
    with pytest.raises(ValueError):
        p.layers(lai, t[:-1])


def synthetic(monkeypatch):
    n = 4
    monkeypatch.setattr(p, "DAYS", n)
    table = np.arange(21.0) * 0.1
    gpp = np.full((n, 48), 0.01)
    active = np.ones_like(gpp, bool)
    h = np.full_like(gpp, 0.5)
    sun = np.ones_like(gpp)
    sun[:, :12] = 0.0
    days = SimpleNamespace(air=SimpleNamespace(swdown=sun), end_clock=35040 + 48 * np.arange(1, n + 1))
    fields = dict(lai=np.array([0.11, 0.21, 0.11, 0.051]), vcmax=np.ones(n) * 60, humrel=h, qsurf=h * 0.04)
    truth = dict(
        lai=np.array([0.1, 0.19, 0.12, 0.11]),
        vcmax=fields["vcmax"],
        humrel=h - 0.1,
        qsurf=h * 0.04 + 0.001,
        obs=np.full((n, 6), 0.45),
        active=active,
    )
    direct = gpp.copy()
    direct[1] *= 0.5
    direct[-1, 0] = 0
    return days, table, fields, truth, (gpp, active), (gpp.copy(), active.copy()), (direct, direct > 0)


def test_replayed_plant_activity_and_light_weighted_quantities(monkeypatch):
    args = synthetic(monkeypatch)
    z, e = p.daily_values(*args)
    assert e == 0
    np.testing.assert_array_equal(z["layers"], [2, 3, 2, 1])
    np.testing.assert_array_equal(z["physical_layers"], [2, 2, 2, 2])
    np.testing.assert_array_equal(z["active_changes"], [0, 0, 0, 1])
    np.testing.assert_array_equal(z["sun"], 36)
    np.testing.assert_allclose(z["h_abs_sum"], 3.6)
    np.testing.assert_allclose(z["h_bias_sum"], 3.6)
    np.testing.assert_allclose(z["q_bias_sum"], -36.0)
    np.testing.assert_allclose(z["q_abs_sum"], 36.0)
    np.testing.assert_allclose(z["changed_gpp"], [0.48, 0.24, 0.48, 0.47])
    z["physical_layers"][0] = 3
    with pytest.raises(AssertionError):
        p.validate(z, args[1])


@pytest.mark.parametrize("idx,field", [(-1, 0), (-2, 0), (-2, 1)])
def test_unmatched_gpp_or_activity_is_rejected(monkeypatch, idx, field):
    args = synthetic(monkeypatch)
    args[idx][field][0, 0] = 0
    with pytest.raises((AssertionError, ValueError)):
        p.daily_values(*args)
