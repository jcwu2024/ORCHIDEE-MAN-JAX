"""Toy controls for clocks, relative changes, and pointwise versus daily errors."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_metrics as metrics
from research.monthly_coarse_graining.bridge_trace import layer_sums


def packet(h, g):
    roots = np.zeros((len(h), 11))
    roots[:, 1] = 1
    obs = np.zeros((len(h), 6))
    obs[:, 0] = g.sum(1)
    return dict(
        humrel=h,
        growth=h,
        roots=roots,
        qsurf=h * 0.001,
        gpp=g,
        active=(g != 0),
        obs=obs,
        profile_switch=np.zeros_like(roots),
        shumdiag=np.zeros((len(h), 11, 3)),
        stempdiag=np.zeros((len(h), 11, 3)),
    )


def test_gate_and_supply_bins_are_disjoint_at_thresholds():
    h = np.array([0, 1e-8, 0.001, 0.29999, 0.3, 0.94999, 0.95, 1.0, 1.0])
    sw = np.ones_like(h)
    sw[-1] = 1e-8
    strata = metrics.strata(h, sw)
    assert list(map(np.sum, strata.values())) == [1, 2, 2, 2, 2]
    np.testing.assert_array_equal(sum(strata.values()), np.ones_like(h))


def test_equal_day_counts_can_hide_errors_in_both_directions():
    a = np.zeros((2, 48))
    a[:, :2] = [0.1, 0.3]
    b = a.copy()
    b[:, :3] = [0.2, 0.0, 0.2]
    sw = np.ones_like(a)
    z, y = packet(a, a), packet(b, b)
    err = metrics.error_fields(z, y)
    np.testing.assert_allclose(err["qsurf"], b - a, atol=1e-12)
    row = metrics.path_metrics(z, y, sw, err)
    assert row["both_wet_steps"] == 2 and row["light_switch_count"] == 4
    assert row["both_wet_share"] == pytest.approx(1 / 6)
    assert row["switch_share"] == pytest.approx(5 / 6)
    assert row["same_active_day_rate"] == 0.0
    assert row["both_photo_day_share"] is None
    bins = metrics.by_period({}, z, y, sw, err)
    for k in ("joint", "clock", "supply"):
        rows = [x for x in bins if x["kind"] == k]
        assert sum(x["GPP_bias_per_day"] for x in rows) == pytest.approx(0.0)
        assert sum(x["abs_steps_per_day"] for x in rows) == pytest.approx(0.6)
        assert sum(x["error_share"] for x in rows) == pytest.approx(1.0)
    dry = next(x for x in bins if x["group"] == "dark")
    assert dry["steps"] == 0 and dry["h_mae"] is None


def test_matched_response_ignores_a_constant_level_error():
    x = np.full((365, 48), 0.125)
    z, y = packet(x * 2, x * 2), packet(x * 3, x * 3)
    a, b = packet(x, x), packet(x * 2, x * 2)
    res = metrics.response({}, z, y, x, (a, b))
    assert res["GPP_error_abs"] == 0.0 and res["supply_error_abs"] == 0.0
    assert res["supply_physical"] == pytest.approx(0.125)
    assert res["GPP_predicted"] == 6.0
    err = metrics.error_fields(z, y)
    y["shumdiag"] = layer_sums(np.broadcast_to(np.arange(11.0), (365, 48, 11)))
    row, layers = metrics.shape_metrics({}, y, err, delta=False)
    assert row["shumdiag_mae"] == 5.0
    assert row["shumdiag_rmse"] == pytest.approx(np.sqrt(35))
    assert layers[4]["shumdiag_mae"] == 4.0
    assert row["GPP_mae"] == 6.0
