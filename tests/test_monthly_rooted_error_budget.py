"""Synthetic, NumPy-only checks of the read-back partitions and denominators."""

import numpy as np
import pytest

from research.monthly_coarse_graining.rooted_error_budget import (
    FLUXES,
    error_rows,
    ordered_masks,
    partitions,
    site_statistics,
)


def trajectory(gpp):
    a = np.zeros((len(gpp), 6))
    a[:, 0] = gpp
    a[:, 4] = a[:, 0] * 0.5
    a[:, 5] = a[:, 0] * 0.25
    a[:, 1] = a[:, 0] - a[:, 4] - a[:, 5]
    return a


def diag(supply, active, humrel, limit_w):
    return dict(
        supplied=np.array(supply),
        active=np.array(active),
        h_mean=np.array(humrel),
        limit_w=np.array(limit_w),
        growth_water=np.array(humrel),
        limit_n=np.ones(len(supply)),
        resource=np.array(limit_w),
        maintenance_uncut=np.ones(len(supply), dtype=bool),
    )


def example():
    r = trajectory([0, 0, 2, 4, 3, 5])
    p = trajectory([0, 1, 0, 3, 5, 5])
    phys = diag(
        [0, 0, 20, 20, 21, 20], [0, 0, 10, 20, 17, 20], [0, 0, 0.4, 0.6, 0.7, 0.9], [0.1, 0.1, 0.2, 0.3, 0.8, 0.9]
    )
    pred = diag(
        [0, 1, 0, 20, 22, 20], [0, 1, 0, 19, 18, 20], [0, 0.1, 0.2, 0.5, 0.8, 0.9], [0.1, 0.2, 0.3, 0.3, 0.7, 0.9]
    )
    return r, p, phys, pred


def test_own_masks_and_exact_zero_outcomes():
    r, p, phys, pred = example()
    m = partitions(r, p, phys, pred)
    assert {k: np.flatnonzero(v).tolist() for k, v in m["zero_confusion"].items()} == {
        "both_zero": [0],
        "missed_zero": [1],
        "false_zero": [2],
        "both_nonzero": [3, 4, 5],
    }
    assert np.flatnonzero(m["nonzero_supply_activity"]["supply_lower_activity_lower"]).tolist() == [2]
    assert np.flatnonzero(m["nonzero_supply_activity"]["supply_equal_activity_lower"]).tolist() == [3]
    assert np.flatnonzero(m["nonzero_supply_activity"]["supply_higher_activity_higher"]).tolist() == [4]
    assert np.flatnonzero(m["nonzero_supply_activity"]["supply_equal_activity_equal"]).tolist() == [5]
    assert np.flatnonzero(m["nonzero_h_mean"]["h_mean_lower"]).tolist() == [2, 3]
    assert np.flatnonzero(m["nonzero_limit_w"]["limit_w_higher"]).tolist() == [2]
    assert np.flatnonzero(m["nonzero_counts_h_mean"]["counts_differ"]).tolist() == [2, 3, 4]
    assert np.flatnonzero(m["nonzero_counts_h_mean"]["equal_counts_h_mean_equal"]).tolist() == [5]


def test_error_contributions_and_recovery():
    r, p, phys, pred = example()
    rows = error_rows("s", "base", r, p, phys, pred, dict.fromkeys(FLUXES, 2.0), True)
    m = {(row["partition"], row["bin"]): row for row in rows}
    total = m["all", "all_days"]
    missed = m["zero_confusion", "missed_zero"]
    assert total["GPP_signed"] == 0  # Errors cancel, but daily error persists.
    assert total["GPP_daily_abs"] == 6
    assert missed["GPP_signed"] == 1
    assert missed["GPP_abs_fraction"] == pytest.approx(1 / 6)
    assert missed["GPP_signed_fraction_physical"] == pytest.approx(1 / 14)
    assert missed["GPP_daily_abs_scaled"] == pytest.approx(1 / 12)
    assert missed["resp_maint_signed"] == 0.5
    assert missed["NPP_signed"] == 0.25
    empty = m["nonzero_supply_activity", "supply_lower_activity_equal"]
    assert empty["days"] == 0
    assert empty["physical_h_mean_mean"] is None
    assert empty["GPP_signed"] == 0


def test_zero_denominator_and_equal_site_aggregation():
    a = trajectory([0, 0])
    d = diag([0, 0], [0, 0], [0, 0], [0.1, 0.1])
    rows = error_rows("small", "base", a, a.copy(), d, d, dict.fromkeys(FLUXES, 1.0), False)
    assert rows[0]["GPP_abs_fraction"] is None
    assert rows[0]["GPP_signed_fraction_physical"] is None
    stats = site_statistics(
        [
            dict(site="small", frac=0.1),
            dict(site="small", frac=0.3),
            dict(site="large", frac=0.8),
            dict(site="unavailable", frac=None),
        ],
        "frac",
    )
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["n_sites"] == 2
    assert stats["max_site"] == "large"
    flags = ordered_masks(np.array([0, 1, 2]), np.array([1, 1, 1]))
    assert np.stack(tuple(flags.values())).sum(0).tolist() == [1, 1, 1]
