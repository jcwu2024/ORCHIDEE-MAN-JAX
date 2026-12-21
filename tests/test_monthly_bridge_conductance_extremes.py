from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_extremes as c


def outputs(gs, gpp, active=None):
    gs = np.asarray(gs, dtype=float)
    gpp = np.asarray(gpp, dtype=float)
    return SimpleNamespace(gsmean=gs, gpp=gpp, assimilate=np.asarray(gs != 0 if active is None else active, dtype=bool))


def test_bins_include_upper_bound_and_use_absolute_value():
    gs = np.array([0, 1, -1, 1.01, -100, 100.1, 1e4, -1e4 - 1, 1e6, -1e6 - 1])
    np.testing.assert_array_equal(c.categories(gs), [0, 0, 0, 1, 1, 2, 2, 3, 3, 4])
    with pytest.raises(ValueError, match="finite"):
        c.categories(np.array([np.nan]))


def test_response_uses_larger_physical_magnitude_and_model_specific_baseline():
    base = outputs([1e7, 0.5, 10], [4, 1, 2])
    arm = outputs([0.5, 0.1, 1e5], [5, 3, 4])
    b = outputs([1, 0.1, 0.3], [1, 2, 3])
    a = outputs([0.3, 0.1, 0.4], [3, 1, 6])
    rows = c.response_rows(dict(seed=43, combo="NN", site="s", arm="vc90"), arm, base, a, b)
    assert [r["count"] for r in rows] == [1, 0, 0, 1, 1]
    assert [r["error_abs"] for r in rows] == [3, 0, 0, 1, 1]
    assert [r["physical_abs"] for r in rows] == [2, 0, 0, 2, 1]
    summary = c.reduce_rows(rows, 4)
    all_row = summary[-1]
    assert all_row["count"] == 3 and all_row["complete_sites"] == 0
    assert all_row["conditional_mae"] == pytest.approx(5 / 3)
    assert sum(r["absolute_error_share"] for r in summary[:-1]) == pytest.approx(1.0)


def test_level_sums_and_zero_count_bins_keep_denominator():
    truth = outputs([0, 1e7], [0, 4])
    result = outputs([0, 0.5], [0, 2])
    h = np.array([0.0, 1.0])
    q = np.array([0.01, 0.02])
    rows = c.level_rows(
        dict(seed=43, combo="NN", site="s", arm="base"), c.categories(truth.gsmean), truth, result, h, q, h, q
    )
    assert rows[0]["count"] == 1 and rows[4]["count"] == 1
    assert rows[4]["error_abs"] == 2 and rows[4]["gs_same_bin"] == 0 and rows[4]["pred_bin_0"] == 1
    summary = c.reduce_rows(rows, 5)
    assert summary[1]["conditional_mae"] is None
    assert summary[4]["contribution"] == 1 and summary[4]["absolute_error_share"] == 1


def test_candidate_replay_requires_exact_zero_and_bin_masks():
    raw = np.array([0.0, 0.2, 0.3])
    values = outputs(raw, [0, 1, 2])
    proof = dict(active=2, steps=3, zeros=1)
    assert c.check_candidate(values, raw, proof)["active_step_mask_checked"]
    with pytest.raises(ValueError, match="zero gate"):
        c.check_candidate(outputs([1e-12, 0.2, 0.3], [0, 1, 2]), raw, proof)
