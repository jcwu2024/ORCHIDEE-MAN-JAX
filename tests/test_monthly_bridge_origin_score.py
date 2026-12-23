"""Synthetic readback of the registered D1 trajectory and response criteria."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_origin_score as score
from research.monthly_coarse_graining import response_choices, shared_score


def test_annual_uses_stock_endpoints_and_flux_sums():
    x = np.ones((730, 6))
    x[:, :2] *= [2.0, -0.5]
    x[[364, 729], 2:4] = [[15.0, 8.0], [21.0, 10.0]]
    expected = [[15.0, 8.0, 730.0, -182.5], [21.0, 10.0, 730.0, -182.5]]
    np.testing.assert_array_equal(score.annual(x), expected)
    with pytest.raises(ValueError, match="whole noleap"):
        score.annual(x[:-1])
    with pytest.raises(ValueError, match="six finite"):
        score.annual(np.zeros((365, 10)))


def test_trajectory_uses_exact_calendar_window_and_separate_early_error():
    physical = np.full((50, 365, 6), 100.0)
    hybrid = physical.copy()
    hybrid[:25, :, 2:4] += 1000.0
    hybrid[1, -1, 2:4] = physical[1, -1, 2:4] + [6.0, -7.0]
    errors = np.tile([3.0, -2.0], 13)[:25]
    hybrid[25:, -1, 2] += errors
    hybrid[25:, -1, 3] -= 4.0
    hybrid[-1, -1, 3] -= 2.0
    hybrid[25:, :, :2] += [1.0, -0.5]
    y, x = hybrid.reshape(-1, 6), physical.reshape(-1, 6)
    cold = score.trajectory(y, x, 1961)
    warm = score.trajectory(y[730:], x[730:], 1963)
    assert (cold["first"], cold["last"], cold["years"]) == (1986, 2010, 25)
    assert cold["AGB_mae"] == abs(errors).mean() and cold["AGB_bias"] == errors.mean()
    assert cold["BGB_mae"] == 102 / 25 and cold["BGB_bias"] == -102 / 25
    assert cold["AGB_last"] == 3.0 and cold["BGB_last"] == -6.0 and cold["BGB_last_abs"] == 6.0
    assert cold["GPP_mae"] == 365.0 and cold["NPP_bias"] == -182.5
    assert cold["error_1962"] == dict(AGB=6.0, BGB=-7.0, GPP=0.0, NPP=0.0)
    assert warm["error_1962"] is None
    assert {k: v for k, v in cold.items() if k not in ("start", "error_1962")} == {
        k: v for k, v in warm.items() if k not in ("start", "error_1962")
    }
    json.dumps(cold, allow_nan=False)
    with pytest.raises(ValueError, match="complete trajectory"):
        score.trajectory(y[:-365], x[:-365], 1961)
    with pytest.raises(ValueError, match="1961 or 1963"):
        score.trajectory(y, x, 1962)
    y[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite observations"):
        score.trajectory(y, x, 1961)


def three_sites(values, ends=None):
    rows = {}
    for i, site in enumerate(score.SITES):
        x = np.full((50 * 365, 6), 100.0)
        y = x.copy()
        y[:, 2:4] += values[i]
        if ends is not None:
            y[-1, 2:4] = x[-1, 2:4] + ends[i]
        rows[site] = score.trajectory(y, x, 1961)
    return rows


def test_verdict_requires_both_stock_metrics_and_two_station_improvements():
    warm = three_sites([(10, -10)] * 3)
    cold = three_sites([(5, -4), (6, -9), (12, -11)])
    result = score.verdict(cold, warm)
    assert result["complete"] and result["passed"] and result["planned"] == 3
    assert result["cold_complete"] == result["warm_complete"] == result["paired_complete"] == 3
    for stock in ("AGB", "BGB"):
        r = result["fields"][stock]
        assert r["passed"] and r["improved_sites"] == list(score.SITES[:2])
        assert r["cold_mae"] < r["warm_mae"] and r["cold_last_abs_mean"] <= r["warm_last_abs_mean"]
    assert result["fields"]["AGB"]["cold_mae"] == 23 / 3
    one_stock = score.verdict(three_sites([(5, 10)] * 3), warm)
    assert one_stock["fields"]["AGB"]["passed"] and not one_stock["fields"]["BGB"]["passed"]
    assert not one_stock["passed"]

    uneven_warm = three_sites([(10, 10), (10, 10), (100, 100)])
    one_station = score.verdict(three_sites([(11, 11), (11, 11), (1, 1)]), uneven_warm)
    assert one_station["fields"]["AGB"]["cold_mae"] < one_station["fields"]["AGB"]["warm_mae"]
    assert one_station["fields"]["AGB"]["improved_sites"] == [score.SITES[2]]
    assert not one_station["passed"]


def test_verdict_does_not_cancel_endpoint_errors_or_rebase_missing_sites():
    warm = three_sites([(2, -2)] * 3)
    cold = three_sites([(0, 0)] * 3, ends=[(20, -20), (-20, 20), (0, 0)])
    result = score.verdict(cold, warm)
    for stock in ("AGB", "BGB"):
        r = result["fields"][stock]
        assert r["cold_mae"] < r["warm_mae"]
        assert len(r["improved_sites"]) == 3
        assert r["cold_last_abs_mean"] == 40 / 3 > r["warm_last_abs_mean"] == 2.0
    assert not result["passed"]

    cold[score.SITES[1]] = None
    del warm[score.SITES[2]]
    partial = score.verdict(cold, warm)
    assert not partial["complete"] and not partial["passed"] and partial["planned"] == 3
    assert partial["paired_complete"] == 1 and partial["cold_complete"] == partial["warm_complete"] == 2
    assert partial["missing"] == {"cold": [score.SITES[1]], "warm": [score.SITES[2]]}
    assert partial["fields"]["AGB"]["cold_mae"] is None and partial["fields"]["AGB"]["warm_mae"] is None
    json.dumps(partial, allow_nan=False)
    cold["outside"] = None
    with pytest.raises(ValueError, match="fixed D1"):
        score.verdict(cold, warm)
    del cold["outside"]
    cold[score.SITES[0]]["start"] = 1963
    with pytest.raises(ValueError, match="1961-start"):
        score.verdict(cold, warm)


def test_response_uses_original_choices_and_only_physical_future_for_consequences():
    physical = {k: np.full((2190, 6), value) for k, value in zip(response_choices.ARMS, (2.0, 1.0, 3.0), strict=True)}
    hybrid = {k: v + 1.0 for k, v in physical.items()}
    report = score.response(physical, hybrid)
    rows = {r["target"]: r for r in report["choices"]}
    assert rows["base"]["physical"] == rows["base"]["shared"] == "base"
    assert rows["base"]["own"] == "mixed_lo" and rows["base"]["own_future_delta"] > 0
    assert rows["mixed_hi"]["shared"] == "mixed_hi" and rows["mixed_hi"]["own"] == "base"
    assert rows["mixed_lo"]["own"] == "mixed_lo" and rows["mixed_lo"]["own_future_delta"] < 0
    assert len(report["terms"]) == 9 and report["score"] == shared_score.score(physical, hybrid)
    assert report["score"]["D"] == 0.0 and report["score"]["A"] > 0.0
    json.dumps(report, allow_nan=False)

    changed = {k: v.copy() for k, v in hybrid.items()}
    changed["mixed_lo"][1095:] *= 2.0
    altered = score.response(physical, changed)
    assert altered["choices"] == report["choices"] and altered["terms"] == report["terms"]
    assert altered["score"]["D"] > report["score"]["D"]

    with pytest.raises(ValueError, match="complete matched"):
        score.response(physical, {"base": hybrid["base"], "mixed_lo": hybrid["mixed_lo"]})
    changed["mixed_lo"] = changed["mixed_lo"][:-365]
    with pytest.raises(ValueError, match="six complete"):
        score.response(physical, changed)
