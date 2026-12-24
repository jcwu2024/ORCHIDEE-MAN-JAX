import numpy as np
import pytest

from research.monthly_coarse_graining import growth_score as g


def test_fixed_offset_and_growth_ledger_are_not_mae_differences():
    target = np.zeros((50, 6))
    pred = target.copy()
    pred[0:35, 0] = 6
    pred[35:, 0] = 6 - np.arange(1, 16)
    pred[:, 1] = 2
    r = g.metrics(pred, target)
    assert r["late"]["mae_AGB"] == np.abs(np.arange(5, -10, -1)).mean()
    assert r["late"]["start_bias_AGB"] == 6 and r["late"]["end_bias_AGB"] == -9
    assert r["late"]["net_growth_abs_AGB"] == 15 and r["late"]["annual_growth_mae_AGB"] == 1
    assert r["late"]["net_growth_abs_BGB"] == 0 and r["late"]["mae_BGB"] == 2
    assert r["full"]["annual_growth_mae_BGB"] == 2 / 50
    assert r["end"]["net_growth_abs_AGB"] == 1 and r["end"]["mae_AGB"] == 9
    with pytest.raises(ValueError):
        g.metrics(pred[1:], target[1:])


def test_failure_keeps_denominator_and_cannot_count_as_gain():
    x = g.metrics(np.ones((50, 6)), np.zeros((50, 6)))
    y = g.metrics(np.zeros((50, 6)), np.zeros((50, 6)))
    roster = ("a", "b", "c", "d", "e")
    ref = dict(a=0, b=0, c=0, d=None, e=0)
    before = dict(a=x, b=x, c=x, e=None)
    after = dict(a=y, b=y, c=None, e=y)
    panel = g.selected({"one": before, "two": after}, ("one", "two"), roster)
    assert panel == ("a", "b")
    r = g.cover(ref, roster, before, after)
    assert (r["reference_failed"], r["total"], r["paired"], r["lost"], r["regained"]) == (1, 5, 2, "c", "e")
    for lost in ("c", ""):
        cmp = g.paired(before, after, panel, "late", "mae", lost)
        assert cmp["stable"] == cmp["no_worse"] == (not lost)
        assert cmp["min_loo_AGB"] == 1 and cmp["both_improved"] == 2
    assert not g.paired(before, after, ("a",), "late", "mae", "")["stable"]


def test_omit_a_single_large_station_can_reverse_a_mean():
    def result(a):
        return dict(late=dict(mae_AGB=a, mae_BGB=a))

    left = dict(a=result(9), b=result(1), c=result(1))
    right = dict(a=result(0), b=result(2), c=result(2))
    r = g.paired(left, right, tuple(left), "late", "mae", "")
    assert r["gain_AGB"] > 0 and r["min_loo_AGB"] == -1 and r["omit_min_AGB"] == "a"
    assert not r["stable"] and r["no_worse"] and r["worse_BGB"] == 2
