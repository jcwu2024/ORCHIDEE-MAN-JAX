"""Synthetic paired effects, cold-start time splits and missing trajectories."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_eval_score as score


def sample(value):
    return score.yearly(np.full((50, 6), value, float), np.zeros((50, 6)), np.zeros((50, 4)))


def test_cancelled_bias_and_persistent_offset_are_not_trajectory_mae():
    x = np.zeros((50, 6))
    x[:35] = 100
    x[35:49:2] = 1
    x[36:49:2] = -1
    x[-1, 1] = -3
    water = np.ones((50, 4))
    water[35:, 0] = 0.15
    s = score.yearly(x, np.zeros_like(x), water)
    assert s["late"]["mae_AGB"] == 14 / 15
    assert s["late"]["persistent_AGB"] == 0
    assert s["late"]["bias_BGB"] == -0.2
    assert s["late"]["persistent_BGB"] == 0.2
    assert s["early"]["mae_resp_growth"] == 100
    assert s["end"]["mae_BGB"] == 3
    assert s["late"]["mae_humrel"] == pytest.approx(0.15)
    assert s["full"]["mae_AGB"] == pytest.approx((3500 + 14) / 50)
    for bad in (np.full_like(water, -1), np.full_like(water, np.nan), water[1:]):
        with pytest.raises(ValueError):
            score.yearly(x, x, bad)


def test_drop_one_and_failed_sites():
    keys = ("a", "b", "c")
    a = {k: sample(5) for k in keys}
    b = {"a": sample(1), "b": sample(5.5), "c": sample(6)}
    paired = score.matched(a, b, keys, "late")
    assert not paired["both_lower_no_new_failure"]
    assert paired["metrics"]["mae_AGB"]["worst_omission"] == "a"
    assert paired["metrics"]["mae_AGB"]["loo_max"] == 0.75
    assert paired["metrics"]["mae_AGB"]["improved"] == 1
    b = {k: sample(2) for k in keys}
    assert score.matched(a, b, keys, "late")["both_lower_no_new_failure"]
    b["a"] = None
    changed = score.matched(a, b, keys, "late")
    assert not changed["both_lower_no_new_failure"]
    assert changed["n"] == 2 and changed["lost"] == ["a"]
    assert score.average(b, keys, "late")["n"] == 2
    assert score.average(b, ["a"], "end") == dict(n=0, total=1, values={})
    assert not score.matched(a, b, ["c"], "late")["both_lower_no_new_failure"]
    with pytest.raises(ValueError, match="unfinished"):
        score.matched(a, b, [*keys, "d"], "late")
    with pytest.raises(ValueError):
        score.matched(a, b, ["a", "a"], "late")


def test_keep_short_out_of_long_and_second():
    r = {k: dict(last=1995 if k != "b" else 1966) for k in "abcd"}
    groups = score.groups(r, "a", "abc")
    assert groups == dict(
        long=("a", "c", "d"), initial=("a",), added=("c", "d"), second=("c",), third=("d",), short=("b",)
    )
    with pytest.raises(ValueError):
        score.groups(r, "b", "abc")


def test_nominal_and_changed_are_never_pooled_or_tie_counted_as_correct():
    def choice(truth, pick, delta):
        return dict(target=truth, own=pick, own_fit_delta=delta, own_future_delta=delta)

    choices = [choice("base", "mixed_lo", 2.0), choice("mixed_lo", "mixed_lo", -1.0), choice("mixed_hi", "tie", None)]
    r = dict(
        choices=choices,
        score=dict(
            A=0.1,
            D=0.2,
            signals={
                "lo": {
                    "a": dict(informative=True, same_direction=True),
                    "b": dict(informative=False, same_direction=False),
                }
            },
        ),
    )
    counts = score.choice_counts([r, None], "own")
    assert counts["nominal"]["wrong"] == counts["nominal"]["future"]["worsen"] == 1
    assert counts["changed"]["n"] == 2
    assert counts["changed"]["correct"] == counts["changed"]["ties"] == 1
    assert counts["changed"]["future"] == dict(improve=1, unchanged=0, worsen=0)
    assert counts["informative"] == counts["same_sign"] == counts["complete"] == 1
    assert counts["attempted"] == 2
    assert score.choice_counts([None], "own")["D"] is None
