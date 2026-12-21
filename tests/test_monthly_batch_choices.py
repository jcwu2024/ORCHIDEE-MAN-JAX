"""Decision changes require two successful forecasts of the same target."""

import pytest

from research.monthly_coarse_graining import batch_choices as choices


def decision(target, pick, cost):
    return dict(target=target, own=pick, own_fit_delta=cost, own_future_delta=cost)


def test_omitting_a_bad_station_does_not_fix_its_mistake():
    a = decision("base", "mixed_lo", 3)
    b = decision("base", "base", 0)
    tie = decision("base", "tie", None)
    before = {(s, "base"): v for s, v in zip("abcde", [a, b, a, b, tie], strict=True)}
    after = {(s, "base"): v for s, v in zip("bcdef", [a, b, b, b, b], strict=True)}
    out = choices.group_counts(before, after, "abcdef", ("base",), "own")
    assert [out[k] for k in ("planned", "before_n", "after_n", "common", "lost", "gained")] == [6, 5, 5, 4, 1, 1]
    assert out["before_wrong_move"] == out["after_wrong_move"] == 1
    assert out["before_ties"] == 1 and out["unique_both"] == 3
    assert out["corrected"] == out["regressed"] == 1
    assert out["future_improved"] == out["future_degraded"] == 1


def test_decision_and_future_physics_are_separate():
    a = decision("mixed_hi", "base", 0)
    b = decision("mixed_hi", "mixed_lo", -2)
    out = choices.group_counts({("a", "mixed_hi"): a}, {("a", "mixed_hi"): b}, ["a"], ["mixed_hi"], "own")
    assert out["before_stay"] == out["after_wrong_move"] == out["after_future_better"] == 1
    assert out["corrected"] == out["after_correct"] == 0


def test_bias_is_not_mae_and_needs_every_seed():
    base = dict(family="m48", task="expanded", backend="signed", site="site")
    row = dict(
        **base, seed=None, metric="AGB", candidate_mode="more", aggregation="three_seed_site_mean", before=2, after=None
    )
    data = [
        dict(**base, mode="short", seed=s, role="main", status="ok", AGB_error=e)
        for s, e in zip((17, 43, 71), (-3, 1, 2), strict=True)
    ]
    data.append(dict(data[0], mode="more"))
    rows = dict(sites=[row], endpoints=data)
    check = choices.stock_rows(rows)[0]
    assert check["before_bias"] == 0 and check["after_bias"] is None and check["bias_change"] is None
    row["after"] = 3
    with pytest.raises(ValueError, match="inconsistent"):
        choices.stock_rows(rows)


def test_station_subgroups_cannot_change():
    assert len(choices.groups(["163.0-101.0", "321.0-075.0", *"abcde"])["other5"]) == 5
    with pytest.raises(ValueError, match="changed"):
        choices.groups("abcdefg")
