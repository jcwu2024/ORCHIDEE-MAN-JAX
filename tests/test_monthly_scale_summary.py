"""Small deterministic schedules and mock forecasts only."""

from copy import deepcopy

import pytest

from research.monthly_coarse_graining import scale_summary as s


def demo(task):
    sites = [str(i) for i in range(58)]
    history = []
    for step, (epoch, keys) in enumerate(s.scale_base_fit.schedule(sites, task, "pre"), 1):
        examples = [dict(key=list(k), loss=1.0, parts=[1.0] * 10, stats=[1, 1]) for k in keys]
        history.append(dict(examples=examples, step=step, epoch=epoch, loss=1.0, norm=2.0, update=0.1))
    return dict(
        mode="pre",
        task=task,
        roster=sites,
        history=history,
        checkpoints={k: {"sha": "x"} for k in ("0", "1", "5", "10")},
    )


def test_same_exposure_different_boundaries():
    left, right = demo("expanded"), demo("matched")
    assert s.check_prefix(left, right)["max_abs"] == 0
    right["history"][70]["update"] += 0.1
    with pytest.raises(ValueError):
        s.check_prefix(left, right)


def test_matched_pair_uses_an_extra_7200_simulated_years():
    names = list(s.window_long.MAIN) + [str(i) for i in range(50)]
    case = dict(
        mode="short",
        task="expanded",
        checkpoints={"0": "test"},
        contract=dict(schedule="a", years=dict.fromkeys(names, 6)),
        roster=dict(rows=[dict(site=k, status="admitted") for k in names]),
        network="test",
        starting="same",
        arms="same",
        rate=1.0,
        completed=1450,
        history=[],
    )
    for step, (epoch, keys) in enumerate(s.scale_base_fit.schedule(names, "expanded", "short"), 1):
        case["history"].append(dict(step=step, epoch=epoch, examples=[dict(key=list(k), years=6) for k in keys]))
    paired = deepcopy(case)
    paired["mode"] = "extended"
    paired["contract"]["years"].update(dict.fromkeys(s.window_long.MAIN, 24))
    for step in paired["history"]:
        for sample in step["examples"]:
            sample["years"] = paired["contract"]["years"][sample["key"][0]]
    assert s.match_windows(case, paired) == dict(short=2500, extended=400, extra_years=7200, steps=1450)
    paired["history"][-1]["examples"][0]["key"][1] = "unexpected"
    with pytest.raises(ValueError):
        s.match_windows(case, paired)


def test_budget_checks_pretraining_as_well():
    two = dict(history=[{"examples": [1, 2]}, {"examples": [3]}])
    one = dict(history=[{"examples": [1, 2]}])
    joint = {name: two for name in ("core29_short", "matched_short")}
    assert s.budget({"core29": two, "matched": two}, joint)["pre"]["single"] == 1
    with pytest.raises(ValueError):
        s.budget({"core29": two, "matched": one}, joint)


def test_record_streams_are_not_mixed():
    assert len(s.ALL) == len(set(s.ALL)) == 10
    pairs = [(k, a, b) for k, (a, b, is_time) in s.PAIRS.items() if is_time]
    assert pairs == [
        ("length29", "core29_short", "core29_extended"),
        ("length58", "expanded_short", "expanded_extended"),
    ]
    assert all(a in s.ALL and b in s.ALL for a, b, _ in s.PAIRS.values())


def test_score_partial_failure_has_own_denominator():
    score = dict(A=1.0, D=0.25, selection=3.5)
    model = dict(
        sites={"a": {"strict": dict(status="ok", score=score, B=0.5)}, "b": {"strict": dict(status="failed")}},
        summary={"strict": dict(status={"ok": 1, "failed": 1}, execution={"closure_max": {}})},
    )
    r = s.stations(model, None, "strict")
    assert r["A"]["n"] == 1 and r["planned"] == 2 and r["completed"] == ["a"]
