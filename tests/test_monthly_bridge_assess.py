"""B5 preserves the original assessment cohort and compares only common successful predictions."""

import copy
from pathlib import Path

import pytest

from research.monthly_coarse_graining import bridge_assess as assess
from research.monthly_coarse_graining import bridge_assess_summary as summary


def metadata():
    sites = [*assess.long.MAIN, *(f"fake{i}" for i in range(50))]
    return dict(
        variant="m48",
        task="expanded",
        mode="extended",
        control=False,
        network=dict(seed=43, width=24, memory=48),
        parameters=34512,
        completed=1450,
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        contract=dict(
            seed=43,
            years={s: 24 if s in assess.long.MAIN else 6 for s in sites},
            inputs="same",
            catalog="same",
            epochs=10,
            batch=2,
            rate=0.00025,
            schedule="same",
            normalization_years=6,
            total_years=24600,
        ),
        starting={"weights": "pretrained"},
        initial={"sha": "pretrained", "optimizer_sha": "initial"},
    )


def test_only_extended_m48_seed_43_or_71():
    meta = metadata()
    assert len(assess.training_sites(meta, "validation")) == 58
    assert len(assess.training_sites(meta, "long")) == 58
    for changes in (
        {"task": "core29"},
        {"mode": "more"},
        {"variant": "m96"},
        {"contract": dict(meta["contract"], seed=17)},
        {"completed": 2175},
    ):
        with pytest.raises(ValueError):
            assess.training_sites(meta | changes, "validation")
    with pytest.raises(ValueError):
        assess.training_sites(meta, "test")
    wrong = copy.deepcopy(meta)
    wrong["contract"]["years"][assess.long.MAIN[0]] = 6
    with pytest.raises(ValueError, match="windows"):
        assess.training_sites(wrong, "long")


def test_fit_control_paths_only_frozen_m48():
    assert (
        assess.historical_path(Path("root"), "fit", 43)
        .as_posix()
        .endswith("batch_581e58bf/fit/extended/expanded/m48/43")
    )
    with pytest.raises(ValueError):
        assess.historical_path(Path("root"), "fit", 17)
    with pytest.raises(ValueError):
        assess.historical_path(Path("root"), "test", 71)


def test_same_pretraining_order_and_input_contract():
    old = metadata()
    recent = copy.deepcopy(old)
    recent["objective"] = "water"
    recent["contract"]["protocol"] = "b5"
    summary.paired_training(old, recent)
    for k in ("starting", "initial", "roster"):
        with pytest.raises(ValueError, match=k):
            summary.paired_training(old, recent | {k: {}})
    for k in ("inputs", "catalog", "schedule", "years", "normalization_years"):
        wrong = recent | {"contract": recent["contract"] | {k: "changed"}}
        with pytest.raises(ValueError, match=k):
            summary.paired_training(old, wrong)


def metric_values(value):
    return {
        m: dict.fromkeys(assess.DEVELOPMENT if m in ("A", "B", "D") else assess.long.MAIN, value)
        for m in ("A", "B", "D", "T", "AGB", "BGB")
    }


def test_score_pair_gates_retain_missing_stations():
    a, b = metric_values(1.0), metric_values(0.9)
    pairs, rows = summary.score_pairs(a, b, "strict")
    assert len(pairs) == 6 and len(rows) == 45
    assert all(r["joint_eligible"] for r in pairs)
    del b["D"][assess.DEVELOPMENT[0]]
    pairs, rows = summary.score_pairs(a, b, "strict")
    assert all(not r["dev_eligible"] and r["time_eligible"] for r in pairs)
    missing = [r for r in rows if r["metric"] == "D" and r["site"] == assess.DEVELOPMENT[0]]
    assert len(missing) == 1 and missing[0]["status"] == "reference_only" and missing[0]["delta"] is None
    del b["T"][assess.long.MAIN[0]]
    pairs, _ = summary.score_pairs(a, b, "strict")
    assert all(not r["joint_eligible"] and not r["time_eligible"] for r in pairs)


def choice(site, target, selection, consequence):
    return dict(
        site=site,
        backend="strict",
        target=target,
        own=selection,
        shared=selection,
        own_fit_delta=consequence,
        own_future_delta=consequence,
        shared_fit_delta=consequence,
        shared_future_delta=consequence,
    )


def test_decisions_distinguish_staying_wrong_moves_and_physical_outcomes():
    first, second = assess.DEVELOPMENT[:2]
    original = dict(choices=[choice(first, "base", "mixed_lo", 1), choice(second, "base", "mixed_hi", 1)])
    updated = dict(choices=[choice(first, "base", "base", 0)])
    results = summary.decision_pairs(original, updated, "strict")
    row = next(r for r in results if (r["truth"], r["method"], r["band"]) == ("base", "own", "all7"))
    assert (row["planned"], row["before_n"], row["after_n"], row["common"], row["lost"]) == (7, 2, 1, 1, 1)
    assert row["before_wrong_move"] == 1 and row["after_wrong_move"] == 0
    assert row["after_correct"] == 1 and row["after_future_same"] == 1


def test_forecast_items_preserves_three_parameter_attempts_for_physical_failure():
    failure = dict(status="physical_failed", reason="original failure")
    r = {"sites": {assess.DEV_FAILURE: {b: failure for b in summary.BACKENDS}}}
    items = list(summary.forecast_items(r, "validation"))
    assert len(items) == 6
    assert all(site == assess.DEV_FAILURE and item is failure for site, _, _, item in items)
