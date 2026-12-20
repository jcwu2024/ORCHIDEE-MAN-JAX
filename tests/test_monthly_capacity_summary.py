"""Synthetic comparison contracts for the matched M48/M96 pairs."""

from copy import deepcopy

import pytest

from research.monthly_coarse_graining import capacity_summary as study


def paired_records():
    a = dict(
        network=study.replay.CONFIG,
        parameters=34512,
        physics="same",
        roster="fixed",
        arms=["base"],
        batch=2,
        days=2190,
        rate=0.002,
        epochs=1,
        completed=1,
        history=[dict(step=1, epoch=1, examples=[dict(key=["A", "base"])], wall_s=3, cpu_s=2)],
        checkpoints={"1": {}},
    )
    b = deepcopy(a)
    b.update(network=study.capacity_assess.NETWORK, parameters=75504)
    b["history"][0]["examples"][0]["years"] = 6
    return a, b


def test_legacy_pretraining_has_six_years():
    a, b = paired_records()
    assert study.matched_schedule(a, b) == dict(example_count=1, singletons=1, steps=1)
    assert study.update_costs(b) == dict(steps=1, saved=1, examples=1, cpu_s=2, wall_s=3)


@pytest.mark.parametrize("key,value", [("years", 24), ("key", ["B", "base"])])
def test_unmatched_trajectory_fails(key, value):
    a, b = paired_records()
    b["history"][0]["examples"][0][key] = value
    with pytest.raises(ValueError, match="sample or duration"):
        study.matched_schedule(a, b)


def test_width_comparison_holds_training_group_and_years_fixed():
    all_pairs = study.comparisons(study.NAMES)
    assert len([k for k in all_pairs if k.startswith("width_")]) == 7
    for name in study.NAMES:
        assert all_pairs["width_" + name] == ("m48_" + name, "m96_" + name, False)
    assert {k for k, p in all_pairs.items() if p[-1]} == {"wide_length29", "wide_length58"}
    assert len(study.comparisons(study.scale.CORE)) == 3
