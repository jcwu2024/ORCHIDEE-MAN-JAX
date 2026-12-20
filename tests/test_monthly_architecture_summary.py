"""The initial parameter mask and the annual schedule are fixed for every network."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import architecture_summary as study


def test_weak_readback_uses_the_same_long_groups_as_the_prediction_entry():
    expected = {
        ("core29", "short"),
        ("core29", "extended"),
        ("expanded", "short"),
        ("expanded", "extended"),
        ("matched", "short"),
    }
    observed = {tuple(n.rsplit("_", 1)) for n in study.NAMES if study.has_long_reference(n.rsplit("_", 1)[0])}
    assert observed == expected
    assert {task for task, _ in observed} == set(study.assess.capacity.LONG_TASKS)
    assert "architecture_summary" not in study.assess.SOURCES
    assert "architecture_summary" not in study.architecture_weak.SOURCES
    assert "architecture_summary" not in study.fit.SOURCES


@pytest.mark.parametrize("variant", ["attention", "timescale"])
def test_each_registered_trial_is_matched_once(variant):
    pairs = study.comparisons(study.NAMES, variant)
    assert sum(k.startswith("structure_") for k in pairs) == 7
    for name in study.NAMES:
        assert pairs["structure_" + name] == ("m48_" + name, variant + "_" + name, False)
    assert {k for k, p in pairs.items() if p[2]} == {variant + "_length29", variant + "_length58"}
    assert len(study.comparisons(study.scale.CORE, variant)) == 3


def paired(variant):
    old = dict(
        physics="tree",
        roster="sites",
        rate=0.002,
        completed=1,
        epochs=1,
        batch=2,
        arms=["base"],
        days=2190,
        network=study.replay.CONFIG,
        parameters=34512,
        history=[dict(step=1, epoch=1, examples=[dict(key=["site", "base"])])],
    )
    new = deepcopy(old)
    new.update(network=study.pred.config(variant), parameters=study.pred.COUNTS[variant], variant=variant)
    new["history"][0]["examples"][0]["years"] = 6
    return old, new


@pytest.mark.parametrize("variant", ["attention", "timescale"])
def test_only_equal_stations_updates_and_exposure(variant):
    a, b = paired(variant)
    assert study.matched_schedule(a, b, variant) == dict(example_count=1, singletons=1, steps=1)
    with pytest.raises(ValueError):
        study.matched_schedule(a, b, "control")
    b["history"][0]["examples"][0]["years"] = 24
    with pytest.raises(ValueError, match="sample or duration"):
        study.matched_schedule(a, b, variant)


def test_only_slow_gate_bias_may_change_for_retention():
    p = dict(stem=np.ones(3), temporal=np.ones(2), input=(np.zeros(3), np.arange(144)))
    other = deepcopy(p)
    other["input"][1][24:48] += 5
    result = study.initialization(p, other, "timescale")
    assert result["shared"]["max_abs"] == result["other_gate_values"]["max_abs"] == 0
    other["input"][1][48] += 1
    with pytest.raises(ValueError, match="retention"):
        study.initialization(p, other, "timescale")


def test_attention_must_leave_shared_layers_intact():
    p = dict(stem=np.ones(3), temporal=np.ones(2), attention=np.ones(8))
    q = deepcopy(p)
    q["transformer"] = q.pop("temporal")
    result = study.initialization(p, q, "attention")
    assert result["shared"]["count"] == 11
    q["attention"][0] += 1
    with pytest.raises(ValueError, match="shared initial"):
        study.initialization(p, q, "attention")
