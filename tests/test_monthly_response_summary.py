from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import response_summary as report
from research.monthly_coarse_graining import shared_score


def site(x, y):
    t = np.ones((365, 6))
    physical = {"base": t, "up": 2 * t}
    predicted = {"base": t + x, "up": 2 * t + x + y}
    return {"status": "ok", "score": shared_score.score(physical, predicted)}


def assessment(**data):
    data["missing"] = {"status": "physical_failed"}
    return dict(roster=list(data), sites=data)


def test_mean_alone_cannot_overrule_majority_and_base():
    zero = assessment(a=site(0.1, 0.8), b=site(0.1, 0.1), c=site(0.1, 0.1))
    delta = assessment(a=site(0.3, 0.1), b=site(0.3, 0.2), c=site(0.3, 0.2))
    r = report.compare(dict(pair_zero=zero, pair_delta=delta))
    assert r["scheduled"] == 4
    assert r["paired_sites"] == ["a", "b", "c"]
    assert r["conditions"]["D_decreased"] and not r["conditions"]["majority"]
    assert not r["conditions"]["A0_preserved"]
    assert r["contrast"]["D"]["improved"] == 1
    assert r["contrast"]["D"]["leave_out"]["a"] == pytest.approx(0.1)
    assert r["contrast"]["D"]["statistics"]["mean"] == pytest.approx(-0.5 / 3)
    assert r["contrast"]["A0"]["statistics"]["mean"] == pytest.approx(0.2)


def test_failure_not_replaced_by_different_success_and_sign_flip():
    fail = {"status": "model_failed"}
    zero = assessment(a=site(0.1, 0.3), b=site(0.1, 0.1), c=fail)
    delta = assessment(a=site(0.1, -1.3), b=fail, c=site(0.1, 0.01))
    old = assessment(a=fail, b=site(0.1, 0.15), c=site(0.1, 0.3))
    r = report.compare(dict(checked_control=old, pair_zero=zero, pair_delta=delta))
    assert not r["conditions"]["complete_preserved"] and r["loss_of_sites"] == ["b"]
    assert r["common_pair"]["pair_zero"]["metrics"]["D"]["n"] == 1
    assert r["common_all"]["pair_zero"]["metrics"]["D"]["n"] == 0
    assert r["contrast"]["D"]["leave_out"] == {}
    flips = r["by_channel"]["GPP"]["informative_flips"]
    assert len(flips) == 1 and not flips[0]["corrected"]


def test_changed_reference_and_roster_rejected():
    first = assessment(s=site(0.0, 0.5))
    second = deepcopy(first)
    second["sites"]["s"]["score"]["signals"]["up"]["NPP"]["physical"] += 0.1
    with pytest.raises(ValueError, match="physical signals"):
        report.compare(dict(pair_zero=first, pair_delta=second))
    second["roster"] = []
    with pytest.raises(ValueError, match="matched roster"):
        report.compare(dict(pair_zero=first, pair_delta=second))


def test_no_joint_success_or_one_uninformative_direction():
    first = assessment(s={"status": "model_failed"})
    second = assessment(s=site(0.0, 0.5))
    result = report.compare(dict(pair_zero=first, pair_delta=second))
    assert not any(result["conditions"].values())
    assert not result["paired_sites"]
