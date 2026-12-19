"""The spatial selection rules do not access project outputs."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import shared_assess, shared_score, shared_selection


def test_correct_months_and_annual_stocks():
    a = np.tile(np.arange(730.0)[:, None], (1, 6))
    y = shared_score.periods(a)
    assert len(y[0]) == 24 and y[0][0] == 15 and y[0][1] == 44.5 and y[0][12] == 380
    np.testing.assert_array_equal(y[2], [364, 729])
    with pytest.raises(ValueError, match="calendar"):
        shared_score.periods(a[:-1])


def test_reference_scale_common_bias_and_reversal():
    base = np.ones((365, 6)) * 2
    r = dict(base=base, more=base + 0.5)
    s = shared_score.score(r, dict(base=base + 1, more=base + 1.5))
    assert s["D"] == 0 and s["A"] == 0.5
    y = shared_score.score(r, dict(base=base, more=base - 0.5))
    assert y["D"] == 0.5 and y["selection"] == 5.25
    assert y["signals"]["more"]["GPP"]["physical"] == 182.5
    assert y["signals"]["more"]["AGB"]["physical"] == 0.5
    d = shared_score.summarize(dict(a=s, b=y))
    assert d["directions"]["GPP"] == dict(total=2, informative=2, correct=1)
    z = dict(base=base * 0, tiny=base * 0 + 1e-6)
    v = shared_score.score(z, z)
    assert v["many_zero_days"] and v["selection"] == 0
    assert not v["signals"]["tiny"]["AGB"]["informative"]


def reports():
    a = np.ones((365, 6))
    ref = dict(base=a, alt=a * 0.8)

    def report(i, bias, bad=False):
        s = shared_score.score(ref, dict(base=a + bias, alt=ref["alt"] + bias))
        row = dict(status="ok", score=s)
        return dict(
            roster=dict(group="validation"),
            candidate=dict(model=i),
            sites=dict(x=row, y=dict(status="model_failed") if bad else row, z=dict(status="physical_failed")),
        )

    return dict(fewer=report(0, 0, True), second=report(1, 0.05), winner=report(2, 0.01), tie=report(3, 0.01))


def test_coverage_first_then_error_and_ties():
    r = reports()
    c = shared_score.compare(r)
    assert c["common_sites"] == ["x"] and c["ranking"] == ["winner", "tie", "second", "fewer"]
    s = shared_score.summary(r["fewer"]["sites"])
    assert s["planned"] == 3 and s["successful"] == 1 and s["status"]["physical_failed"] == 1
    r["tie"]["roster"]["group"] = "test"
    with pytest.raises(ValueError, match="cohort"):
        shared_score.compare(r)


def test_test_partition_needs_preselected_weights(tmp_path):
    r = reports()
    plan = shared_selection.freeze(r, ["second"])
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(plan), encoding="utf8")
    assert shared_assess.guard("test", r["winner"]["candidate"], path)
    assert shared_assess.guard("test", r["second"]["candidate"], path)
    with pytest.raises(ValueError, match="unregistered"):
        shared_assess.guard("test", r["tie"]["candidate"], path)
    with pytest.raises(ValueError, match="frozen"):
        shared_assess.guard("test", r["winner"]["candidate"], None)
