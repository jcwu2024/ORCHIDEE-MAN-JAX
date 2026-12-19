import json

import numpy as np
import pytest

from research.monthly_coarse_graining import shared_assess, shared_data, shared_score
from research.monthly_coarse_graining import spatial_evidence as evidence


def test_zero_metrics_and_complete_score():
    base = np.ones((365, 6))
    base[:40, 0] = 0
    pred = base.copy()
    pred[0, 0] = 1
    pred[50, 0] = 0
    physical = {"base": base, "other": base * 1.2}
    forecast = {"base": pred, "other": base * 1.2}
    score = shared_score.score(physical, forecast)
    diag = evidence.daily_assess.scores(base, pred, ())
    row = evidence.arm_row("a", "s", "base", {"status": "ok", "closure": {"x": -0.1}, "samples": []}, diag, score)
    assert (row["true_zeros"], row["missed_zeros"], row["false_zeros"]) == (39, 1, 1)
    assert row["many_zero_days"] and row["closure_max_abs"] == 0.1
    assert score["A"] > 0 and score["D"] > 0


def test_array_read_hash_clock_and_members(tmp_path):
    path = tmp_path / "a.npz"
    clock = 35040 + 48 * np.arange(1, 2191)
    np.savez(path, obs=np.ones((2190, 6)), clock=clock, unused=np.ones((3,)))
    actual = evidence.read_arrays(path, evidence.digest(path), clock)
    assert actual.shape == (2190, 6)
    with pytest.raises(Exception):
        evidence.read_arrays(path, "bad", clock)
    with pytest.raises(AssertionError):
        evidence.read_arrays(path, evidence.digest(path), clock + 1)


def test_frozen_names_are_bound_to_fingerprints(tmp_path):
    path = tmp_path / "freeze.json"
    keys = [{"fit": "a"}, {"fit": "b"}]
    plan = dict(
        selection=shared_data.SELECTION,
        protocol=shared_assess.protocol(),
        names=["a", "b"],
        authorized=keys,
        validation={"a": {"candidate": keys[0]}, "b": {"candidate": keys[1]}},
    )
    path.write_text(json.dumps(plan))
    assert evidence.authorized("test", path, ["a"])["a"] == keys[0]
    with pytest.raises(Exception):
        evidence.authorized("test", path, ["unknown"])
    plan["authorized"] = keys[::-1]
    path.write_text(json.dumps(plan))
    with pytest.raises(Exception):
        evidence.authorized("test", path, ["a"])


def test_close_is_strict_about_shape_and_nonfinite():
    assert evidence.close({"a": [1.0]}, {"a": [1 + 1e-13]})
    assert not evidence.close({"a": [1]}, {"a": [1, 2]})
    assert not evidence.close(float("nan"), float("nan"))
    assert not evidence.close(True, 1)


def test_failed_arm_has_reason():
    row = evidence.arm_row("a", "s", "vc90", {"status": "failed", "reason": "overflow"}, None, None)
    assert row == dict(candidate="a", site="s", arm="vc90", status="failed", reason="overflow")


def test_partial_arm_has_metrics_but_no_formal_score():
    base = np.ones((365, 6))
    diag = evidence.daily_assess.scores(base, base, ())
    score = shared_score.score({"base": base, "vc90": base}, {"base": base, "vc90": base})
    row = evidence.arm_row("a", "s", "vc90", {"status": "ok", "closure": {"x": 0}, "samples": []}, diag, score, False)
    assert row["GPP_trajectory"] == row["GPP_response"] == 0
    assert "A" not in row and "D" not in row
