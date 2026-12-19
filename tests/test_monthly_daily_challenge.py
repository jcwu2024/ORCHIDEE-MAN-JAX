import hashlib
import json

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_audit as audit
from research.monthly_coarse_graining import compact_score, daily_challenge


def test_score_checks_zero_events_and_rejects_changed_result():
    physical = np.ones((3, 6))
    predicted = physical.copy()
    physical[0, 0] = 0
    predicted[1, 0] = 0
    score = compact_score.metrics(physical, predicted)
    assert (score["missed_zeros"], score["false_zeros"]) == (1, 1)
    daily_challenge.same_metrics(score, score)
    changed = dict(score, missed_zeros=0)
    with pytest.raises(audit.AuditError):
        daily_challenge.same_metrics(score, changed)


def test_checkpoint_receipt_rejects_changed_weights(tmp_path):
    weights = tmp_path / "weights.npz"
    weights.write_bytes(b"frozen weights")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    report = {"checkpoints": {"300": {"file": weights.name, "sha": digest}}, "network": {"seed": 17}}
    (tmp_path / "run.json").write_text(json.dumps(report), encoding="utf-8")
    assert daily_challenge.model_receipt(tmp_path, 300)["weights"] == digest
    weights.write_bytes(b"altered weights")
    with pytest.raises(audit.AuditError, match="SHA-256 mismatch"):
        daily_challenge.model_receipt(tmp_path, 300)


def test_native_ledger_rejects_wrong_clock_even_with_matching_hash(tmp_path):
    row = {key: 0.0 for key in audit.FIELDS}
    row.update(day=1, clock=49)
    path = tmp_path / "days.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    rec = {"daily_sha256": audit.sha(path), "days": 1, "initial_clock": 0}
    with pytest.raises(audit.AuditError, match="clock"):
        audit.read_ledger(tmp_path, rec)
