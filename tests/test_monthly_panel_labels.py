import json

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining.compact_sites import file_sha
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.panel_labels import admission, commit_arm, plan, restore_pending


def test_groups_follow_the_frozen_parameter_arms():
    assert plan("train") == ("base", "vc90", "vc110", "slow_minus", "slow_plus")
    assert plan("validation") == plan("test") == ("base", "mixed_lo", "mixed_hi")


def test_case_prepared_is_pending_and_admitted_receipt_binds_actual_case(tmp_path):
    site = "021.0-111.0"
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    p = receipts / f"{site}.json"
    current = dict(site=site, group="train", selection_sha256="frozen", status="prepared")
    assert admission(tmp_path, site, "train", "frozen") is None
    write(p, current)
    assert admission(tmp_path, site, "train", "frozen") is None
    case = tmp_path / "cases" / site
    case.mkdir(parents=True)
    (case / "case.json").write_text("{}")
    current.update(
        status="admitted",
        case=str(case),
        case_sha256=file_sha(case / "case.json"),
        weather=str(tmp_path / "weather" / site),
    )
    write(p, current)
    got, digest = admission(tmp_path, site, "train", "frozen")
    assert got == current and digest == file_sha(p)
    with pytest.raises(ValueError, match="case admission identity"):
        admission(tmp_path, site, "test", "frozen")
    (case / "case.json").write_text('{"modified":true}')
    with pytest.raises(ValueError, match="admitted case changed"):
        admission(tmp_path, site, "train", "frozen")


def test_completed_and_interrupted_arm_journal_preserve_exact_hashes(tmp_path):
    record = dict(arms={})
    fields = {"clock": np.array([48]), "obs": np.zeros((1, 6))}
    commit_arm(tmp_path, record, "base", fields, {"parameters": [1.0] * 4})
    assert tuple(record["arms"]) == ("base",)
    stored = json.loads((tmp_path / "run.json").read_bytes())
    assert stored == record and (tmp_path / "base.npz").is_file()
    assert not restore_pending(tmp_path, record, "base")
    digest = package.save_npz(tmp_path / "vc90.pending.npz", fields)
    arm = dict(sha=digest, parameters=[0.9, 1.0, 1.0, 1.0])
    write(tmp_path / "vc90.pending.json", arm)
    assert restore_pending(tmp_path, record, "vc90")
    assert tuple(record["arms"]) == ("base", "vc90")
    assert file_sha(tmp_path / "vc90.npz") == digest
    assert not (tmp_path / "vc90.pending.json").exists()
    assert not (tmp_path / "vc90.pending.npz").exists()
