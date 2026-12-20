from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import expand_teacher as teacher

SITE = "023.0-111.0"
ROW = dict(site=SITE, rank=1, block=[-16, 2])
DIGEST = "a" * 64


def test_stage_disposition_retains_reason_and_distinguishes_failures():
    assert teacher.disposition("bundle", dict(status="excluded", reason="restart domain")) == "excluded"
    assert (
        teacher.disposition("case", dict(status="excluded", stage="context/domain", reason="outside warm domain"))
        == "excluded"
    )
    assert (
        teacher.disposition("case", dict(status="excluded", stage="case", reason="nonfinite value"))
        == "physical_failed"
    )
    assert (
        teacher.disposition("labels", dict(status="failed", exception="ValueError", reason="closure"))
        == "physical_failed"
    )
    assert (
        teacher.disposition("labels", dict(status="failed", exception="ValueError", reason="memory cap"))
        == "technical_failed"
    )
    assert teacher.disposition("labels", dict(status="failed", exception="OSError", reason="I/O")) == "technical_failed"
    with pytest.raises(ValueError):
        teacher.disposition("case", dict(status="failed", reason=""))


def test_retry_preserves_failed_attempt_and_never_replaces_site(tmp_path, monkeypatch):
    args = SimpleNamespace(panel=tmp_path)
    called = []

    def execute(options, row, selected, attempt):
        called.append((row["site"], attempt))
        folder = teacher.trial_dir(options.panel, row["site"], attempt)
        folder.mkdir(parents=True)
        (folder / "failure.log").write_text(f"failure {attempt}")
        return teacher.signed_attempt(
            folder,
            row,
            selected,
            attempt,
            "technical_failed" if attempt == 1 else "excluded",
            "worker interrupted" if attempt == 1 else "unsupported domain",
            [],
        )

    monkeypatch.setattr(teacher, "execute_attempt", execute)
    result = teacher.site_report(args, ROW, DIGEST)
    assert called == [(SITE, 1), (SITE, 2)]
    assert result["status"] == "excluded"
    assert "labels" not in result
    assert [item["status"] for item in result["attempts"]] == ["technical_failed", "excluded"]
    assert teacher.site_report(args, ROW, DIGEST) == result
    assert called == [(SITE, 1), (SITE, 2)]
    (teacher.trial_dir(args.panel, SITE, 1) / "failure.log").write_text("tampered log")
    with pytest.raises(ValueError):
        teacher.validate_site(args.panel, ROW, DIGEST)


def test_masks_and_numeric_control_gates(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"

    def emit(path, values, mask):
        np.savez(
            path,
            gpp=np.asarray(values, dtype=np.float64),
            mask=np.asarray(mask, dtype=bool),
            clock=np.asarray([35088, 35136], dtype=np.int64),
        )
        return teacher.sha(path)

    a_sha = emit(a, [0.0, 2.0], [False, True])
    b_sha = emit(b, [0.0, 2.0 + 1e-10], [False, True])
    result = teacher.control_arrays(a, a_sha, b, b_sha, tolerance=1e-8)
    assert not result["byte_exact"] and result["float_max_abs"]["gpp"] < 1e-8
    with pytest.raises(AssertionError):
        teacher.control_arrays(a, a_sha, b, b_sha, tolerance=0)
    b_sha = emit(b, [1e-10, 2.0], [False, True])
    with pytest.raises(AssertionError, match="zero mask"):
        teacher.control_arrays(a, a_sha, b, b_sha, tolerance=1e-8)
    b_sha = emit(b, [0.0, 2.0], [True, True])
    with pytest.raises(AssertionError):
        teacher.control_arrays(a, a_sha, b, b_sha, tolerance=1e-8)
