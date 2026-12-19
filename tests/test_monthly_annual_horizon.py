"""Test the full-year extension's separation and identity gates."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import stage_replay
from research.monthly_coarse_graining.annual_audit import state_error
from research.monthly_coarse_graining.annual_horizon import verify_year
from research.monthly_coarse_graining.delivery_capture import sha


def test_annual_identity_and_end_of_year_mask(tmp_path, monkeypatch):
    days = tmp_path / "archive"
    capture = tmp_path / "capture"
    days.mkdir()
    capture.mkdir()
    roots = np.zeros((365, 48, 11))
    roots[:, :, 2] = 1
    seq = np.arange(1, 365 * 48 + 1).reshape(365, 48)
    fields = {"roots": roots, "istp": seq}
    old = {k: v[:101].copy() for k, v in fields.items()}
    np.savez_compressed(capture / "stages.npz", **fields)
    (capture / "used_run.def").write_bytes(b"deck")

    def rows(mask):
        return b"\n".join(json.dumps(dict(day=i + 1, **({"mask": mask} if mask else {}))).encode() for i in range(365))

    (days / "days.jsonl").write_bytes(rows(4))
    (capture / "days.jsonl").write_bytes(rows(None))
    info = dict(
        site="109",
        year=2002,
        initial_clock=0,
        checkpoint_sha256="restart",
        forcing_sha256="weather",
        physics="tree",
        deck_sha256=sha(b"deck"),
        ledger=sha(rows(4)),
        old_frames="f",
        matched_fields=42,
        parameters=[1.0],
        arjv=1.0,
        days=365,
        readout_differences={},
        daily=sha(rows(None)),
        frames=sha((capture / "stages.npz").read_bytes()),
        control=str(days),
    )
    (capture / "run.json").write_text(json.dumps(info))
    monkeypatch.setattr(stage_replay, "load", lambda *_: (old, info | {"days": 101, "frames": "prefix"}))
    f, source = verify_year(capture, tmp_path)
    np.testing.assert_array_equal(f["istp"], seq)
    assert source["prefix"] == "prefix"
    roots[-1, -1, 0] = 1
    np.savez_compressed(capture / "stages.npz", **fields)
    info["frames"] = sha((capture / "stages.npz").read_bytes())
    (capture / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="annual row 365"):
        verify_year(capture, tmp_path)


def test_state_comparison_requires_actual_optimizer_steps_and_moments():
    x = [np.ones(2), np.array(7), np.zeros(2), np.zeros(2)]
    y = [a.copy() for a in x]
    y[0][0] += 1e-12
    assert 0 < state_error(x, y, 7)["parameter_max"] < 1e-11
    with pytest.raises(ValueError, match="Adam steps"):
        state_error(x, y, 8)
    y[-1][0] += 0.1
    with pytest.raises(AssertionError):
        state_error(x, y, 7)
