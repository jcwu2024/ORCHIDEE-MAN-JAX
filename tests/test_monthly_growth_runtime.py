"""The extended model must use the old API and the same seven-file standalone contract."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import growth_runtime as pack
from research.monthly_coarse_graining import growth_runtime_check as replay


def test_public_runtime_and_distinct_training_roots(tmp_path):
    assert pack.existing_runtime()["station"] == "021.0-111.0"
    assert replay.LABELS == pack.evaluation.NEW
    for key in replay.LABELS:
        model, inputs, result = replay.paths(tmp_path, key, "01", "02")
        assert model == tmp_path / pack.growth_run.OUT / key / "runtime-01/model"
        assert inputs == tmp_path / pack.replay.OUT / pack.replay.EXAMPLE
        assert result == tmp_path / pack.growth_run.OUT / key / "replay-02"
        with pytest.raises(ValueError, match="runtime name"):
            replay.paths(tmp_path, key, "../01", "02")


def test_optimizer_and_teacher_are_prohibited_by_input_audit():
    model, inputs, result = replay.paths(Path("example"), "m96-18", "01", "01")
    permitted = {model / f for f in ("manifest.json", "network.npz", "sha256.txt")}
    permitted.update(inputs / f for f in ("manifest.json", "initial.npz", "forcing.npz", "sha256.txt"))
    replay.original.check_opens(permitted, model, inputs)
    for f in (model / "adam.npz", inputs / "labels.npz", result / "fake_input"):
        with pytest.raises(ValueError, match="standalone data mismatch"):
            replay.original.check_opens(permitted | {f}, model, inputs)
