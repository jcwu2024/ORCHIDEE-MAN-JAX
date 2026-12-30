"""Check the Slurm replay boundaries and the decision to expand the station axis."""

import os
from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import d15_reserved as reserved


def test_reserved_probe_requires_one_visible_card(monkeypatch):
    for k, v in dict(
        SLURM_STEP_ID="0",
        SLURM_JOB_PARTITION="gnall",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS="1",
        SLURM_CPUS_PER_TASK="2",
        CUDA_VISIBLE_DEVICES="0",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_CLIENT_MEM_FRACTION="0.75",
    ).items():
        monkeypatch.setenv(k, v)
    reserved.guard("ibc13b02n02", "r03", "pilot", "01")
    reserved.guard("ibc13b02n02", "r05", "pilot", "01")
    for args in (
        ("ibc13b02n04", "r03", "pilot", "01"),
        ("ibc13b02n02", "r03", "P5", "01"),
        ("ibc13b02n02", "r01", "pilot", "01"),
    ):
        with pytest.raises(ValueError):
            reserved.guard(*args)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError):
        reserved.guard("ibc13b02n02", "r03", "pilot", "01")


def test_changed_discrete_state_cannot_win_by_speed(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "fake")
    for mode in ("base", "prefix"):
        directory = tmp_path / f"r05-gpu-{mode}-A-8-pilot-01"
        directory.mkdir()
        (directory / "complete.json").touch()

    def fake(root: Path, key, pin=None):
        row = dict.fromkeys(
            ("base", "proof", "parent", "input_pin", "pins", "weights", "initial", "lr", "norm"), "fixed"
        )
        prefix = "prefix" in key
        row.update(
            config=dict(job=os.environ["SLURM_JOB_ID"]),
            runtime=dict(versions=["0.4.38"]),
            stations=list(range(8)),
            replays=[dict(accepted=True, count=1, elapsed_s=1 if prefix else 3)] * 3,
        )
        return row, dict(state=np.array([1.0]), discrete=np.array([prefix]))

    monkeypatch.setattr(reserved, "read", fake)
    assert reserved.choose(tmp_path, "A") == "base"
