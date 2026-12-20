"""Account for a single process once even when multiple comparisons share its pretraining."""

import json

import pytest

from research.monthly_coarse_graining import network_receipts as ledger


def example(folder, nested):
    folder.mkdir(parents=True)
    identity = dict(
        command=["model.py", "--cpu", "8", "--output", str(folder)],
        physics=ledger.PHYSICS,
        git="ab",
        cpu=8,
        backend="cpu",
        precision="float64",
    )
    record = dict(cpu_s=10, wall_s=12, peak_mib=20, completed=10)
    record.update({"identity": identity} if nested else identity)
    (folder / "run.json").write_text(json.dumps(record))
    (folder / "complete.json").write_text(json.dumps({"run": ledger.digest(folder / "run.json")}))


def test_accounting_for_parallel_jobs_and_assets(tmp_path):
    base = tmp_path / ledger.FOLDERS[0]
    example(base / "fit", False)
    example(base / "probe", True)
    (base / "figure.png").write_bytes(b"asset")
    rows, totals = ledger.collect(tmp_path, "window")
    assert len(rows) == totals["total"]["processes"] == 2
    assert totals["total"]["files"] == 5
    assert totals["total"]["cpu_s"] == 20
    assert totals["total"]["peak_mib"] == 20
    assert totals["total"]["wall_s_sum"] == 24
    assert totals["total"]["bytes"] == sum(p.stat().st_size for p in base.rglob("*") if p.is_file())


def test_missing_or_unsealed_run_fails(tmp_path):
    folder = tmp_path / ledger.FOLDERS[0] / "joint"
    example(folder, False)
    (folder / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="unsealed"):
        ledger.collect(tmp_path, "window")
    (folder / "failure.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        ledger.collect(tmp_path, "window")
