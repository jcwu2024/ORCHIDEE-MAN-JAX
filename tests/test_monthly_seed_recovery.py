"""Verify interrupted CPU accounting separately from the original scientific scores."""

import json
from pathlib import Path

import pytest

from research.monthly_coarse_graining import seed_recovery as recovery


def emit(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return recovery.digest(path)


def seal(folder, record):
    sig = emit(folder / "run.json", record)
    emit(folder / "complete.json", dict(run=sig))
    return sig


@pytest.fixture
def records(tmp_path, monkeypatch):
    # Deep pytest worktrees can exceed MAX_PATH before the optimizer file name.
    monkeypatch.setattr(recovery, "BASE", Path("data"))
    base = tmp_path / recovery.BASE
    archive = base / recovery.ARCHIVE / "m48" / "43" / "short"
    summary = base / recovery.RUNS / "summary"
    resumed = summary.parent / "m48" / "fit" / "core29" / "43" / "short"
    pre = resumed.parent / "pre"
    for folder in (archive, resumed, pre, summary):
        folder.mkdir(parents=True)
    parent = seal(pre, dict(completed=1460))
    entry = dict(file="weights-00010.npz", optimizer="optimizer-00010.npz")
    for folder in (archive, resumed):
        (folder / entry["file"]).write_bytes(b"parameters")
        (folder / entry["optimizer"]).write_bytes(b"moments")
    entry.update(
        sha=recovery.digest(archive / entry["file"]), optimizer_sha=recovery.digest(archive / entry["optimizer"])
    )
    fields = dict.fromkeys(recovery.FIELDS, "unchanged")
    fields.update(
        variant="m48",
        task="core29",
        mode="short",
        network=dict(seed=43),
        cpu=8,
        git="head",
        physics=recovery.PHYSICS,
        backend="cpu",
        precision="float64",
        starting=dict(report=parent),
        checkpoints={"10": entry},
    )
    history = [dict(step=j, loss=5.0) for j in range(1, 731)]
    old = dict(**fields, history=history[:10], completed=10, cpu_s=20, wall_s=24, peak_mib=15)
    prefix = emit(archive / "run.json", old)
    resume = dict(run=prefix, folder=str(archive), step=10)
    new = dict(**fields, resume=resume, history=history, completed=730, cpu_s=1200, wall_s=1234, peak_mib=10)
    item = dict(
        archived=str(archive),
        original=str(resumed),
        family="m48",
        seed=43,
        cpu=8,
        task="core29",
        report=prefix,
        completed=10,
        remaining=720,
        weights=entry["sha"],
        adam=entry["optimizer_sha"],
        parent=parent,
        commit="head",
        files=3,
        bytes=sum(p.stat().st_size for p in archive.iterdir()),
        cpu_s=20,
        wall_s=24,
        peak_mib=15,
    )
    return archive, resumed, summary, item, new


@pytest.mark.parametrize("damage", ["history", "moment", "setup", "boundary", "skipped", "files", "ledger", "summary"])
def test_changed_prefix_or_disconnected_evidence_rejected(tmp_path, monkeypatch, damage, records):
    base = tmp_path / recovery.BASE
    archive, resumed, summary, item, record = records
    if damage == "history":
        record["history"][0]["loss"] = 6.0
    elif damage == "moment":
        (resumed / "optimizer-00010.npz").write_bytes(b"reinitialized")
    elif damage == "setup":
        record["rate"] = 0.05
    elif damage == "boundary":
        record["resume"]["step"] = 1
    elif damage == "skipped":
        record["history"][10]["step"] = 12
    elif damage == "files":
        (archive / "failure.json").write_text("{}")
    elif damage == "ledger":
        item["cpu_s"] = 17
    sig = seal(resumed, record)
    proof = {str(resumed): "other" if damage == "summary" else sig, str(resumed.parent / "pre"): item["parent"]}
    seal(summary, dict(scope="all", proof=proof))
    monkeypatch.setattr(recovery, "GRID", {("m48", 43)})
    monkeypatch.setattr(recovery, "MANIFEST", emit(base / recovery.ARCHIVE / "manifest.json", [item]))
    out = tmp_path / "audit.tsv"
    with pytest.raises(ValueError):
        recovery.run(tmp_path, out)
    assert not out.exists()


def test_prefix_accounted_once_without_extra_updates_or_overwriting(tmp_path, monkeypatch, records):
    base = tmp_path / recovery.BASE
    _, resumed, summary, item, record = records
    proof = {str(resumed): seal(resumed, record), str(resumed.parent / "pre"): item["parent"]}
    seal(summary, dict(scope="all", proof=proof))
    monkeypatch.setattr(recovery, "GRID", {("m48", 43)})
    manifest = base / recovery.ARCHIVE / "manifest.json"
    monkeypatch.setattr(recovery, "MANIFEST", emit(manifest, [item]))
    (row,) = recovery.audit(base)
    assert row["prefix_steps"] + row["resumed_steps"] == row["total_steps"] == 730
    assert row["prefix_cpu_s"] == 20 and row["joint_cpu_s"] == 1220 and row["peak_mib"] == 15
    out = tmp_path / "audit.tsv"
    recovery.run(tmp_path, out)
    assert len(out.read_text().splitlines()) == 2
    with pytest.raises(FileExistsError):
        recovery.run(tmp_path, out)
    emit(manifest, [item, item])
    with pytest.raises(ValueError, match="manifest"):
        recovery.audit(base)
