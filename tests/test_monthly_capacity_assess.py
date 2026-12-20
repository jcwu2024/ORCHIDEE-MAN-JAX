from pathlib import Path

import pytest

from research.monthly_coarse_graining import capacity_assess as assess


def metadata(task, mode, *, excluded=False):
    n = assess.COUNTS[task]
    sites = [*assess.long.MAIN, *(f"mock{i}" for i in range(n - len(assess.long.MAIN)))]
    rows = [dict(site=s, status="admitted") for s in sites]
    if excluded:
        rows.extend(dict(site=f"failed{i}", status="excluded") for i in range(3))
    return dict(
        task=task,
        mode=mode,
        roster=dict(group="train", rows=rows),
        network=dict(assess.NETWORK),
        parameters=assess.PARAMETERS,
        completed=assess.STEPS[task],
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        contract=dict(years={s: 24 if mode == "extended" and s in assess.long.MAIN else 6 for s in sites}),
        checkpoints={str(assess.STEPS[task]): dict(file="final.npz")},
    )


def test_registered_capacity_task_mode_steps_and_rosters():
    for task, mode, kind in (
        ("core29", "short", "long"),
        ("core29", "extended", "validation"),
        ("expanded", "extended", "long"),
        ("matched", "short", "long"),
        ("10A", "short", "validation"),
        ("10B", "short", "validation"),
    ):
        meta = metadata(task, mode, excluded=task == "core29")
        assert len(assess.training_sites(meta, kind)) == assess.COUNTS[task]
    invalid = metadata("10B", "short")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(invalid, "long")
    invalid["completed"] += 1
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(invalid, "validation")
    invalid = metadata("core29", "extended", excluded=True)
    invalid["network"]["memory"] = 48
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(invalid, "long")
    invalid = metadata("core29", "extended", excluded=True)
    with pytest.raises(ValueError, match="training roster"):
        assess.training_sites({**invalid, "roster": {"group": "train", "rows": invalid["roster"]["rows"][:29]}}, "long")
    invalid = metadata("expanded", "extended")
    invalid["contract"]["years"][assess.long.MAIN[0]] = 6
    with pytest.raises(ValueError, match="wider-memory years"):
        assess.training_sites(invalid, "long")


def test_original_roster_keeps_core29_exclusions_and_58_subset(monkeypatch):
    core = metadata("core29", "short", excluded=True)
    active = assess.training_sites(core, "long")
    original = core["roster"]
    root = Path("root")

    def physical_roster(panel, group):
        assert panel == root / assess.long.PANEL and group == "train"
        return original

    monkeypatch.setattr(assess.shared_data, "roster", physical_roster)
    assert assess.original_roster(root, core, active, "validation") is original
    expanded = metadata("expanded", "short")
    wider = assess.training_sites(expanded, "long")
    assert active <= wider
    assert assess.original_roster(root, expanded, wider, "long") is original
    with pytest.raises(ValueError, match="old 29"):
        assess.original_roster(root, expanded, (wider - {next(iter(active))}) | {"replacement"}, "long")


def synthetic_receipt(monkeypatch, tmp_path, kind):
    root, folder = Path("fixedroot"), tmp_path / "evaluation"
    task = "10A" if kind == "validation" else "expanded"
    meta = metadata(task, "short")
    active = assess.training_sites(meta, kind)
    ck = dict(network=assess.NETWORK, step=meta["completed"], weights="weights", report="fit")
    ident = {"backend": "cpu", "x64": True}
    roster = {"group": "validation", "rows": [{"site": "mockdev", "status": "admitted"}]}
    original = {"group": "train", "rows": [{"site": "original"}]}
    source = {"capacity_fit": "f", "capacity_assess": "a"}
    protocol_file = tmp_path / "protocol.md"
    protocol_file.write_text("frozen")
    protocol = assess.sha(protocol_file.read_bytes())
    candidate = {"candidate": {"fit": ck}, "signed_candidate": {"fit": ck, "backend": "signed_rooted"}}
    record = dict(
        format=1,
        status="complete",
        kind=kind,
        task=task,
        mode="short",
        network=assess.NETWORK,
        parameters=assess.PARAMETERS,
        fit_path="mockfit",
        fit=ck,
        source=source,
        protocol=protocol,
        group="validation" if kind == "validation" else "train",
        physics=meta["physics"],
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(assess.OBS),
        backend="cpu",
        precision="float64",
        runtime=ident,
        environment=assess.ENV,
        **candidate,
    )
    if kind == "validation":
        record.update(roster=roster, plan=protocol, historical={})
    else:
        record.update(
            roster=meta["roster"],
            reference_roster=original,
            windows={k: list(v) for k, v in assess.long.WINDOWS.items()},
            score_floor=list(assess.shared_score.FLOOR),
            sites={
                s: {
                    "role": "main"
                    if s in assess.long.MAIN
                    else "additional"
                    if s == assess.long.EXTRA
                    else "original_physical_failure"
                }
                for s in assess.long.SITES
            },
        )
    digest = "report"
    complete = assess.seal(record, digest)
    checks = []
    monkeypatch.setattr(assess, "PLAN", protocol_file)
    monkeypatch.setattr(assess, "verified_fit", lambda *a: (meta, active, ck))
    monkeypatch.setattr(assess, "scripts", lambda *a: source)
    monkeypatch.setattr(assess, "fingerprints", lambda *a: candidate)
    monkeypatch.setattr(assess, "original_roster", lambda *a: original if kind == "long" else None)
    monkeypatch.setattr(assess.weak_directions, "complete_report", lambda *a: (record, digest))
    monkeypatch.setattr(assess, "read_json", lambda *a: complete)
    monkeypatch.setattr(assess.spatial_evidence, "digest", lambda *a: digest)
    monkeypatch.setattr(assess.cross, "development_roster", lambda *a: roster)
    monkeypatch.setattr(assess, "check_unchanged", lambda *a: checks.append("final_checkpoint"))
    return root, folder, record, ident, checks


def test_validation_readback_uses_original_gate_without_history(monkeypatch, tmp_path):
    root, folder, record, ident, checks = synthetic_receipt(monkeypatch, tmp_path, "validation")

    def checked(r, f, item, identity, historical):
        assert r == root and f == folder and item is record and identity is ident and historical == {}
        checks.append("validation")
        return 41

    monkeypatch.setattr(assess.review, "check_validation", checked)
    result, digest, count = assess.readback(root, folder, ident)
    assert result is record and digest == "report" and count == 41
    assert checks == ["validation", "final_checkpoint"]

    record["historical"] = {"strict": "old-model"}
    with pytest.raises(ValueError, match="new-weight prediction"):
        assess.readback(root, folder, ident)
    record["historical"] = {}
    record["fit"] = {"network": dict(memory=48)}
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.readback(root, folder, ident)


def test_long_readback_checks_roles_windows_and_propagates_review_failure(monkeypatch, tmp_path):
    root, folder, record, ident, checks = synthetic_receipt(monkeypatch, tmp_path, "long")

    def checked(r, f, item, identity):
        assert r == root and f == folder and item is record and identity is ident
        checks.append("long")
        return 17

    monkeypatch.setattr(assess.review, "check_long", checked)
    assert assess.readback(root, folder, ident)[2] == 17
    assert checks == ["long", "final_checkpoint"]
    record["sites"][assess.long.EXTRA]["role"] = "main"
    with pytest.raises(ValueError, match="diagnostic denominator"):
        assess.readback(root, folder, ident)
    record["sites"][assess.long.EXTRA]["role"] = "additional"

    def failed(*a):
        raise ValueError("daily audit readback")

    monkeypatch.setattr(assess.review, "check_long", failed)
    with pytest.raises(ValueError, match="daily audit"):
        assess.readback(root, folder, ident)


def test_checkpoint_receipt_is_rechecked_after_readback(monkeypatch, tmp_path):
    meta = metadata("10A", "short")
    ck = dict(network=assess.NETWORK, weights="correct", step=meta["completed"])
    plan = tmp_path / "protocol.md"
    plan.write_text("frozen")
    source, protocol = {"one": "source"}, assess.sha(plan.read_bytes())
    monkeypatch.setattr(assess, "PLAN", plan)
    monkeypatch.setattr(assess, "scripts", lambda *a: source)
    monkeypatch.setattr(assess.shared_assess, "provenance", lambda *a: ck)
    monkeypatch.setattr(assess.spatial_evidence, "digest", lambda *a: "wrong")
    with pytest.raises(ValueError, match="changed checkpoint"):
        assess.check_unchanged(tmp_path, meta, ck, source, protocol)
    monkeypatch.setattr(assess.spatial_evidence, "digest", lambda *a: "correct")
    assess.check_unchanged(tmp_path, meta, ck, source, protocol)
