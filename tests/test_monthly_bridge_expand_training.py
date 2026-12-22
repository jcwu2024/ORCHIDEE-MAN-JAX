import json

import pytest

from research.monthly_coarse_graining import bridge_expand_training as budget


def attempt(number=1, evidence=None, physical=True):
    stages = [
        dict(stage="source-verification", status="admitted", cpu_s=2.0, wall_s=3.0, peak_mib=20.0),
        dict(stage="labels", status="technical_failed", cpu_s=5.0, wall_s=6.0, peak_mib=40.0, returncode=-1),
    ]
    checks = dict(label_evidence=evidence) if evidence is not None else {}
    if physical:
        checks["control"] = dict(pass_all=True, last_clock=876000, prefix={"pass_all": True, "max_abs": 1e-12})
    return dict(
        attempt=number,
        status="technical_failed",
        reason="interrupted",
        stages=stages,
        checks=checks,
        files={"x": {"bytes": 12}},
        cost_complete=False,
        cost=dict(cpu_s=7.0, wall_s=9.0, peak_mib=40.0, bytes=12, entries=1),
    )


def slot():
    return dict(
        site="001.0-081.0",
        rank=5,
        status="technical_failed",
        reason="retry failed",
        physical_verified=True,
        physical_attempt="sites/001.0-081.0/attempt-01",
        physical_receipt="physical",
        receipt_sha256="site",
        arm_status=dict.fromkeys(budget.ARMS, "not_attempted"),
        attempts=[dict(attempt=1), dict(attempt=2)],
        cost_complete=False,
        cost=dict(cpu_s=14.0, wall_s=18.0, peak_mib=40.0, bytes=24, entries=2),
    )


def test_teacher_attempt_preserves_partial_labels_and_earlier_control(tmp_path):
    row = slot()
    statuses = {"base": "admitted", "vc90": "technical_failed"}
    t = attempt(evidence={"arm_status": statuses, "receipt": "label_result"})
    journal = dict(
        arm_status={
            "base": dict(status="admitted", cpu_s=2.0, prefix={"pass_all": True}, timing={"cpu_s": 1, "wall_s": 1.5}),
            "vc90": dict(status="technical_failed", stage="archive", reason="disk"),
        },
        arms={
            "base": dict(
                sha="base_weight",
                last_clock=455520,
                prefix={"pass_all": True, "source": {"daily": "old"}},
                base_control={"pass_all": True},
                readback={"all_exact": True, "fields": 50},
            ),
        },
    )
    first, arms = budget.teacher_attempt(row, t, "attempt1", tmp_path / "attempt-01", "physical", journal, "run", None)
    assert first["physical_retained"] and first["physical_verified"] and first["site_physical_verified"]
    assert first["cpu_s"] == 7 and first["labels_cpu_s"] == 5 and first["arms_admitted"] == 1
    assert "site_cpu_s" not in first
    assert [r["status"] for r in arms] == ["admitted", "technical_failed"] + ["not_attempted"] * 3
    assert arms[0]["exact_daily_readback"] and arms[0]["prefix_daily"] == "old" and arms[0]["base_control_pass_all"]
    assert not any(r["training_admitted"] for r in arms)
    assert arms[1]["reason"] == "disk"
    retry, missing = budget.teacher_attempt(
        row, attempt(2, physical=False), "attempt2", tmp_path / "attempt-02", None, {}, None, None
    )
    assert retry["final_attempt"] and retry["site_cpu_s"] == 14 and not retry["physical_verified"]
    assert retry["site_physical_verified"] and not retry["physical_retained"]
    assert all(r["status"] == "not_attempted" for r in missing)


def test_stage_cost_cannot_silently_drop_interrupted_work():
    t = attempt()
    assert budget.stage_costs(t)["labels_returncode"] == -1
    t["cost"]["cpu_s"] = 2
    with pytest.raises(ValueError):
        budget.stage_costs(t)


def test_journal_hash_and_failed_journal_preserve_receipt(tmp_path):
    path = tmp_path / "labels" / "site" / "run.json"
    path.parent.mkdir(parents=True)
    record = {"arm_status": {"base": {"status": "admitted"}}, "arms": {"base": {"sha": "label"}}}
    path.write_text(json.dumps(record), encoding="utf8")
    digest = budget.sha(path)
    result = dict(run=digest, arms={"base": "label"}, arm_status={"base": "admitted"})
    proof = {}
    journal, receipt, error = budget.label_journal(
        tmp_path, "site", {"journal": result, "arm_status": result["arm_status"]}, proof
    )
    assert journal == record and receipt == digest and error is None and proof[str(path.resolve())] == digest
    path.write_text("unreadable JSON", encoding="utf8")
    changed = budget.sha(path)
    proof = {}
    journal, receipt, error = budget.label_journal(
        tmp_path, "site", {"journal_error": "damaged", "journal_sha256": changed, "arm_status": {}}, proof
    )
    assert journal == {} and receipt == changed and error == "damaged" and proof[str(path.resolve())] == changed


def test_teacher_cost_report_valid_when_no_site_admitted(monkeypatch, tmp_path):
    ids = [f"{i:03d}.0-081.0" for i in range(1, 13)]
    candidates = [{"site": s, "rank": i + 5} for i, s in enumerate(ids)]
    trial = attempt(physical=False)
    records = []
    for c in candidates:
        r = dict(trial, **c)
        site_receipt = c["site"] + "-site"
        attempt_digest = c["site"] + "-attempt"
        records.append(
            dict(
                **c,
                status="technical_failed",
                reason="interrupted",
                physical_verified=False,
                receipt_sha256=site_receipt,
                arm_status=dict.fromkeys(budget.ARMS, "not_attempted"),
                attempts=[budget.reference.base.attempt_entry(r, attempt_digest)],
                cost=r["cost"],
                cost_complete=False,
            )
        )
    overview = dict(
        selection="selection",
        denominator=12,
        rows=records,
        counts={"admitted": 0, "technical_failed": 12, "physical_failed": 0},
        admitted_arms=0,
        planned_arms=60,
        physical_verified=0,
        arm_counts={"admitted": 0, "technical_failed": 0, "physical_failed": 0, "not_attempted": 60},
        cost_complete=False,
        costs=dict(cpu_s=84.0, wall_s=108.0, peak_mib=40.0, bytes=144, entries=12),
    )
    monkeypatch.setattr(budget.study, "plan_contract", lambda *a: ({"order": ids}, "selection", candidates))
    monkeypatch.setattr(budget.reference, "summary", lambda *a, **kw: overview)

    def sealed(path, name):
        if name == "expand-reference":
            return overview, "reference"
        site = path.parent.name
        if name == "start":
            return {}, site + "-start"
        assert name == "attempt"
        return dict(trial, **next(c for c in candidates if c["site"] == site)), site + "-attempt"

    monkeypatch.setattr(budget.reference, "load_sealed", sealed)
    tables, proof, metadata = budget.teacher(tmp_path)
    assert len(tables["teacher"]) == 12 and len(tables["arms"]) == 60
    assert metadata["costs"]["cpu_s"] == 84 and metadata["counts"]["admitted"] == 0
    assert not metadata["cost_complete"] and metadata["attempts"] == 12
    assert len(proof) == 2 + 12 * 3


def example(site, arm, years):
    return dict(
        key=[site, arm],
        years=years,
        parts=[2.0] * 5 + [3.0] * 10,
        stats=[0.0] * 9,
        loading={"cpu_s": 0.1, "wall_s": 0.2},
        execution={"cpu_s": 0.5, "wall_s": 0.6},
        transfer={"cpu_s": 0.01, "wall_s": 0.02},
    )


def epoch_record(full=True):
    years = {"a": 6, "b": 24}
    keys = [(s, arm, y) for s, y in years.items() for arm in budget.ARMS]
    history = []
    for epoch in range(1, 11 if full else 2):
        chunks = [keys[i : i + 2] for i in range(0, len(keys), 2)] if full else [[keys[0], keys[-1]]]
        for i, chunk in enumerate(chunks):
            history.append(
                dict(
                    epoch=epoch,
                    examples=[example(*key) for key in chunk],
                    norm=2.0 if i == 0 else 0.5,
                    loss=5.0,
                    update=0.1,
                    cpu_s=1.0,
                    wall_s=1.1,
                )
            )
    return dict(
        history=history,
        completed=len(history),
        epochs=10,
        arms=list(budget.ARMS),
        contract=dict(years=years, total_years=sum(e["years"] for r in history for e in r["examples"])),
    )


def test_epoch_counts_full_windows_and_controls_separately():
    rows = budget.epoch_rows(epoch_record(), "fit", 43)
    assert len(rows) == 10 and all(r["full_epoch"] for r in rows)
    row = rows[0]
    assert (row["updates"], row["examples"], row["six_year_examples"], row["long_examples"]) == (5, 10, 5, 5)
    assert row["years"] == 150 and row["days"] == 150 * 365
    assert row["clipped"] == 1 and row["grad_median"] == 0.5 and row["grad_max"] == 2
    assert row["carbon_loss"] == 2 and row["auxiliary_loss"] == 3 and row["execution_cpu_s"] == 5
    partial = budget.epoch_rows(epoch_record(False), "pilot", 43)
    assert len(partial) == 1 and not partial[0]["full_epoch"] and partial[0]["years"] == 30


def test_epoch_refuses_changed_window_or_missing_arm():
    record = epoch_record()
    record["history"][0]["examples"][0]["years"] = 24
    with pytest.raises(ValueError):
        budget.epoch_rows(record, "fit", 43)
    record = epoch_record()
    record["history"][0]["examples"][0]["key"] = record["history"][0]["examples"][1]["key"]
    with pytest.raises(ValueError):
        budget.epoch_rows(record, "fit", 43)


def test_process_account_counts_prefix_process_but_not_history_twice(tmp_path):
    prior = tmp_path / "interrupted"
    final = tmp_path / "final"
    prior.mkdir()
    final.mkdir()
    build = {
        "6": {"build": {"lower": {"cpu_s": 1, "wall_s": 2}, "compile": {"cpu_s": 2, "wall_s": 3}, "temp_bytes": 100}}
    }
    old = dict(
        mode="extended",
        contract={"plan": "same"},
        starting="same",
        completed=1,
        history=[{"step": 1}],
        cpu=21,
        git="old",
        cpu_s=5,
        wall_s=7,
        peak_mib=20,
        setup_cpu_s=0.5,
        builds=build,
    )
    (prior / "run.json").write_text(json.dumps(old), encoding="utf8")
    old_digest = budget.sha(prior / "run.json")
    record = dict(
        old,
        completed=2,
        history=[{"step": 1}, {"step": 2}],
        cpu_s=9,
        wall_s=11,
        peak_mib=30,
        resume={"folder": str(prior), "step": 1, "report": old_digest},
        git="new",
    )
    (final / "run.json").write_text(json.dumps(record), encoding="utf8")
    totals, segments = budget.process_account(record, final, budget.sha(final / "run.json"))
    assert totals["prefix_processes"] == 1 and totals["training_cpu_s"] == 14 and totals["training_wall_s"] == 18
    assert totals["build_cpu_s"] == 6 and totals["training_peak_mib"] == 30 and totals["setup_cpu_s"] == 1
    assert totals["final_entries"] == 1 and totals["retained_entries"] == 2
    assert [r["completed"] for r in segments] == [1, 2] and [r["report"] for r in segments][0] == old_digest
    assert len(record["history"]) == 2


def test_saved_control_and_pilot_check_rows_cover_every_proof():
    compare = dict(count=10, max_abs=0.0, pass_all=True)
    control = {
        "comparison": {"rows": [dict(count=3, max_abs=0.0)] * 5, "checkpoints": {str(k): compare for k in (0, 1, 5)}}
    }
    pilot = dict(
        history=[{"examples": [{"key": ["short", "base"]}, {"key": ["new", "base"]}], "norm": 3.0, "update": 0.2}],
        prefix=dict.fromkeys(budget.ARMS, compare),
        repeat={"row": {"count": 2, "max_abs": 0.0}, "tree": compare},
    )
    rows = budget.check_rows(control, pilot, 71)
    assert len(rows) == 15 and sum(r["mode"] == "control" for r in rows) == 8
    assert sum(r["check"] == "new_label_prefix" for r in rows) == 5
    assert rows[-1]["site"] == "new" and rows[-1]["update_norm"] == 0.2
