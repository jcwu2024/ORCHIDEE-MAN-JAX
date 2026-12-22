import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research.monthly_coarse_graining import bridge_direction_cost as audit


def save(file, record):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(record), encoding="utf8")
    return audit.sha(file)


def measure(cpu):
    return dict(cpu_s=cpu, wall_s=None if cpu is None else cpu + 1, peak_mib=10.0, private_mib=20.0)


def native_fixture(root):
    folder = root / audit.fit.BASE
    ident = {"backend": "cpu"}
    source = {"source": "unchanged"}
    names = [f"site-{i}" for i in range(46)]
    selection = dict(
        new=names,
        diagnostic=names[:8],
        fit=names[8:],
        protocol=audit.plan.PLAN_SHA,
        runtime=ident,
        cpu=19,
        **measure(2),
    )
    s_sha = save(folder / "selection/run.json", selection)
    save(folder / "selection/complete.json", dict(run=s_sha, new=46, diagnostic=8, fit=38))
    contract = save(folder / "teacher/contract.json", dict(selection=s_sha, source=source, runtime=ident, new=names))
    sites = {}
    for i, site in enumerate(names):
        physical = i == 1
        raw = dict(
            arms=dict.fromkeys(audit.plan.ARMS, "label") if not physical else {},
            status="physical_failed" if physical else "admitted",
            report="label-report",
            reason="gate" if physical else None,
            failures={"base": {"reason": "gate"}} if physical else {},
            unattempted=list(audit.plan.ARMS[1:]) if physical else [],
            unverified=[],
            interrupted=False,
            files={},
            **measure(10),
        )
        path = folder / "teacher/sites" / site / "attempt-0001" / "attempt.json"
        digest = save(path, raw)
        attempt = dict(
            number=1,
            folder=path.parent.relative_to(root).as_posix(),
            receipt=digest,
            status=raw["status"],
            report=raw["report"],
            arms=raw["arms"],
            reason=raw["reason"],
            bytes=path.stat().st_size,
            **measure(10),
        )
        sites[site] = dict(site=site, role="diagnostic" if i < 8 else "fit", **attempt, attempts=[attempt])
    workers = {}
    for slot, statuses in (
        ("pilot", ["complete"]),
        ("batch-0", ["failed", "complete"]),
        ("batch-1", ["running", "complete"]),
        ("batch-2", ["complete"]),
        ("batch-3", ["complete"]),
    ):
        workers[slot] = []
        for i, status in enumerate(statuses, 1):
            path = folder / "teacher/workers" / slot / f"attempt-{i:04d}" / "run.json"
            report = dict(
                contract=contract,
                runtime=ident,
                source=source,
                status=status,
                cpu=19,
                scheduled=names,
                sites={},
                reason="error" if status == "failed" else None,
                **measure(20 if status == "complete" else 5),
            )
            digest = save(path, report)
            workers[slot].append(
                dict(
                    folder=path.parent.relative_to(root).as_posix(),
                    status=status,
                    files={"run.json": {"sha": digest, "bytes": path.stat().st_size}},
                    **measure(report["cpu_s"]),
                )
            )
    reference = dict(
        protocol=audit.plan.PLAN_SHA,
        selection=s_sha,
        runtime=ident,
        source=source,
        contract=contract,
        sites=sites,
        summary=audit.teacher.summarize_sites(sites),
        workers=workers,
        collection_costs=audit.teacher.worker_costs(workers),
        cpu=19,
        finalization=measure(4),
    )
    t_sha = save(folder / "teacher/run.json", reference)
    save(folder / "teacher/complete.json", dict(run=t_sha, sites=46))
    details = {
        s: dict(role=v["role"], status=v["status"], attempts=[{"receipt": v["receipt"]}]) for s, v in sites.items()
    }
    header = dict(teacher=t_sha, contract=contract, runtime=ident, source=source, cpu=19)
    verification = folder / "teacher/verification"
    save(verification / "attempt-0001/run.json", dict(**header, sites={}, **measure(1)))
    save(verification / "attempt-0001/failure.json", dict(**header, sites={}, reason="failed", **measure(3)))
    save(verification / "attempt-0002/run.json", dict(**header, sites={}, **measure(2)))
    complete = save(verification / "attempt-0003/run.json", dict(**header, sites=details, **measure(5)))
    save(verification / "attempt-0003/complete.json", dict(run=complete, sites=46))
    (verification / "attempt-0004").mkdir()
    return ident, dict(selection=s_sha, teacher=t_sha, verification=complete), reference


def test_teacher_billing_uses_workers_not_overlapping_sites_and_one_cost_per_verification():
    with TemporaryDirectory(prefix="bridge-direction-cost-") as temp:
        root = Path(temp)
        ident, linkage, reference = native_fixture(root)
        rows, total = audit.preparation(root, linkage, ident, {})
        assert len(rows["sites"]) == 46 and len(rows["workers"]) == 7
        assert all(not r["chargeable"] for r in rows["sites"])
        assert all(r["chargeable"] for r in rows["workers"])
        assert total["collection"]["cpu_s"] == 110
        assert total["site_diagnostic"]["worker_cpu_s"] == 460
        verification = [r for r in rows["preparation"] if r["phase"] == "verification"]
        assert [r["status"] for r in verification] == ["failed", "interrupted", "complete", "interrupted"]
        assert [r["cpu_s"] for r in verification] == [3, 2, 5, None]
        assert verification[0]["last_run"] != verification[0]["failure_receipt"]
        assert verification[2]["sealed_run"] == linkage["verification"]
        assert total["verification"]["cpu_s"] == 10 and total["verification"]["incomplete"] == 2
        assert total["known_cpu_s"] == 110 + 2 + 4 + 10 and not total["cost_complete"]
        assert reference["collection_costs"]["incomplete"] == 1


def synthetic_history():
    years = {f"s{i}": (6 if i < 50 else 24) for i in range(58)}
    rotated = list(years)[:30]
    rows = []
    for epoch in range(1, 5):
        for i, (site, years_i) in enumerate(years.items()):
            axis = audit.fit.PAIRS[(i + epoch - 1) % 4] if site in rotated else "slow"
            examples = [dict(key=[site, arm], years=years_i, stats=[0.0] * 9) for arm in audit.fit.arms(axis)]
            rows.append(
                dict(
                    epoch=epoch,
                    step=len(rows) + 1,
                    examples=examples,
                    loss=2.0,
                    original=1.0,
                    smooth_B=0.5,
                    smooth_D=0.5,
                    A=0.25,
                    B=0.25,
                    D=0.25,
                    update=0.01,
                    norm=1.5 if i < 2 else 0.5,
                    base_repeat=0.0,
                    cotangent_norm=0.1,
                    cpu_s=1.0,
                    wall_s=1.1,
                    extra_forward={"cpu_s": 0.1},
                )
            )
    return dict(years=years, total_years=9840, rotated_sites=rotated), rows


def test_epoch_rotation_counts_full_equal_budget():
    contract, history = synthetic_history()
    record = dict(contract=contract, history=history)
    rows = audit.epochs(record, 43)
    assert len(rows) == 4 and all(r["examples"] == 290 for r in rows)
    assert sum(r["years"] for r in rows) == 9840
    assert sum(r["resp_stations"] for r in rows) == sum(r["alloc_stations"] for r in rows) == 30
    assert sum(r["residence_stations"] for r in rows) == 30 and sum(r["slow_stations"] for r in rows) == 142
    for i, item in enumerate(history[58]["examples"]):
        item["key"][1] = history[0]["examples"][i]["key"][1]
    with pytest.raises(ValueError):
        audit.epochs(record, 43)


def checks():
    result = {}
    for name, axis in (
        ("original_6", "slow"),
        ("original_24", "slow"),
        ("resp", "resp"),
        ("alloc", "alloc"),
        ("residence", "residence"),
    ):
        result[name] = dict(
            reference_type="original_joint" if name.startswith("original") else "repeated_update",
            keys=[["site", a] for a in audit.fit.arms(axis)],
            years=24 if name == "original_24" else 6,
            reference={"cpu_s": 5.0, "wall_s": 6.0},
            execution={"cpu_s": 3.0, "wall_s": 4.0},
            errors={"loss": 0.0, "gradient": 0.0},
            max_abs=0.0,
            discrete_equal=True,
            norm=1.5,
            update=0.01,
            base_repeat=0.0,
            cotangent_norm=0.1,
        )
    return result


def test_control_windows_and_repeat_proofs_are_reported():
    rows = audit.control_rows({"checks": checks()}, 71)
    assert len(rows) == 5
    assert [r["years"] for r in rows] == [6, 24, 6, 6, 6]
    assert rows[2]["reference_type"] == "repeated_update" and rows[1]["reference_type"] == "original_joint"
    assert rows[-1]["arms"].endswith("residence_minus,residence_plus")
    assert rows[-1]["error_gradient"] == 0 and rows[-1]["reference_cpu_s"] == 5


def builds():
    build = dict(lower={"cpu_s": 1.0, "wall_s": 2.0}, compile={"cpu_s": 2.0, "wall_s": 3.0}, temp_bytes=100)
    return {n: dict(forward=build, gradient=build) for n in ("6", "24")}


def test_resumed_process_history_not_charged_twice():
    with TemporaryDirectory(prefix="bridge-direction-cost-") as temp:
        root = Path(temp)
        prior, final = root / "prior", root / "final"
        previous = dict(
            completed=1,
            history=[{"step": 1}],
            source="source",
            contract={"schedule": "same"},
            starting="same",
            initial="same",
            cpu=19,
            git="before",
            peak_mib=10.0,
            cpu_s=30.0,
            wall_s=40.0,
            setup_cpu_s=1.0,
            builds=builds(),
        )
        digest = save(prior / "run.json", previous)
        record = dict(
            previous,
            completed=2,
            history=[{"step": 1}, {"step": 2}],
            cpu_s=40.0,
            wall_s=50.0,
            resume=dict(folder=str(prior), step=1, report=digest, cpu_s=30.0, wall_s=40.0),
        )
        last = save(final / "run.json", record)
        details = audit.processes(final, record, last, {})
        assert [r["completed"] for r in details] == [1, 2]
        assert sum(r["build_cpu_s"] for r in details) == 24
        total = audit.bridge_stage_cost.accumulated(record)
        assert total["cpu_s"] == 70 and total["resumed"] == 1
        record["history"][0] = {"step": 999}
        with pytest.raises(ValueError):
            audit.processes(final, record, last, {})


def test_collect_verifies_control_receipts_and_never_bills_historical_joint(monkeypatch):
    with TemporaryDirectory(prefix="bridge-direction-cost-") as temp:
        root = Path(temp)
        ident = {"backend": "cpu"}
        years, history = synthetic_history()
        linkage = dict(
            selection="selected", teacher="teacher", verification="verified", rotated_sites=years["rotated_sites"]
        )
        records, receipts = {}, {}
        for seed in audit.fit.SEEDS:
            receipts[seed] = save(root / audit.fit.pair.BASE / "fit/joint" / str(seed) / "run.json", {"old": True})
            contract = dict(
                years,
                **{k: v for k, v in linkage.items() if k != "rotated_sites"},
                joint=receipts[seed],
                schedule="order",
                control=True,
                control_report=None,
            )
            initial = dict(sha="start", optimizer_sha="Adam")
            common = dict(
                runtime=ident,
                starting={"weights": "M48"},
                initial=initial,
                source="source",
                cpu=19,
                git="git",
                parameters=34512,
                builds=builds(),
                peak_mib=10.0,
            )
            control = dict(
                **common,
                control=True,
                contract=contract,
                checkpoints={"0": initial},
                checks=checks(),
                cpu_s=100.0,
                wall_s=150.0,
            )
            path = audit.fit.location(root, "control", seed)
            control_sha = save(path / "run.json", control)
            save(path / "complete.json", dict(run=control_sha))
            record = dict(
                **common,
                control=False,
                contract=dict(contract, control=False, control_report=control_sha),
                completed=232,
                history=history,
                checkpoints={"0": initial, "232": dict(sha="trained", optimizer_sha="trained-adam")},
                cpu_s=300.0,
                wall_s=350.0,
            )
            path = audit.fit.location(root, "fit", seed)
            receipt = save(path / "run.json", record)
            save(path / "complete.json", dict(run=receipt, updates=232))
            records[path] = record
        monkeypatch.setattr(audit.fit, "verify_fit", lambda root, folder: records[folder])
        monkeypatch.setattr(audit.fit, "JOINT", receipts)
        monkeypatch.setattr(audit, "preparation", lambda *args: ({}, {"known_cpu_s": 20}))
        rows, proof, processes, _ = audit.collect(root, ident)
        assert len(rows["runs"]) == 4 and len(rows["epochs"]) == 8 and len(rows["checks"]) == 10
        assert sum(r["cpu_s"] for r in rows["runs"]) == 800 and sum(r["steps"] for r in rows["runs"]) == 464
        assert len(processes) == 4 and len(proof) == 6
        assert not any(r["report"] in receipts.values() for r in rows["runs"])
        records[next(iter(records))]["contract"]["control_report"] = "different"
        with pytest.raises(ValueError):
            audit.collect(root, ident)
