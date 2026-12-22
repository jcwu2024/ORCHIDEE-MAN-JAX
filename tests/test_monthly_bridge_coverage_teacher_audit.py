"""Synthetic checks for the read-only B27a scientific and accounting export."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_coverage_reference as ref
from research.monthly_coarse_graining import bridge_coverage_teacher_audit as audit

prior = ref.prior


def write(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.write(path, item)
    return audit.sha(path)


def fixture_arms():
    params = np.array([50.0, 0.25, 0.2, 8.0])
    annual = [
        dict(
            year=y,
            days=365,
            sums=dict(GPP=1.0, NPP=0.6, resp_maint=0.3, resp_growth=0.1),
            endpoint=dict(AGB=3.0, BGB=4.0),
            means=dict(GPP=1.0 / 365, NPP=0.6 / 365, AGB=3.0, BGB=4.0, resp_maint=0.3 / 365, resp_growth=0.1 / 365),
            zero_gpp=0,
        )
        for y in prior.YEARS
    ]
    source = dict(
        origin=dict(case="original"),
        parameters=params.tolist(),
        arjv=2.5,
        co2=[318.57, 319.17, 319.56, 320.88, 321.62, 322.48],
        ordinary={arm: {"sha": "old-" + arm} for arm in ref.ARMS},
        original=dict(annual=annual),
    )
    exposures = {prior.factor_key(f): prior.expected_exposure(source, f) for f in (1.0, 1.1)}
    fields = {f"field{i}": dict(shape=[2190], dtype="<f8", sha=f"hash{i}") for i in range(audit.FIELDS)}

    def metrics(factor, arm):
        return dict(
            factor=factor,
            arm=arm,
            parameters=(params * prior.native.ARMS[arm]).tolist(),
            multipliers=list(prior.native.ARMS[arm]),
            arjv=2.5,
            exposure=exposures[prior.factor_key(factor)]["physical"]["sha"],
            closure=dict.fromkeys(prior.CLOSURES, 1e-12),
            annual=annual,
            annual_delta_from_original_base=prior.directions.annual_delta(annual, annual),
            last_clock=ref.CLOCK + ref.DAYS * 48,
            min_soil_K=290.0,
            active=100,
            zero_days=0,
            build=dict(reused=factor != 1.0, lower={"cpu_s": 1.0}, compile={"cpu_s": 2.0}),
            timing=dict(cpu_s=4.0, wall_s=5.0),
        )

    checks = {k: dict(exact=True, max_abs=0.0) for k in fields}
    checks.update({k: dict(exact=True, mismatches=0) for k in ("zero_gpp_steps", "zero_gpp_days")})
    control = dict(
        certified=True,
        metrics=metrics(1.0, "base"),
        actual_fields=fields,
        original_fields=fields,
        comparison=dict(exact=True, failed=[], fields=checks),
        cpu_s=8.0,
        wall_s=9.0,
    )
    row = dict(number=1, report="manifest", arms={"1.1": {}}, status="admitted")
    run = dict(
        control=control,
        original=source,
        origin={"case": "derived"},
        exposures=exposures,
        arms={},
        readbacks={},
        source_fields=list(fields),
    )
    proof = dict(zero=dict(status="checked", certified=True, exact=True, failed=[]), arms={"1.1": {}})
    receipt = dict(files={}, failures={}, unattempted=[], unverified=[])
    for arm in ref.ARMS:
        key = prior.arm_key(1.1, arm)
        row["arms"]["1.1"][arm] = key
        run["arms"][key] = dict(metrics(1.1, arm), sha=key)
        run["readbacks"][key] = dict(sha=key, exact=True, fields=list(fields), cpu_s=6.0, wall_s=7.0)
        proof["arms"]["1.1"][arm] = dict(status="checked", sha=key, report=row["report"], fields=audit.FIELDS)
        receipt["files"][key + ".npz"] = dict(sha=key, bytes=13)
    return row, receipt, run, proof


def test_complete_arms_zero_fields_and_exposure(monkeypatch):
    monkeypatch.setattr(ref, "SITES", ("site",))
    row, receipt, run, proof = fixture_arms()
    arms = audit.arm_rows("site", row, receipt, run, proof, True)
    exposure = [
        dict(terminal=True, **x)
        for x in audit.parent_audit.exposure_rows("site", "fit", run["exposures"], run["original"])
    ]
    zero = [dict(terminal=True, certified=True, **x) for x in audit.parent_audit.zero_rows("site", run["control"])]
    tables = dict(
        sites=[dict(site="site", status="admitted")], attempts=[row], arms=arms, exposure=exposure, zero_fields=zero
    )
    teacher = dict(summary=dict(zero_controls=1, new_labels=5))
    summary = audit.summarize_tables(tables, teacher)
    assert summary["trajectory_arms"] == 6 and summary["zero_comparisons"] == 56
    assert summary["new_label_bytes"] == 65 and summary["maximum_closure"]["energy"] == 1e-12
    assert summary["concentration"]["1.1"]["actual_1968"] == 322.48 * 1.1
    assert arms[0]["build_cpu_s"] == 3.0 and arms[-1]["gpp_total"] == 6.0
    assert len(arms) == 6 and [x["arm"] for x in arms[1:]] == list(ref.ARMS)
    run["arms"][prior.arm_key(1.1, "base")]["exposure"] = "wrong"
    with pytest.raises(ValueError, match="schema and actual concentration"):
        audit.arm_rows("site", row, receipt, run, proof, True)


def test_failed_and_unattempted_arms_are_preserved():
    row, receipt, run, proof = fixture_arms()
    failed, missing = list(ref.LABELS[1:3])
    for key, arm in zip((failed, missing), ref.ARMS[:2], strict=True):
        del run["arms"][key], run["readbacks"][key], proof["arms"]["1.1"][arm], receipt["files"][key + ".npz"]
        del row["arms"]["1.1"][arm]
    receipt["failures"][failed] = dict(status="physical_failed", reason="synthetic check failed")
    receipt["unattempted"] = [missing]
    rows = audit.arm_rows("site", row, receipt, run, proof, True)
    assert rows[1]["status"] == "physical_failed" and rows[1]["reason"] == "synthetic check failed"
    assert rows[2]["status"] == "unattempted" and len(rows) == 6
    assert rows[-1]["status"] == "checked"


def test_readback_scope_and_archive_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(ref, "BASE", Path("coverage"))
    folder = ref.folder_of(tmp_path)
    evidence = audit.Inputs(tmp_path)
    meta = (
        "contract.json",
        "run.json",
        "complete.json",
        "verification/attempt-0001/run.json",
        "verification/attempt-0001/complete.json",
        "sites/site/attempt-0001/run.json",
        "workers/pilot/attempt-0001/run.json",
    )
    for item in meta:
        path = folder / item
        write(path, {})
        evidence.measured(path)
    raw = folder / "sites/site/attempt-0001/c110-base.npz"
    raw.write_bytes(b"label")
    evidence.payload(raw, audit.sha(raw), 5, teacher=True)
    assert evidence.files[evidence.path(raw)]["mode"] == "independent_B27_readback_sha256"
    evidence.unchanged()
    measure = dict(cpu_s=2.0, wall_s=3.0, peak_mib=12.0, private_mib=18.0)
    worker = dict(status="complete", bytes=2, **measure)
    teacher = dict(
        collection_costs=dict(cpu_s=2.0, worker_wall_s=3.0, peak_mib=12.0, private_mib=18.0, bytes=2),
        summary=dict(attempt_cpu_s=2.0, attempt_wall_s=3.0, bytes=7, unknown_cost_attempts=0),
        finalization=measure,
    )
    tables = dict(attempts=[worker], workers=[worker], verification=[worker])
    stages, costs, storage = audit.accounting(tmp_path, teacher, dict(teacher="t", verification="v"), tables, evidence)
    assert costs["cpu_s"] == 6 and costs["wall_s_sum"] == 9
    assert costs["cost_complete"] and sum(x["files"] for x in stages) == storage["total"]["files"] == 8
    assert storage["sites"] == dict(files=2, bytes=7)
    raw.write_bytes(b"longer")
    with pytest.raises(ValueError, match="size changed"):
        evidence.unchanged()


def test_verification_history_keeps_failed_and_complete_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(ref, "BASE", Path("coverage"))
    folder = ref.folder_of(tmp_path) / "verification"
    teacher = dict(sites={"site": {}}, source={"source": "sha"})
    proof = dict(teacher="teacher", contract="contract", parent={"teacher": "B23"})
    record = dict(
        teacher="teacher",
        contract="contract",
        parent=proof["parent"],
        source=teacher["source"],
        cpu_s=1.0,
        wall_s=2.0,
        peak_mib=3.0,
        private_mib=4.0,
        sites={"site": {}},
    )
    write(folder / "attempt-0001/run.json", record)
    write(folder / "attempt-0001/failure.json", dict(record, reason="synthetic failure"))
    proof["verification"] = write(folder / "attempt-0002/run.json", record)
    write(folder / "attempt-0002/complete.json", dict(run=proof["verification"], sites=1))
    rows, checked = audit.verification_rows(tmp_path, teacher, proof, audit.Inputs(tmp_path))
    assert checked == record
    assert [(x["status"], x["cpu_s"]) for x in rows] == [("failed", 1.0), ("complete", 1.0)]


def test_publish_seals_tsv_and_summary(tmp_path, monkeypatch):
    args = SimpleNamespace(root=tmp_path, output=tmp_path / audit.BASE, cpu=19)
    for key, value in audit.ENV.items():
        monkeypatch.setenv(key, value)
    proc = SimpleNamespace(cpu_affinity=lambda: [19])
    monkeypatch.setattr(audit, "runtime", lambda _: (proc, {"backend": "cpu", "x64": True}))
    monkeypatch.setattr(audit, "identity", lambda _: {"cpu": 19})
    monkeypatch.setattr(prior.trace.batch_parents, "check_runtime", lambda *_: None)
    monkeypatch.setattr(prior.trace, "inputs", lambda *_: None)
    monkeypatch.setattr(ref.old, "measurements", lambda *_: dict(cpu_s=1.0))
    evidence = audit.Inputs(tmp_path)
    proof = dict(
        selection="selection",
        teacher="teacher",
        verification="verified",
        parent={"teacher": "B23"},
        contract="contract",
    )
    summary = dict(trajectory_arms=6, costs={"cpu_s": 1.0}, storage={"files": 3})
    monkeypatch.setattr(
        audit,
        "collect",
        lambda *_: ({"summary": [{"metric": "trajectory_arms", "value": 6}]}, summary, evidence, proof),
    )
    record = audit.run(args)
    path = args.output / "BRIDGE_COVERAGE_TEACHER_SUMMARY.tsv"
    assert path.read_text().splitlines() == ["metric\tvalue", "trajectory_arms\t6"]
    assert record["files"]["summary"]["sha"] == audit.sha(path)
    from research.monthly_coarse_graining.compact_audit import read_json

    assert read_json(args.output / "complete.json") == dict(run=audit.sha(args.output / "run.json"), tables=1)
    with pytest.raises(ValueError, match="scope"):
        audit.run(args)
