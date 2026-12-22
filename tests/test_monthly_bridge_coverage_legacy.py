"""Synthetic B23 sealed adapters and separate B25 guard."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_coverage_legacy as bridge
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def test_fixed_pair_and_b25_future_protection(tmp_path):
    assert bridge.location(tmp_path, "decision") == tmp_path / bridge.registry.BASE / "enrich/decision/high8"
    assert bridge.location(tmp_path, "water") == tmp_path / bridge.registry.BASE / "enrich/water/high8"
    with pytest.raises(ValueError):
        bridge.location(tmp_path, "transfer")
    gates = [
        dict(seed=seed, backend=backend, development_eligible=True)
        for seed in bridge.SEEDS
        for backend in bridge.decision.BACKENDS
    ]
    choices = [
        dict(
            seed=g["seed"],
            backend=g["backend"],
            band="all7",
            method="own",
            truth=truth,
            planned=n,
            common=n,
            before_future_worse=1,
            after_future_worse=1,
        )
        for g in gates
        for truth, n in (("base", 7), ("changed", 14))
    ]
    original = deepcopy(gates)
    protected = bridge.b25_development(gates, choices)
    assert all(r["b25_development_eligible"] for r in protected)
    choices[-1]["after_future_worse"] = 2
    choices[0]["common"] -= 1
    result = bridge.b25_development(gates, choices)
    assert not result[0]["future_protection_eligible"]
    assert not result[-1]["b25_development_eligible"]
    assert result[-1]["changed_after_future_worse"] == 2
    assert gates == original


def test_legacy_decision_reopens_original_forecast_and_not_trial_output(tmp_path, monkeypatch):
    seed = 43
    fit = tmp_path / "fit"
    folder = bridge.old_assess.forecast_path(tmp_path, seed, "long")
    fit.mkdir()
    folder.mkdir(parents=True)
    write(fit / "run.json", {"source": "old"})
    write(fit / "complete.json", {"run": sha(fit / "run.json")})
    ck = dict(report=sha(fit / "run.json"), weights="ck")
    rotation = {"selection": "teacher", "rotated_sites": ["s"]}
    years = {"s": 6}
    meta = {"contract": {"years": years}}
    write(
        folder / "run.json",
        dict(
            objective="enrich",
            seed=seed,
            kind="long",
            fit=ck,
            training_windows=years,
            rotation=rotation,
        ),
    )
    digest = sha(folder / "run.json")
    write(folder / "complete.json", {"run": digest})
    proof = {"report": ck["report"]}
    evidence = dict(
        fit=ck,
        rotation=rotation,
        training_windows=years,
        proof={str(fit): ck["report"], str(folder): digest},
        successful={"long": 1, "validation": 2},
    )
    monkeypatch.setattr(bridge.registry, "accepted", lambda *args: (fit, meta, {"s"}, ck, proof))
    monkeypatch.setattr(bridge.old_assess, "rotation_proof", lambda m: rotation)
    monkeypatch.setattr(bridge.old_readback, "load_summary", lambda *args: ({"annual": []}, deepcopy(evidence)))

    def annual(path, record, actual):
        assert path == folder and actual == digest and record["objective"] == "enrich"
        return {"annual_periods": [{"synthetic": True}]}

    monkeypatch.setattr(bridge.decision.trial, "annual_tables", annual)
    monkeypatch.setattr(bridge.decision.trial, "check_tables", lambda *args: None)
    data, loaded = bridge.old_decision(tmp_path, seed, {})
    assert data["annual_periods"] == [{"synthetic": True}]
    assert loaded["trial_proof"] == proof and loaded["fit_path"] == str(fit.resolve())
    assert loaded["seals"][str(folder)] == sha(folder / "complete.json")
    monkeypatch.setattr(bridge.old_assess, "rotation_proof", lambda m: {"changed": True})
    with pytest.raises(ValueError, match="original assessment"):
        bridge.old_decision(tmp_path, seed, {})


def report_fixture(tmp_path, data, sites):
    folder = tmp_path / bridge.old_process.BASE / "process" / "report"
    folder.mkdir(parents=True)
    rows = [
        dict(mode=m, seed=i, site=s, cohort="fixture")
        for m in bridge.old_report.MODES
        for i in bridge.SEEDS
        for s in sites
    ]
    arms = [dict(**r, arm=a) for r in rows for a in bridge.water.audit.ARMS]
    readbacks = [dict(mode=m, seed=i) for m in bridge.old_report.MODES for i in bridge.SEEDS]
    tables = dict(
        SITES=rows,
        ATTEMPTS=arms,
        READBACK=readbacks,
        COST=readbacks,
        **{
            k: [{"fixture": 1}]
            for k in ("MEANS", "PAIRS", "SITE_PAIRS", "FAILURES", "ARM_LEVELS", "ARM_RESPONSE", "LEVELS", "RESPONSE")
        },
    )
    proofs = {
        k: bridge.water.audit.save(folder / ("BRIDGE_ENRICH_PROCESS_" + k + ".tsv"), v) for k, v in tables.items()
    }
    record = dict(
        protocol=bridge.old_process.PLAN_SHA,
        source=bridge.scripts(bridge.old_report.source_files()),
        runtime={"cpu": True},
        environment=bridge.old_report.ENV,
        selection=data.evidence,
        files=proofs,
        rotation={str(i): {} for i in bridge.SEEDS},
        groups={},
        cpu_s=1.0,
        wall_s=2.0,
        peak_mib=3.0,
        peak_private_mib=4.0,
    )
    write(folder / "run.json", record)
    write(folder / "complete.json", {"run": sha(folder / "run.json")})
    return folder


def test_old_process_report_checks_seals_and_full_arm_grid(tmp_path):
    data = SimpleNamespace(evidence={"original": "physical"})
    sites = [f"s{i}" for i in range(58)]
    folder = report_fixture(tmp_path, data, sites)
    original, scores, arms, proof = bridge.old_water_report(tmp_path, {"cpu": True}, data, sites)
    assert proof["run"] == sha(folder / "run.json") and proof["cpu_s"] == original["cpu_s"]
    assert len(scores) == 232 and len(arms) == 1160
    with pytest.raises(ValueError, match="full independent"):
        bridge.old_water_report(tmp_path, {"cpu": True}, data, sites[:-1])
    path = folder / "BRIDGE_ENRICH_PROCESS_COST.tsv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="summary changed"):
        bridge.old_water_report(tmp_path, {"cpu": True}, data, sites)


def test_only_legacy_cohort_labels_are_removed_from_site_schema():
    site = "s"
    report = dict(
        rotation={"43": {"rotated_sites": [site]}},
        groups={"fit": [site], "long": []},
        common_seed={"43": [site]},
        common_all_modes_both_seeds=[],
    )
    row = dict(
        mode="enrich",
        seed="43",
        site=site,
        cohort="other50",
        complete="False",
        h_mae="",
        co2_group="fit38",
        enriched="True",
        paired_seed="True",
        paired_both="False",
    )
    normalized = bridge.strip_old_site(row, report, 43, site)
    assert normalized == {
        "mode": "enrich",
        "seed": "43",
        "site": site,
        "cohort": "other50",
        "complete": "False",
        "h_mae": "",
    }
    assert row["enriched"] == "True"
    with pytest.raises(ValueError, match="paired site flags"):
        bridge.strip_old_site(row | {"paired_both": "True"}, report, 43, site)


def test_old_water_model_binds_joint_receipts_and_strips_labels(tmp_path, monkeypatch):
    seed, site = 43, "s"
    root = tmp_path
    folder = root / bridge.old_process.BASE / "process" / str(seed)
    joint_folder = root / bridge.old_process.pair.BASE / "process/joint" / str(seed)
    for p in (folder, joint_folder):
        p.mkdir(parents=True)
        write(p / "complete.json", {"run": "digest"})
    ck, joint_ck = {"report": "enrich"}, {"report": "joint"}
    rotation, groups = {"rotated_sites": [site]}, {"fit": [site], "long": []}
    full = ck | {"folder": "enrich"}
    report = dict(
        evidence={"enrich/43": "e", "joint/43": "j"},
        checkpoints={"enrich/43": full, "joint/43": joint_ck},
        rotation={"43": rotation},
        groups=groups,
        common_seed={"43": [site]},
        common_all_modes_both_seeds=[site],
    )
    rows = {
        ("enrich", seed, site): dict(
            co2_group="fit38", enriched="True", paired_seed="True", paired_both="True", h_mae="1"
        )
    }
    arms = {("enrich", seed, site, a): dict(co2_group="fit38", enriched="True") for a in bridge.water.audit.ARMS}
    source = dict(run="report", files={"SITES": {}, "ATTEMPTS": {}})
    ident, data = {}, SimpleNamespace()
    monkeypatch.setattr(bridge.old_process, "sealed", lambda *args: ({"mode": "enrich"}, "e"))
    monkeypatch.setattr(bridge.old_process.pair, "sealed", lambda *args: ({"mode": "joint"}, "j"))
    monkeypatch.setattr(bridge.water.process, "accepted_model", lambda *args: (root / "fit", {}, ck, {}))
    monkeypatch.setattr(bridge.old_process, "fit_evidence", lambda *args: (full, joint_ck, rotation, groups))
    monkeypatch.setattr(bridge.old_process.pair.b5, "control_receipt", lambda *args: "control")
    calls = []
    monkeypatch.setattr(bridge.old_report, "check_pairing", lambda *args: calls.append(args))
    result = bridge.old_water_model(root, seed, ident, data, [site], (report, rows, arms, source))
    assert result[3][site] == {"h_mae": "1"} and result[-1]["joint_process"]["run"] == "j"
    assert result[-1]["rotation"] == rotation and len(calls) == 1
    report["evidence"]["joint/43"] = "changed"
    with pytest.raises(ValueError, match="original signed processes"):
        bridge.old_water_model(root, seed, ident, data, [site], (report, rows, arms, source))


def test_stripped_b23_scores_match_current_water_metric_schema():
    site, seed = "synthetic", 43
    report = dict(
        rotation={"43": {"rotated_sites": [site]}},
        groups={"fit": [site], "long": []},
        common_seed={"43": [site]},
        common_all_modes_both_seeds=[site],
    )
    metrics = dict.fromkeys((*bridge.water.process.REQUIRED_SCORES, *bridge.water.PHYSICAL), "2")
    old = dict(
        mode="enrich",
        seed="43",
        site=site,
        cohort=bridge.water.audit.cohort(site),
        complete="True",
        co2_group="fit38",
        enriched="True",
        paired_seed="True",
        paired_both="True",
        **metrics,
    )
    new = dict(
        mode="high8",
        seed="43",
        site=site,
        cohort=bridge.water.audit.cohort(site),
        complete="True",
        training_years="6",
        **metrics,
        h_zero_response_mae="2",
        h_response_minus_zero="0",
    )
    a = bridge.water.parse_site(bridge.strip_old_site(old, report, seed, site), "enrich", "enrich", seed, site, 6)
    b = bridge.water.parse_site(new, "high8", "high8", seed, site, 6)
    assert set(a) == set(b)
    assert a[bridge.water.ZERO] == b[bridge.water.ZERO] == 2.0
    assert a[bridge.water.ZERO_DELTA] == b[bridge.water.ZERO_DELTA] == 0.0
