from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_enrich_process as p
from research.monthly_coarse_graining import bridge_enrich_process_summary as s

SHA = "a" * 64


def roster():
    fit = [f"fit-{i}" for i in range(38)]
    long = [p.trace.REFERENCE, *(f"long-{i}" for i in range(7))]
    short = [f"short-{i}" for i in range(12)]
    diagnostic = long + short
    sites = fit + diagnostic
    groups = dict(fit=fit, diagnostic=diagnostic, long=long, short=short, sites=sites)
    data = SimpleNamespace(rows={site: {} for site in sites}, extended=long, evidence={"source": SHA})
    return sites, groups, data


def fit_fixture():
    _, groups, data = roster()
    ident = {"runtime": "fixture"}
    start = dict(network={"seed": 43}, report=p.trace.REPORTS["extended", 43])
    original = dict(
        seed=43,
        updates=232,
        total_years=9840,
        coefficients=[1, 1],
        years={k: 24 if k in data.extended else 6 for k in data.rows},
        normalization_years=6,
        epochs=4,
        batch=5,
        rate=0.0001,
        inputs={},
        catalog={},
        schedule=SHA,
        protocol=p.pair.PLAN_SHA,
        control_report=SHA,
    )
    joint = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        runtime=ident,
        physics=p.trace.replay.PHYSICS,
        network=start["network"],
        parameters=p.PARAMETERS,
        arms=list(p.read.ARMS),
        roster={},
        starting=start,
        initial={},
        rate=0.0001,
        epochs=4,
        batch=5,
        control=False,
        completed=232,
        contract=original,
    )
    enrich = deepcopy(joint)
    enrich["rotation"] = "enrich"
    enrich["contract"].update(
        rotation="enrich",
        protocol=p.PLAN_SHA,
        joint_protocol=original["protocol"],
        joint_control=original["control_report"],
        original_schedule=SHA,
        selection=SHA,
        teacher=SHA,
        verification=SHA,
        joint=SHA,
        exposure=SHA,
        rotated_sites=groups["fit"][:-1],
    )
    return enrich, joint, ident, data, start


def test_fit_preserves_budget_ordinary_schedule_and_b10_control():
    enrich, joint, ident, data, start = fit_fixture()
    proof = p.check_fit(enrich, joint, 43, ident, data, start)
    assert proof["rotated_sites"] == enrich["contract"]["rotated_sites"]
    enrich["contract"]["schedule"] = "b" * 64
    with pytest.raises(ValueError, match="fixed ordinary schedule"):
        p.check_fit(enrich, joint, 43, ident, data, start)
    enrich["contract"]["schedule"] = SHA
    enrich["contract"]["joint_control"] = "b" * 64
    with pytest.raises(ValueError, match="fixed ordinary schedule"):
        p.check_fit(enrich, joint, 43, ident, data, start)


def test_teacher_keeps_failed_fit_slot_and_original_order():
    sites, groups, data = roster()
    records = {site: dict(status="admitted") for site in sites}
    failed = groups["fit"][2]
    records[failed]["status"] = "scientific_failed"
    chosen = [site for site in groups["fit"] if site != failed]
    p.check_teacher_roster(groups, records, dict(rotated_sites=chosen), data)
    with pytest.raises(ValueError, match="actual fit-site enrichment order"):
        p.check_teacher_roster(groups, records, dict(rotated_sites=chosen[::-1]), data)
    assert p.site_trace is p.direction.site_trace


def test_pairing_requires_same_seed_weights_and_station_roster():
    sites, groups, data = roster()
    ck, ref = {"checkpoint": "enrich"}, {"checkpoint": "joint"}
    proof, ident = {"joint": SHA}, {"runtime": "fixture"}
    joint = dict(checkpoint=ref, control=SHA, runtime=ident, selection=data.evidence, sites=sites)
    enrich = dict(joint, checkpoint=ck, joint_checkpoint=ref, rotation=proof, groups=groups)
    s.check_pairing(enrich, joint, ck, ref, proof, groups, ident, data, sites, SHA)
    with pytest.raises(ValueError, match="ordinary B10 process pairing"):
        s.check_pairing(
            dict(enrich, joint_checkpoint={"checkpoint": "other"}),
            joint,
            ck,
            ref,
            proof,
            groups,
            ident,
            data,
            sites,
            SHA,
        )
    with pytest.raises(ValueError, match="ordinary B10 process pairing"):
        s.check_pairing(dict(enrich, sites=sites[::-1]), joint, ck, ref, proof, groups, ident, data, sites, SHA)


def test_same_seed_pairs_and_both_seed_intersection_keep_group_membership():
    sites, groups, _ = roster()
    scores = {
        (m, seed, site): dict(h_mae=1.0 if m == "enrich" else 2.0) for m, seed, site in product(s.MODES, p.SEEDS, sites)
    }
    del scores["enrich", 71, p.trace.REFERENCE]
    means, pairs = s.comparisons(scores, sites, ("h_mae",), groups)
    all58 = next(r for r in pairs if r["cohort"] == "all58" and r["seed"] == "both")
    assert all58["n"] == 57 and all58["missing"] == p.trace.REFERENCE and all58["lower"] == 57
    first = next(r for r in pairs if r["cohort"] == "all58" and r["seed"] == 43)
    assert first["n"] == 58
    diagnostic = next(r for r in pairs if r["cohort"] == "diagnostic20" and r["seed"] == 71)
    assert diagnostic["n"] == 19 and diagnostic["expected"] == 20
    fit = next(r for r in means if r["cohort"] == "fit38" and r["seed"] == "both" and r["mode"] == "enrich")
    assert fit["n"] == 38


def test_summary_retains_reference_failure_and_every_planned_attempt(monkeypatch):
    sites, groups, _ = roster()
    failure = ("enrich", 71, p.trace.REFERENCE, "vc90")
    seen = {
        (m, seed): {
            (site, a): "failed" if (m, seed, site, a) == failure else "ok" for site in sites for a in p.read.ARMS
        }
        for m, seed in product(s.MODES, p.SEEDS)
    }
    scores = {("joint", 43, p.trace.REFERENCE): dict.fromkeys(s.PRIMARY, 1.0)}
    monkeypatch.setattr(s.b10, "process_fields", lambda tables: ({}, {}, scores))
    tables = {"failures": {failure: dict(reason="signed threshold")}}
    result, common, pooled = s.summarize(tables, sites, seen, groups, groups["fit"][:-1])
    assert len(result["ATTEMPTS"]) == 2 * 2 * 58 * 5 and not pooled and common == {"43": [], "71": []}
    item = next(row for row in result["ATTEMPTS"] if tuple(row[k] for k in ("mode", "seed", "site", "arm")) == failure)
    assert item["status"] == "failed" and item["reason"] == "signed threshold" and item["co2_group"] == "long8"


def test_seal_accepts_recorded_failure_and_rejects_changed_tsv(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "source_files", lambda: ("bridge_enrich_process",))
    sites, groups, _ = roster()
    ck = dict(step=p.UPDATES, report=SHA, start=dict(report=p.trace.REPORTS["extended", 43]))
    files = {}
    for name in p.TABLES:
        path = tmp_path / (name + ".tsv")
        path.write_text("synthetic", encoding="utf8")
        files[name] = dict(sha=p.sha(path), count=289 if name == "supply" else 1 if name == "failures" else 0)
    record = dict(
        mode="enrich",
        seed=43,
        protocol=p.PLAN_SHA,
        source=p.scripts(p.source_files()),
        physics=p.trace.replay.PHYSICS,
        environment=p.ENV,
        checkpoint=ck,
        joint_checkpoint=ck,
        rotation=dict(joint=SHA),
        groups=groups,
        sites=sites,
        receipts=dict.fromkeys(sites, SHA),
        files=files,
    )
    p.write(tmp_path / "run.json", record)
    p.write(
        tmp_path / "complete.json",
        dict(run=p.sha(tmp_path / "run.json"), sites=58, attempts=290, successes=289, failures=1),
    )
    actual, digest = p.sealed(tmp_path, 43)
    assert actual["files"]["failures"]["count"] == 1 and digest == p.sha(tmp_path / "run.json")
    (tmp_path / "supply.tsv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="unchanged B23 process TSV"):
        p.sealed(tmp_path, 43)
