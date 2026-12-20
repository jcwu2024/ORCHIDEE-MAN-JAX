from pathlib import Path
from types import SimpleNamespace

import pytest

from research import monthly_coarse_graining as research
from research.monthly_coarse_graining import capacity_weak as study


def sample(task, mode):
    n = 29 if task == "core29" else 58
    epochs = 5 if task == "matched" else 10
    steps = 1450 if task == "expanded" else 730
    years = {str(i): 24 if i < 8 and mode == "extended" else 6 for i in range(n)}
    rows = [dict(site=site, status="admitted") for site in years]
    failed = dict(site="failed", status="failed")
    roster = dict(
        group="train",
        rows=rows + [failed, dict(site="f2", status="failed"), dict(site="f3", status="failed")]
        if task == "core29"
        else rows,
    )
    train = dict(group="train", prefix=8, rows=rows[:7] + [failed])
    return dict(
        task=task,
        mode=mode,
        completed=steps,
        epochs=epochs,
        days=max(years.values()) * 365,
        physics="tree",
        roster=roster,
        arms=list(study.weak.FIT_ARMS),
        network=dict(study.CONFIG),
        parameters=75504,
        starting={"step": 1460},
        source={"source": "fit"},
        contract=dict(years=years, total_years=sum(years.values()) * 5 * epochs, schedule="schedule"),
    ), train


@pytest.mark.parametrize(
    ("task", "mode", "total", "size"),
    [
        ("core29", "short", 8700, 32),
        ("core29", "extended", 15900, 32),
        ("expanded", "short", 17400, 58),
        ("expanded", "extended", 24600, 58),
        ("matched", "short", 8700, 58),
    ],
)
def test_training_proof_keeps_full_training_cohort_and_96_memory(task, mode, total, size):
    meta, train = sample(task, mode)
    proof = study.training_proof(meta, train)
    assert proof["roster"] == meta["roster"] and len(proof["roster"]["rows"]) == size
    assert proof["network_parameters"] == 75504 and proof["network"] == study.CONFIG
    assert proof["total_years"] == total
    meta["network"]["memory"] = 48
    with pytest.raises(ValueError, match="96-memory architecture"):
        study.training_proof(meta, train)


def test_core_diagnostic_membership_and_inherited_failure():
    meta, train = sample("core29", "short")
    train["rows"][0] = dict(site="outside", status="admitted")
    with pytest.raises(ValueError, match="diagnostic membership"):
        study.training_proof(meta, train)


def test_verifier_and_provenance_use_capacity_fit_and_full_roster(monkeypatch):
    meta, train = sample("core29", "extended")
    root, fit = Path("root"), Path("fit")
    seen = []

    def verify_fit(actual_root, actual_fit):
        assert (actual_root, actual_fit) == (root, fit)
        seen.append("verified")
        return meta

    def provenance(actual_fit, step, roster):
        assert actual_fit == fit and step == 730 and roster == meta["roster"]
        seen.append("checkpoint")
        return dict(step=step, network=meta["network"], weights="verified")

    monkeypatch.setattr(research, "capacity_fit", SimpleNamespace(verify_fit=verify_fit), raising=False)
    monkeypatch.setattr(study.shared_assess, "provenance", provenance)
    proof, strict, signed = study.fit_proof(root, fit, train, "tree")
    assert seen == ["verified", "checkpoint"]
    assert proof["network"]["memory"] == strict["fit"]["network"]["memory"] == 96
    assert strict["backend"] == "rooted" and signed["backend"] == "signed_rooted"


def test_readback_checks_scope_and_capacity_identity_before_archives(monkeypatch):
    meta, train = sample("expanded", "short")
    proof = study.training_proof(meta, train)
    strict, signed = {"backend": "rooted"}, {"backend": "signed_rooted"}
    entries = [(dict(status="admitted", role="train"), row) for row in train["rows"][:7]]
    entries.append((dict(status="upstream_failed", reason="physical failure"), train["rows"][-1]))
    sites = {
        row["site"]: dict(
            role="train", status="physically_admitted", arms=dict.fromkeys(study.independent_response.ARM_NAMES)
        )
        for row in train["rows"][:7]
    }
    sites["failed"] = dict(status="upstream_failed", reason="physical failure", prior=train["rows"][-1])
    monkeypatch.setattr(study, "PLAN", study.weak.PLAN)
    record = dict(
        format=1,
        source={"source": "same"},
        plan=study.sha(study.PLAN.read_bytes()),
        weak_plan=study.sha(study.weak.PLAN.read_bytes()),
        name="expanded_short",
        task="expanded",
        mode="short",
        training=proof,
        fit_path="fit",
        physics="tree",
        candidate=strict,
        signed_candidate=signed,
        parameters=list(study.PARAMS),
        channels=list(study.OBS),
        arms=list(study.independent_response.ARM_NAMES),
        roster=train,
        inputs={"proof": "frozen"},
        sites=sites,
        summary={"audited": True},
    )
    called = []

    def numeric_readback(folder, actual):
        assert actual == record
        called.append(folder)
        return {"physical": "same"}

    monkeypatch.setattr(study, "scripts", lambda source: {"source": "same"})
    monkeypatch.setattr(study.scale_base_weak, "inputs", lambda root: (None, None, train, entries, record["inputs"]))
    monkeypatch.setattr(study, "fit_proof", lambda *args: (proof, strict, signed))
    monkeypatch.setattr(study.weak, "complete_report", lambda folder: (record, "digest"))
    monkeypatch.setattr(study.weak, "execution_summary", lambda rows: {"audited": True})
    monkeypatch.setattr(study.comparison, "readback", numeric_readback)
    assert study.readback("root", "folder") == (record, "digest", {"physical": "same"})
    record["training"] = dict(proof, network_parameters=34512)
    with pytest.raises(ValueError, match="capacity weak model identity"):
        study.readback("root", "folder")
    assert called == [Path("folder")]
