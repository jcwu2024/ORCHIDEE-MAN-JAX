from pathlib import Path
from types import SimpleNamespace

import pytest

from research import monthly_coarse_graining as research
from research.monthly_coarse_graining import scale_base_weak as study


def sample(task="expanded", mode="short"):
    steps, epochs = study.TASKS[task, mode]
    years = {str(i): 24 if mode == "extended" and i < 8 else 6 for i in range(58)}
    roster = {"group": "train", "rows": [dict(site=site, status="admitted") for site in years]}
    train = dict(group="train", prefix=8, rows=roster["rows"][:7] + [dict(site="failed", status="failed")])
    meta = dict(
        task=task,
        mode=mode,
        completed=steps,
        epochs=epochs,
        days=max(years.values()) * 365,
        physics="tree",
        roster=roster,
        arms=list(study.weak.FIT_ARMS),
        starting={"step": 2900 if task == "expanded" else 1460},
        network={"seed": 17, "width": 24, "memory": 48},
        source={"fit": "digest"},
        contract=dict(years=years, total_years=sum(years.values()) * 5 * epochs, schedule="schedule"),
    )
    return meta, train


@pytest.mark.parametrize(
    ("task", "mode", "total"),
    [("expanded", "short", 17400), ("expanded", "extended", 24600), ("matched", "short", 8700)],
)
def test_actual_training_roster_and_epochs(task, mode, total):
    meta, train = sample(task, mode)
    proof = study.training_proof(meta, train)
    assert proof["total_years"] == total
    assert proof["roster"] == meta["roster"] and len(proof["roster"]["rows"]) == 58
    assert study.candidate_name(proof) == task + "_" + mode
    train["rows"][0] = dict(site="outside", status="admitted")
    with pytest.raises(ValueError, match="original seven"):
        study.training_proof(meta, train)


def test_fit_proof_uses_actual_training_roster_without_original_prefix_requirement(monkeypatch):
    meta, train = sample("expanded", "extended")
    root, fit = Path("root"), Path("fit")
    seen = []

    def verify_fit(given_root, given_fit):
        assert (given_root, given_fit) == (root, fit)
        seen.append("verify_fit")
        return meta

    def provenance(folder, step, roster):
        assert folder == fit and step == 1450 and roster == meta["roster"]
        seen.append("provenance")
        return dict(step=step, weights="weights")

    monkeypatch.setattr(research, "scale_base_fit", SimpleNamespace(verify_fit=verify_fit), raising=False)
    monkeypatch.setattr(study.shared_assess, "provenance", provenance)
    proof, strict, signed = study.fit_proof(root, fit, train, "tree")
    assert seen == ["verify_fit", "provenance"]
    assert len(proof["site_years"]) == 58
    assert strict["backend"] == "rooted" and signed["backend"] == "signed_rooted"
    assert strict["fit"] == signed["fit"]


def test_readback_scope_and_training_verified_before_numeric_archives(monkeypatch):
    meta, train = sample()
    proof = study.training_proof(meta, train)
    strict, signed = dict(backend="rooted"), dict(backend="signed_rooted")
    entries = [(dict(status="admitted", role="train"), row) for row in train["rows"][:7]]
    entries.append((dict(status="upstream_failed", reason="physical failure"), train["rows"][-1]))
    sites = {
        row["site"]: dict(
            role="train", status="physically_admitted", arms=dict.fromkeys(study.independent_response.ARM_NAMES)
        )
        for row in train["rows"][:7]
    }
    sites["failed"] = dict(status="upstream_failed", reason="physical failure", prior=train["rows"][-1])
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
        inputs={"proof": "original"},
        sites=sites,
        summary={"audited": True},
    )
    read = []

    def numeric_readback(folder, actual):
        read.append(folder)
        assert actual == record
        return {"physical": "same"}

    monkeypatch.setattr(study, "scripts", lambda sources: {"source": "same"})
    monkeypatch.setattr(study, "inputs", lambda root: (None, None, train, entries, record["inputs"]))
    monkeypatch.setattr(study, "fit_proof", lambda root, fit, evaluation, physics: (proof, strict, signed))
    monkeypatch.setattr(study.weak, "complete_report", lambda folder: (record, "digest"))
    monkeypatch.setattr(study.weak, "execution_summary", lambda rows: {"audited": True})
    monkeypatch.setattr(study.comparison, "readback", numeric_readback)
    assert study.readback("root", "folder") == (record, "digest", {"physical": "same"})
    sites["outside"] = sites["0"]
    with pytest.raises(ValueError, match="weak site roster"):
        study.readback("root", "folder")
    assert read == [Path("folder")]
