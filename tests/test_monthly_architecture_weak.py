from pathlib import Path
from types import SimpleNamespace

import pytest

from research import monthly_coarse_graining as research
from research.monthly_coarse_graining import architecture_weak as study


def sample(variant, task, mode):
    n = 29 if task == "core29" else 58
    epochs = 5 if task == "matched" else 10
    steps = 1450 if task == "expanded" else 730
    years = {str(i): 24 if i < 8 and mode == "extended" else 6 for i in range(n)}
    rows = [dict(site=site, status="admitted") for site in years]
    failed = dict(site="failed", status="failed")
    if task == "core29":
        training_rows = rows + [failed, dict(site="f2", status="failed"), dict(site="f3", status="failed")]
    else:
        training_rows = rows
    train = dict(group="train", prefix=8, rows=rows[:7] + [failed])
    return dict(
        variant=variant,
        task=task,
        mode=mode,
        completed=steps,
        epochs=epochs,
        days=max(years.values()) * 365,
        physics="tree",
        roster=dict(group="train", rows=training_rows),
        arms=list(study.weak.FIT_ARMS),
        network=study.architecture_predict.config(variant),
        parameters=study.architecture_predict.COUNTS[variant],
        starting={"step": 1460},
        source={"source": "fit"},
        contract=dict(years=years, total_years=sum(years.values()) * 5 * epochs, schedule="schedule"),
    ), train


@pytest.mark.parametrize("variant", study.VARIANTS)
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
def test_proof_retains_full_cohort_and_architecture(variant, task, mode, total, size):
    meta, train = sample(variant, task, mode)
    proof = study.training_proof(meta, train)
    assert proof["roster"] == meta["roster"] and len(proof["roster"]["rows"]) == size
    assert proof["network"] == meta["network"] and proof["network_parameters"] == meta["parameters"]
    assert proof["total_years"] == total
    assert study.candidate_name(proof) == f"{variant}_{task}_{mode}"


def test_control_and_wrong_architecture_rejected_before_prediction():
    meta, train = sample("control", "core29", "short")
    with pytest.raises(ValueError, match="only attention and timescale"):
        study.training_proof(meta, train)
    meta, train = sample("attention", "expanded", "short")
    meta["parameters"] = 34512
    with pytest.raises(ValueError, match="architecture network identity"):
        study.training_proof(meta, train)


def test_fit_proof_uses_architecture_verifier_and_predictor_fingerprints(monkeypatch):
    meta, train = sample("timescale", "core29", "extended")
    root, fit = Path("root"), Path("fit")
    seen = []

    def verify_fit(actual_root, actual_fit, *, pre):
        assert (actual_root, actual_fit, pre) == (root, fit, False)
        seen.append("verified")
        return meta

    def provenance(actual_fit, step, roster):
        assert actual_fit == fit and step == 730 and roster == meta["roster"]
        seen.append("checkpoint")
        return dict(step=step, network=meta["network"], weights="verified")

    monkeypatch.setattr(research, "architecture_fit", SimpleNamespace(verify_fit=verify_fit), raising=False)
    monkeypatch.setattr(study.shared_assess, "provenance", provenance)
    proof, strict, signed = study.fit_proof(root, fit, train, "tree")
    assert seen == ["verified", "checkpoint"]
    assert proof["variant"] == "timescale"
    assert strict["backend"] == "architecture_strict" and signed["backend"] == "architecture_signed"
    assert strict["source"] == signed["source"] == study.scripts(study.architecture_predict.SOURCES)
    assert strict["fit"] == signed["fit"]
    assert set(study.architecture_predict.SOURCES) <= set(study.SOURCES)


def test_readback_checks_scope_and_variant_before_numeric_archives(monkeypatch):
    meta, train = sample("attention", "expanded", "short")
    proof = study.training_proof(meta, train)
    strict, signed = {"backend": "architecture_strict"}, {"backend": "architecture_signed"}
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
        name="attention_expanded_short",
        task="expanded",
        mode="short",
        variant="attention",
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
    record["variant"] = "control"
    with pytest.raises(ValueError, match="architecture weak model identity"):
        study.readback("root", "folder")
    assert called == [Path("folder")]
