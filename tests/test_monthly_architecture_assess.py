from pathlib import Path
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import architecture_assess as assess


def metadata(variant="attention", task="10A", mode="short"):
    n = assess.capacity.COUNTS[task]
    sites = [*assess.long.MAIN, *(f"mock{i}" for i in range(n - len(assess.long.MAIN)))]
    rows = [dict(site=s, status="admitted") for s in sites]
    if task == "core29":
        rows.extend(dict(site=f"failed{i}", status="excluded") for i in range(3))
    return dict(
        variant=variant,
        task=task,
        mode=mode,
        roster=dict(group="train", rows=rows),
        network=assess.predict.config(variant),
        parameters=assess.predict.COUNTS[variant],
        completed=assess.capacity.STEPS[task],
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        contract=dict(
            years={s: 24 if mode == "extended" and s in assess.long.MAIN else 6 for s in sites},
            protocol=assess.predict.PROTOCOL,
        ),
        checkpoints={str(assess.capacity.STEPS[task]): dict(file="final.npz")},
    )


def test_registered_attention_timescale_scopes_and_control_rejected():
    for variant in assess.VARIANTS:
        for task, mode, kind in (
            ("10A", "short", "validation"),
            ("10B", "short", "validation"),
            ("core29", "extended", "long"),
            ("expanded", "short", "long"),
            ("matched", "short", "long"),
        ):
            meta = metadata(variant, task, mode)
            assert len(assess.training_sites(meta, kind)) == assess.capacity.COUNTS[task]
    with pytest.raises(ValueError, match="development variants only"):
        assess.training_sites(metadata("control"), "validation")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(metadata("attention", "10A"), "long")
    wrong = metadata("attention", "expanded")
    wrong["parameters"] = 34512
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(wrong, "validation")
    wrong = metadata("timescale", "core29", "extended")
    wrong["contract"]["years"][assess.long.MAIN[0]] = 6
    with pytest.raises(ValueError, match="training years"):
        assess.training_sites(wrong, "long")
    wrong = metadata("timescale", "core29")
    wrong["roster"]["rows"].pop()
    with pytest.raises(ValueError, match="training roster"):
        assess.training_sites(wrong, "validation")


def test_architecture_fingerprints_use_explicit_backend_and_source(monkeypatch):
    ck = {"network": assess.predict.config("timescale"), "weights": "new", "step": 730}
    source = {"architecture_predict": "fixed"}
    monkeypatch.setattr(assess, "scripts", lambda names: source if names == assess.predict.SOURCES else {})
    result = assess.fingerprints(ck, "physical")
    assert result["candidate"] == assess.shared_assess.fingerprint("architecture_strict", ck, "physical", source)
    assert result["signed_candidate"] == assess.shared_assess.fingerprint("architecture_signed", ck, "physical", source)


def synthetic_receipt(monkeypatch, kind):
    root, folder = Path("fixedroot"), Path("evaluation")
    meta = metadata("attention", "10A" if kind == "validation" else "expanded")
    active = assess.training_sites(meta, kind)
    ck = dict(network=meta["network"], step=meta["completed"], weights="weights", report="fit")
    ident = {"backend": "cpu", "x64": True}
    roster = {"group": "validation", "rows": [{"site": "mockdev"}]}
    original = {"group": "train", "rows": [{"site": "original"}]}
    source, protocol = {"architecture_fit": "fixed", "architecture_assess": "fixed"}, "plan"
    candidate = {
        "candidate": {"backend": "architecture_strict", "fit": ck},
        "signed_candidate": {"backend": "architecture_signed", "fit": ck},
    }
    record = dict(
        format=1,
        status="complete",
        kind=kind,
        variant=meta["variant"],
        task=meta["task"],
        mode=meta["mode"],
        network=meta["network"],
        parameters=meta["parameters"],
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
    complete = assess.capacity.seal(record, digest)
    checks = []
    monkeypatch.setattr(assess, "verified_fit", lambda *a: (meta, active, ck))
    monkeypatch.setattr(assess, "scripts", lambda *a: source)
    monkeypatch.setattr(assess, "protocol_digest", lambda: protocol)
    monkeypatch.setattr(assess, "fingerprints", lambda *a: candidate)
    monkeypatch.setattr(assess.capacity, "original_roster", lambda *a: original if kind == "long" else None)
    monkeypatch.setattr(assess.weak_directions, "complete_report", lambda *a: (record, digest))
    monkeypatch.setattr(assess, "read_json", lambda *a: complete)
    monkeypatch.setattr(assess.spatial_evidence, "digest", lambda *a: digest)
    monkeypatch.setattr(assess.cross, "development_roster", lambda *a: roster)
    monkeypatch.setattr(assess, "check_unchanged", lambda *a: checks.append("checkpoint"))
    return root, folder, record, ident, checks


def test_validation_readback_invokes_original_gate_and_rejects_old_predictions(monkeypatch):
    root, folder, record, ident, checks = synthetic_receipt(monkeypatch, "validation")

    def checked(r, f, item, identity, historical):
        assert (r, f, item, identity, historical) == (root, folder, record, ident, {})
        checks.append("validation")
        return 42

    monkeypatch.setattr(assess.review, "check_validation", checked)
    assert assess.readback(root, folder, ident) == (record, "report", 42)
    assert checks == ["validation", "checkpoint"]
    record["historical"] = {"strict": "old"}
    with pytest.raises(ValueError, match="new-weight prediction"):
        assess.readback(root, folder, ident)
    record["historical"] = {}
    original = record["candidate"]
    record["candidate"] = dict(backend="rooted", fit=record["fit"])
    with pytest.raises(ValueError, match="forecast fingerprint"):
        assess.readback(root, folder, ident)
    record["candidate"] = original
    record["variant"] = "timescale"
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.readback(root, folder, ident)


def test_long_readback_enforces_roles_and_propagates_failed_audit(monkeypatch):
    root, folder, record, ident, checks = synthetic_receipt(monkeypatch, "long")

    def checked(r, f, item, identity):
        assert (r, f, item, identity) == (root, folder, record, ident)
        checks.append("long")
        return 18

    monkeypatch.setattr(assess.review, "check_long", checked)
    assert assess.readback(root, folder, ident) == (record, "report", 18)
    assert checks == ["long", "checkpoint"]
    record["sites"][assess.long.EXTRA]["role"] = "main"
    with pytest.raises(ValueError, match="denominator"):
        assess.readback(root, folder, ident)
    record["sites"][assess.long.EXTRA]["role"] = "additional"

    def failed(*a):
        raise ValueError("daily audit readback")

    monkeypatch.setattr(assess.review, "check_long", failed)
    with pytest.raises(ValueError, match="daily audit"):
        assess.readback(root, folder, ident)


def test_run_routes_through_architecture_predictors(monkeypatch, tmp_path):
    meta = metadata("timescale")
    active = assess.training_sites(meta, "validation")
    ck = dict(network=meta["network"], report="compiled", weights="new", step=meta["completed"])
    proc = SimpleNamespace(cpu_affinity=lambda: [0], memory_info=lambda: SimpleNamespace(peak_wset=1))
    ident = {"backend": "cpu", "x64": True}
    row = {"site": "dev", "status": "admitted"}
    roster = {"rows": [row]}
    source, protocol = {"architecture_assess": "fixed"}, assess.predict.PROTOCOL
    root = Path("E:/ORCHIDEE-MAN-JAX")
    fit = tmp_path / "fit"
    output = tmp_path / "out"
    args = SimpleNamespace(root=root, fit=fit, output=output, cpu=0, kind="validation")
    expected_predictors = {"strict": object(), "signed": object()}
    calls = []
    for k, v in assess.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(assess, "runtime", lambda a: (proc, ident))
    monkeypatch.setattr(assess, "worktree_identity", lambda: {"physics": meta["physics"]})
    monkeypatch.setattr(
        assess, "identity", lambda a: {"physics": meta["physics"], "backend": "cpu", "precision": "float64"}
    )
    monkeypatch.setattr(assess, "verified_fit", lambda *a: (meta, active, ck))
    monkeypatch.setattr(assess.capacity, "original_roster", lambda *a: None)
    monkeypatch.setattr(assess, "scripts", lambda *a: source)
    monkeypatch.setattr(assess, "protocol_digest", lambda: protocol)
    monkeypatch.setattr(assess.cross, "development_roster", lambda *a: roster)
    monkeypatch.setattr(assess, "check_unchanged", lambda *a: None)

    def predictors(folder, weights, builds):
        assert folder == fit and weights == ck and not builds
        calls.append("new_predictor")
        return expected_predictors

    def validation(panel, site, runtime, physics, forecast, dest):
        assert site is row and forecast is expected_predictors and dest == output / row["site"]
        calls.append("original_scoring")
        return dict(status="physically_admitted", **{b: {"status": "ok"} for b in assess.dev.BACKENDS})

    monkeypatch.setattr(assess.predict, "predictors", predictors)
    monkeypatch.setattr(assess.cross, "validation_site", validation)
    monkeypatch.setattr(assess.dev, "summarize", lambda *a: {"complete": 1})
    result = assess.run(args)
    assert calls == ["new_predictor", "original_scoring"]
    assert result["variant"] == "timescale" and result["historical"] == {}
    assert result["candidate"]["backend"] == "architecture_strict"
    assert result["signed_candidate"]["backend"] == "architecture_signed"
    assert result["training_roster"] == meta["roster"]
    assert (output / "run.json").is_file() and (output / "complete.json").is_file()
