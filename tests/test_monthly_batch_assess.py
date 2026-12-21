import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import batch_assess as assess


def metadata(variant="attention", seed=43, task="expanded", mode="more"):
    count = assess.capacity.COUNTS[task]
    fixed = list(assess.long.MAIN if task == "expanded" else assess.long.MAIN[:3])
    sites = fixed + [f"mock{i}" for i in range(count - len(fixed))]
    rows = [dict(site=s, status="admitted") for s in sites]
    if task == "core29":
        rows.extend(dict(site=f"failed{i}", status="excluded") for i in range(3))
    return dict(
        variant=variant,
        task=task,
        mode=mode,
        control=False,
        network=dict(
            seed=seed,
            width=24,
            memory=96 if variant == "m96" else 48,
            **({"variant": variant} if variant in ("attention", "timescale") else {}),
        ),
        parameters=assess.COUNTS[variant],
        completed=assess.MORE_STEPS[task] if mode == "more" else assess.EXTENDED_STEPS,
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=rows),
        contract=dict(
            seed=seed,
            years={s: 24 if mode == "extended" and s in assess.long.MAIN else 6 for s in sites},
            protocol="batch-protocol",
        ),
    )


def checkpoint(meta):
    return dict(network=meta["network"], weights="mock-weights", report="mock-fit", step=meta["completed"])


@pytest.mark.parametrize("variant", tuple(assess.COUNTS))
def test_registered_candidates_and_both_assessments(variant):
    for seed in assess.SEEDS:
        for task in assess.TASKS:
            for kind in ("validation", "long"):
                meta = metadata(variant, seed, task, "more")
                assert len(assess.training_sites(meta, kind)) == assess.capacity.COUNTS[task]
                assert set(meta["contract"]["years"].values()) == {6}
                assert meta["completed"] == (1095 if task == "core29" else 2175)
    for seed in (43, 71):
        for kind in ("validation", "long"):
            meta = metadata(variant, seed, "expanded", "extended")
            assert len(assess.training_sites(meta, kind)) == 58
            assert {s for s, n in meta["contract"]["years"].items() if n == 24} == set(assess.long.MAIN)
            assert meta["completed"] == 1450


def test_reject_wrong_checkpoint_cohort_and_windows():
    meta = metadata()
    invalid = (
        dict(meta, control=True),
        dict(meta, completed=1450),
        dict(meta, mode="short"),
        dict(meta, parameters=75504),
        dict(meta, network=metadata("timescale")["network"]),
        dict(meta, contract=dict(meta["contract"], seed=71)),
        metadata(seed=17, mode="extended"),
        metadata(task="core29", mode="extended"),
    )
    for wrong in invalid:
        with pytest.raises(ValueError, match="registered final"):
            assess.training_sites(wrong, "validation")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(meta, "test")
    wrong = copy.deepcopy(meta)
    wrong["roster"]["rows"].append(wrong["roster"]["rows"][0])
    with pytest.raises(ValueError, match="training roster"):
        assess.training_sites(wrong, "long")
    wrong = copy.deepcopy(meta)
    wrong["contract"]["years"][assess.long.MAIN[0]] = 24
    with pytest.raises(ValueError, match="training windows"):
        assess.training_sites(wrong, "long")
    wrong = metadata(mode="extended")
    wrong["contract"]["years"][assess.long.MAIN[0]] = 6
    with pytest.raises(ValueError, match="training windows"):
        assess.training_sites(wrong, "long")
    wrong = metadata(mode="extended")
    site = assess.long.MAIN[0]
    wrong["roster"]["rows"][0]["site"] = "replacement"
    wrong["contract"]["years"].pop(site)
    wrong["contract"]["years"]["replacement"] = 6
    with pytest.raises(ValueError, match="training windows"):
        assess.training_sites(wrong, "long")


def test_fit_verification_binds_new_protocol_and_final_weights(monkeypatch):
    meta = metadata(seed=17)
    ck = checkpoint(meta)
    raw = b"frozen batch plan"
    meta["contract"]["protocol"] = assess.sha(raw)
    fake_fit = SimpleNamespace(
        verify_fit=lambda root, fit: meta,
        PLAN=SimpleNamespace(read_bytes=lambda: raw),
        PLAN_SHA=assess.sha(raw),
    )
    monkeypatch.setitem(sys.modules, "research.monthly_coarse_graining.batch_fit", fake_fit)
    monkeypatch.setattr(assess.shared_assess, "provenance", lambda *args: ck)
    verified, active, selected = assess.verified_fit(Path("data"), Path("fit"), "validation")
    assert verified is meta and selected is ck and len(active) == 58
    meta["contract"]["protocol"] = "old-plan"
    with pytest.raises(ValueError, match="fit identity"):
        assess.verified_fit(Path("data"), Path("fit"), "validation")
    fake_fit.PLAN_SHA = "changed-plan"
    with pytest.raises(ValueError, match="registered additional-training protocol"):
        assess.protocol_digest()


@pytest.mark.parametrize("kind", ("validation", "long"))
def test_run_and_readback_keep_all_attempts_and_use_original_review(monkeypatch, tmp_path, kind):
    meta = metadata(seed=17) if kind == "validation" else metadata(mode="extended")
    ck = checkpoint(meta)
    active = assess.training_sites(meta, kind)
    ident = dict(backend="cpu", x64=True)
    root = Path("E:/ORCHIDEE-MAN-JAX")
    output, fit = tmp_path / "assessment", tmp_path / "fit"
    original = dict(group="train", rows=[])
    dev_roster = dict(
        group="validation",
        rows=[dict(site=f"dev{i}", status="admitted" if i < 7 else "excluded") for i in range(8)],
    )
    for name, value in assess.ENV.items():
        monkeypatch.setenv(name, value)
    process = SimpleNamespace(cpu_affinity=lambda: [0], memory_info=lambda: SimpleNamespace(peak_wset=0))
    monkeypatch.setattr(assess, "runtime", lambda args: (process, ident))
    monkeypatch.setattr(
        assess, "identity", lambda args: dict(physics=meta["physics"], backend="cpu", precision="float64")
    )
    monkeypatch.setattr(assess, "worktree_identity", lambda: {"mock": True})
    monkeypatch.setattr(assess, "verified_fit", lambda root, fit, kind: (meta, active, ck))
    monkeypatch.setattr(assess, "source_ids", lambda: {"batch_assess": "hash"})
    monkeypatch.setattr(assess, "protocol_digest", lambda: meta["contract"]["protocol"])
    monkeypatch.setattr(assess.capacity, "original_roster", lambda *args: original)
    monkeypatch.setattr(assess.cross, "development_roster", lambda *args: dev_roster)
    checked = []
    monkeypatch.setattr(assess, "check_unchanged", lambda *args: checked.append(args))
    predictors = dict(strict=object(), signed=object())
    monkeypatch.setattr(assess.seed, "predictors", lambda *args: predictors)

    manifest_paths = {
        root / assess.long.OLD_LONG / "manifest.json": "original",
        root / assess.long.NEW_LONG / "long-ext.json": "extension",
        root / assess.long.NEW_LONG / "selection.json": "extension_selection",
    }
    manifests = {key: f"sealed-{key}" for key in manifest_paths.values()}
    original_digest = assess.spatial_evidence.digest
    monkeypatch.setattr(
        assess.spatial_evidence,
        "digest",
        lambda path: manifests[manifest_paths[path]] if path in manifest_paths else original_digest(path),
    )
    monkeypatch.setattr(assess.long, "frozen_references", lambda *args: ({}, {}, manifests))
    attempted = []

    def dev_site(panel, row, runtime, physics, forecasts, dest):
        assert forecasts is predictors
        attempted.append(row["site"])
        status = "physical_excluded" if row["status"] == "excluded" else "model_failed"
        return dict(
            status="physically_admitted" if row["status"] == "admitted" else status,
            strict=dict(status=status),
            signed=dict(status=status),
        )

    def long_site(root, site, old, new, manifests, runtime, forecasts, dest):
        assert forecasts is predictors
        attempted.append(site)
        if site == assess.long.OLD_FAILURE:
            return dict(status="physical_failed", physical={"reason": "mock"}, role="original_physical_failure")
        return dict(
            status="model_failed",
            reference="mock",
            role="main" if site in assess.long.MAIN else "additional",
            backends={b: dict(status="model_failed", reason="mock") for b in predictors},
        )

    monkeypatch.setattr(assess.cross, "validation_site", dev_site)
    monkeypatch.setattr(assess.cross, "long_site", long_site)
    reviewed = []

    def review_gate(root, folder, record, runtime, *history):
        reviewed.append((folder, record["kind"], history))
        return 0

    monkeypatch.setattr(assess.review, "check_validation", review_gate)
    monkeypatch.setattr(assess.review, "check_long", review_gate)
    args = assess.options(
        [
            "--root",
            str(root),
            "--fit",
            str(fit),
            "--output",
            str(output),
            "--cache",
            str(tmp_path),
            "--kind",
            kind,
            "--cpu",
            "0",
        ]
    )
    record = assess.run(args)
    expected = tuple(r["site"] for r in dev_roster["rows"]) if kind == "validation" else assess.long.SITES
    assert tuple(attempted) == tuple(record["sites"]) == expected
    assert record["training_windows"] == meta["contract"]["years"]
    assert record["seed"] == meta["contract"]["seed"]
    if kind == "validation":
        assert record["summary"]["strict"]["status"] == {"model_failed": 7, "physical_excluded": 1}
    else:
        assert record["summary"]["main"]["strict"]["failed_sites"] == dict.fromkeys(assess.long.MAIN, "model_failed")
        assert record["summary"]["original_physical_failure"] == {"reason": "mock"}

    saved, digest, successful = assess.readback(root, output, ident)
    assert digest == original_digest(output / "run.json")
    assert tuple(saved["sites"]) == expected
    assert successful == 0
    assert reviewed == [(output, kind, ({},) if kind == "validation" else ())]
    assert len(checked) == 2

    saved["seed"] = 71 if saved["seed"] != 71 else 17
    assess.write(output / "run.json", saved)
    assess.write(output / "complete.json", assess.capacity.seal(saved, original_digest(output / "run.json")))
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.readback(root, output, ident)
    assert len(reviewed) == 1
