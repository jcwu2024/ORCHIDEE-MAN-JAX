"""Synthetic C1 original/extra readback and legacy failure preservation."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_readback as readback
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def raw_entry():
    success = dict(
        status="ok", periods={"annual": [{"year": 1963}]}, daily="daily", final="final", attempt_receipt="signed"
    )
    failed = dict(status="failed", reason="negative GPP", attempt_receipt="strict")
    return dict(
        status="model_failed",
        physical={"case": "source"},
        backends={"strict": failed, "signed": success},
        reference="reference",
        role="added",
    )


def physical_loader(entry):
    return object(), {"obs": np.zeros((2, 6), dtype=np.float64)}, deepcopy(entry["physical"])


def test_full_site_readback_preserves_scientific_failure_and_annual_scores(tmp_path, monkeypatch):
    entry = raw_entry()
    calls = []

    def audit(case, target, saved, folder):
        calls.append((saved, folder))
        return {
            "strict": (None, None, saved["backends"]["strict"]),
            "signed": ({"obs": target["obs"]}, {"clock": 0}, saved["backends"]["signed"]),
        }

    monkeypatch.setattr(readback.original, "readback_site", audit)
    monkeypatch.setattr(readback.annual, "annual_values", lambda a: np.ones((48, 6)))
    checked = readback.reviewed_site(
        entry, lambda: physical_loader(entry), tmp_path, True, spec={"physical_verified": True}
    )
    assert checked["status"] == "model_failed" and checked["readback"] == "verified"
    assert checked["backends"]["strict"]["status"] == "failed"
    assert checked["backends"]["signed"]["periods"] == entry["backends"]["signed"]["periods"]
    assert checked["physical_annual"] == np.ones((48, 6)).tolist()
    assert calls == [(entry, tmp_path)]
    assert "readback" not in entry and "physical_annual" not in entry


def test_bad_archive_never_retains_scored_periods_and_receipt_only_avoids_loader(tmp_path, monkeypatch):
    entry = raw_entry()

    def corrupt(*args):
        raise ValueError("daily checksum")

    monkeypatch.setattr(readback.original, "readback_site", corrupt)
    monkeypatch.setattr(readback.annual, "annual_values", lambda a: np.zeros((48, 6)))
    failed = readback.reviewed_site(entry, lambda: physical_loader(entry), tmp_path, True)
    assert failed["status"] == "readback_failed" and "daily checksum" in failed["reason"]
    assert failed["backends"]["signed"]["raw_status"] == "ok"
    assert failed["backends"]["signed"]["daily"] == "daily"
    assert "periods" not in failed["backends"]["signed"]
    receipt = readback.reviewed_site(entry, lambda: pytest.fail("read physical input"), tmp_path, False)
    assert receipt["readback"] == "receipt_only"
    assert receipt["backends"]["signed"]["periods"] == entry["backends"]["signed"]["periods"]


def test_early_and_physical_absence_are_retained(tmp_path):
    early = {"status": "input_verification_failed", "reason": "weather"}
    result = readback.reviewed_site(early, lambda: pytest.fail("unnecessary reload"), tmp_path, True)
    assert result["status"] == early["status"] and result["readback"] == "not_scored"
    raw = {"status": "physical_unavailable", "physical": {"status": "physical_failed"}}
    result = readback.reviewed_site(
        raw, lambda: (None, None, raw["physical"]), tmp_path, True, spec={"physical_verified": False}
    )
    assert result["status"] == "physical_unavailable" and result["readback"] == "verified_absence"


def test_original_b15b_failure_never_regains_score(tmp_path):
    entry = raw_entry()
    rows = {
        "strict": dict(status="readback_failed", raw_status="failed", reason="bad review", readback="failed"),
        "signed": dict(status="readback_failed", raw_status="ok", reason="bad review", readback="failed"),
    }
    result = readback.reviewed_site(
        entry, lambda: pytest.fail("do not rescore previous technical failure"), tmp_path, True, prior_rows=rows
    )
    assert result["status"] == "readback_failed"
    assert result["backends"]["signed"]["status"] == "readback_failed"
    assert "periods" not in result["backends"]["signed"]
    assert result["backends"]["signed"]["prior_reason"] == "bad review"
    rows["signed"]["raw_status"] = "failed"
    with pytest.raises(ValueError, match="changed original attempt status"):
        readback.reviewed_site(entry, lambda: None, tmp_path, False, prior_rows=rows)


def save(folder, record):
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "run.json", record)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", {"run": digest})
    return digest


def test_sealed_26_and_16_slots_have_complete_proofs_in_receipt_only_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(readback.scale, "ROOT", tmp_path)
    seed, name = 43, "m96x36"
    fit_path = tmp_path / "fit"
    fit_digest = save(fit_path, {"fixture": "fit"})
    fit = dict(report=fit_digest, weights="weights")
    old = {
        site: dict(rank=i + 1, site=site, group="transfer" if i < 4 else "added")
        for i, site in enumerate(f"b15{i}" for i in range(16))
    }
    extra = {f"extra{i}": dict(rank=i + 17, group="added") for i in range(16)}
    refs = dict(sites=old, seals={"b15": "original"})
    original = dict(
        sites={
            **{
                s: dict(status="physical_failed") if s == readback.LONG.OLD_FAILURE else raw_entry()
                for s in readback.LONG.SITES
            },
            **{s: raw_entry() for s in old},
        },
        physical={"original": "manifest"},
        transfer_roster=old,
        references=refs["seals"],
        fit=fit,
        fit_path=str(fit_path),
        training_windows={},
    )
    extras = dict(
        sites={s: raw_entry() for s in extra},
        extra_roster=extra,
        references={"scale": "new"},
        fit=fit,
        fit_path=str(fit_path),
        training_windows={},
    )
    records = {"original": original, "extra": extras}
    digests = {
        kind: save(readback.scale.location(tmp_path, name, seed, kind), record) for kind, record in records.items()
    }
    monkeypatch.setattr(readback.scale, "sealed", lambda root, name, seed, kind, ident: (records[kind], digests[kind]))
    monkeypatch.setattr(readback.times, "references", lambda *args, **kwargs: refs)
    # Even an extra receipt-only check must never enter the physical per-site loader.
    monkeypatch.setattr(
        readback,
        "extra_sites",
        lambda root, folder, record, ident, rehash: {
            s: readback.reviewed_site(e, lambda: pytest.fail("rehash disabled"), folder / s, rehash)
            for s, e in record["sites"].items()
        },
    )
    monkeypatch.setattr(readback.LONG, "frozen_references", lambda *args: pytest.fail("rehash disabled"))
    for kind, n in (("original", 26), ("extra", 16)):
        items, proof = readback.long_entries(tmp_path, name, seed, {}, kind, rehash=False)
        assert len(items) == n and all(e["readback"] == "receipt_only" for e in items.values())
        assert proof["fit"] == fit and proof["proof"][str(fit_path.resolve())] == fit_digest
        assert proof["forecasts"][kind]["run"] == digests[kind]
        assert proof["counts"]["signed"] == (25 if kind == "original" else 16)
        assert proof["counts"]["strict"] == 0


def test_validation_returns_original_scientific_arms_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(readback.scale, "ROOT", tmp_path)
    name, seed = "m96x20", 43
    fit_path = tmp_path / "fit"
    ck = {"report": save(fit_path, {"fit": "fixture"})}
    record = {
        "fit": ck,
        "fit_path": str(fit_path),
        "training_windows": {},
        "sites": {"s": {"strict": {"status": "model_failed"}, "signed": {"status": "ok"}}},
    }
    path = readback.scale.location(tmp_path, name, seed, "validation")
    digest = save(path, record)
    monkeypatch.setattr(readback.scale, "sealed", lambda *args: (record, digest))
    calls = []
    monkeypatch.setattr(readback.window_review, "check_validation", lambda *args: calls.append(args) or 14)
    result, proof = readback.validation(tmp_path, name, seed, {}, rehash=True)
    assert result == record and proof["successful"] == 14 and len(calls) == 1
    _, proof = readback.validation(tmp_path, name, seed, {}, rehash=False)
    assert len(calls) == 1 and proof["successful"] is None
