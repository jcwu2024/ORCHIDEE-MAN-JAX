from types import SimpleNamespace

import numpy as np
import pytest

from research import monthly_coarse_graining as research
from research.monthly_coarse_graining import window_weak as study
from research.monthly_coarse_graining.compact_run import OBS


def test_mixed_length_fit_enters_original_rooted_backend(monkeypatch, tmp_path):
    roster = {"group": "train"}
    meta = {
        "mode": "extended",
        "completed": 730,
        "days": 8760,
        "roster": roster,
        "physics": "same-tree",
        "arms": list(study.weak.FIT_ARMS),
    }
    ck = {"step": 730, "weights": "same-weights"}
    fit = tmp_path / "fit"
    seen = []

    def verify_fit(root, folder):
        assert root == tmp_path and folder == fit
        seen.append("verified")
        return meta

    class Rooted:
        name = "rooted"
        sources = ("window_weak",)

        def __init__(self, folder, fit_ck):
            assert folder == fit and fit_ck == ck and seen == ["verified"]
            seen.append("loaded")

    monkeypatch.setattr(research, "window_fit", SimpleNamespace(verify_fit=verify_fit), raising=False)
    monkeypatch.setattr(study.rooted_assess, "Rooted", Rooted)
    monkeypatch.setattr(study.shared_assess, "provenance", lambda folder, step, actual: ck)
    model, key, loaded = study.predictor(tmp_path, fit, roster, "same-tree")
    assert isinstance(model, Rooted) and loaded is meta
    assert key["fit"] == ck and seen == ["verified", "loaded"]


def test_training_failure_and_outside_site_scope():
    good = dict(status="admitted", role="train")
    bad = dict(status="upstream_failed", reason="physical failure")
    rows = [dict(site="good"), dict(site="bad")]
    entries = [(good, rows[0]), (bad, rows[1])]
    train = dict(group="train", prefix=8, rows=rows)
    result = {
        "roster": train,
        "inputs": {"inventory": "known"},
        "sites": {
            "good": dict(role="train", status="physically_admitted", arms=dict.fromkeys(study.independent.ARM_NAMES)),
            "bad": dict(status="upstream_failed", reason="physical failure", prior=rows[1]),
        },
    }
    study.check_scope(result, train, entries, result["inputs"])
    failed = study.record_site(None, {}, None, None, bad, rows[1], {}, {})
    assert failed == result["sites"]["bad"]
    result["sites"]["heldout"] = result["sites"]["good"]
    with pytest.raises(ValueError, match="weak site roster"):
        study.check_scope(result, train, entries, result["inputs"])


def direction(error, correct, informative=True):
    return dict(
        center={"weighted_l2_error": error},
        channels={
            channel: dict(
                physical=1.0,
                forecast=(1.0 if correct else -1.0),
                normalized_rmse=error,
                informative=informative,
                same_direction=correct,
            )
            for channel in OBS
        },
    )


def test_window_contrast_preserves_strict_worsening_and_sign_loss():
    before = {"a": direction(1.0, True), "b": direction(3.0, True), "c": direction(2.0, True, False)}
    after = {"a": direction(2.0, False), "b": direction(1.0, True), "c": direction(2.0, False, False)}
    change = study.changes(before, after)
    assert list(change["deterioration_sites"]) == ["a"]
    assert len(change["deterioration"]) == 7 and len(change["informative_sign_losses"]) == 6
    assert change["deterioration"][0]["before"] == 1.0 and change["deterioration"][0]["after"] == 2.0
    assert change["center_difference"]["sites"] == {"a": 1.0, "b": -2.0, "c": 0.0}
    assert change["center_difference"]["strictly_improved"] == 1
    assert change["center_difference"]["tied"] == 1
    assert len(change["informative_wrong"]["candidate"]) == 6


def test_training_duration_proof_counts_each_site_once(monkeypatch):
    years = {str(i): 24 if i < 8 else 6 for i in range(29)}
    roster = {"rows": [dict(site=site, status="admitted") for site in years]}
    roster["rows"].append(dict(site="failed", status="failed"))
    meta = dict(
        mode="extended",
        epochs=10,
        days=8760,
        starting={"step": 1460},
        arms=list(study.weak.FIT_ARMS),
        network={"seed": 17},
        contract=dict(years=years, total_years=15900, original="historical", catalog="catalog"),
    )
    monkeypatch.setattr(study.weak, "schedule", lambda m, r: {"digest": "schedule"})
    proof = study.training_proof(meta, roster)
    assert proof["site_years"] == years and proof["total_years"] == 15900
    assert proof["joint"] == {"digest": "schedule"}
    meta["contract"]["years"]["8"] = 24
    with pytest.raises(ValueError, match="matched station durations"):
        study.training_proof(meta, roster)


def test_historical_repeatability_reads_all_thirteen_arms(tmp_path):
    records = {}
    for name in ("old", "new"):
        folder = tmp_path / name
        sites = records[name] = {"sites": {"s": dict(status="physically_admitted", arms={})}}
        arms = sites["sites"]["s"]["arms"]
        for backend in study.weak.BACKENDS:
            (folder / "s" / backend).mkdir(parents=True)
        for arm in study.independent.ARM_NAMES:
            attempts = arms[arm] = {}
            for backend in study.weak.BACKENDS:
                if arm == "residence_minus":
                    attempts[backend] = dict(status="failed", reason="retained failure")
                    continue
                fields = dict(obs=np.ones((2, 6)), clock=np.array([1, 2]))
                if name == "new" and backend == "strict" and arm == "linked_plus":
                    fields["obs"][0, 0] += 1e-4
                path = folder / "s" / backend
                attempts[backend] = dict(
                    status="ok",
                    daily=study.package.save_npz(path / f"{arm}.npz", fields),
                    final=study.package.save_npz(path / f"{arm}-end.npz", {"column.clock": np.array(2)}),
                )
    result = study.repeatability(records["old"], tmp_path / "old", records["new"], tmp_path / "new")
    assert result["signed"]["matched"] == 13
    assert result["strict"]["attempted"] == 13 and result["strict"]["matched"] == 12
    assert not result["strict"]["sites"]["s"]["linked_plus"]["passed"]
    assert result["strict"]["sites"]["s"]["residence_minus"]["passed"]
