"""Focused tests of the independent compact fit evaluation receipts and scoring."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_fit_eval as ev


def trajectory(n):
    obs = np.ones((n, 6))
    return {
        "obs": obs,
        "clock": 100 + 48 * np.arange(1, n + 1),
        "moisture": np.full((n, 11), 0.25),
        "carbon.growth_water": np.full(n, 0.5),
        "carbon.limit_w": np.full(n, 0.5),
        "carbon.balance": np.zeros(n),
        "roots": np.full((n, 11), 1 / 11.0),
        "ledger.water_available": np.full(n, 8),
        "ledger.runoff": np.full(n, 0.1),
        "ledger.drainage": np.full(n, 0.2),
        "ledger.active_roots": np.full(n, 11),
        "ledger.soil": np.zeros(n),
    }


def test_loss_terms_zero_and_quadratic():
    ref = trajectory(365)
    pred = trajectory(365)
    scales = ev.training_scales(ref)
    assert np.array_equal(ev.loss_terms(pred, ref, scales), np.zeros(6))
    # All four fluxes move by 0.25 and all stock fields by 0.125.
    pred["obs"][:, [0, 1, 4, 5]] += 0.25
    pred["obs"][:, 2:4] += 0.125
    pred["moisture"] += 0.025
    pred["carbon.growth_water"] += 0.125
    pred["roots"] += 0.125
    np.testing.assert_allclose(
        ev.loss_terms(pred, ref, scales), [0.03125, 0.5, 0.125, 0.125, 0.125, 0.125], atol=1e-14, rtol=0
    )


def test_period_scoring_uses_fixed_training_scales_and_exact_zero_days():
    ref = trajectory(730)
    pred = trajectory(730)
    ref["obs"][0, 0] = 0.0
    pred["obs"][0, 0] = 1.0e-10
    pred["obs"][366, 0] = 0.0
    pred["moisture"][365:] += 0.05
    pred["ledger.water_available"][365:] = 0
    pred["roots"][365:, 0] = 0.0
    dz = np.ones(11)
    report = ev.score(ref, pred, 365, 2002, dz)
    assert report["training"]["missed_zeros"] == 1
    assert report["holdout"]["false_zeros"] == 1
    assert report["holdout"]["water"]["water_available_half_hours"]["predicted"] == 0.0
    assert report["holdout"]["water"]["root_mask_disagreement_days"] == 365
    assert report["training"]["water"]["soil_moisture"]["daily_node_rmse"] == 0.0
    np.testing.assert_allclose(report["holdout"]["water"]["soil_moisture"]["daily_node_rmse"], 0.05)
    np.testing.assert_allclose(report["holdout"]["water"]["soil_moisture"]["storage_mm"]["difference"], 0.525)
    assert report["training"]["loss"] == report["annual"][2002]["loss"]
    assert report["holdout"]["loss"] == report["annual"][2003]["loss"]
    with pytest.raises(ValueError, match="held-out interval"):
        ev.score(ref, pred, 730, 2002, dz)


def test_baseline_compare_requires_zero_class_and_numerical_gate():
    ref = {"obs": np.ones((2, 6)), "clock": np.array([48, 96])}
    candidate = {k: x.copy() for k, x in ref.items()}
    final = {"column.clock": np.asarray(96)}
    assert ev.baseline_match(candidate, ref, final, final)["daily"]["exact"]
    candidate["obs"][0, 0] += 1e-10
    result = ev.baseline_match(candidate, ref, final, final)
    assert not result["daily"]["exact"]
    candidate["obs"][0, 0] += 1e-6
    with pytest.raises(AssertionError, match="obs"):
        ev.baseline_match(candidate, ref, final, final)
    candidate["obs"][0, 0] = 1e-10
    ref["obs"][0, 0] = 0
    with pytest.raises(AssertionError):
        ev.baseline_match(candidate, ref, final, final)


def test_normalization_and_baseline_weights_must_match():
    p = {"x": np.array([1.0, 2.0])}
    norm = {"offset": np.array([0.1]), "divisor": np.array([1.0])}
    proposed = {"x": np.array([2.0, 2.0])}
    result = ev.compare_weights(p, proposed, norm, norm)
    assert result["changed_parameters"] == 1
    assert result["l2_delta"] == 1
    with pytest.raises(ValueError, match="initial decoder"):
        ev.compare_weights(p, proposed, norm, norm, require_equal=True)
    invalid = dict(norm, divisor=np.array([2.0]))
    with pytest.raises(AssertionError, match="normalization changed"):
        ev.compare_weights(p, proposed, norm, invalid)


def make_fit(tmp_path):
    rows = []
    for i, loss in enumerate((0.5, 0.25, 0.4)):
        f = tmp_path / f"weights-{i:04d}.npz"
        f.write_bytes(str(i).encode())
        rows.append(
            dict(
                index=i,
                step_applied=i < 2,
                file=f.name,
                weights=ev.file_sha(f),
                loss=loss,
                sites=[dict(loss=loss, parts=[loss] * len(ev.TERMS))],
            )
        )
    r = dict(
        source={"test": "hash"},
        physics="tree",
        runtime=dict(source_sha256="package", x64=True),
        precision="float64",
        mode="feedback",
        years=3,
        updates=2,
        terms=ev.TERMS,
        inputs=[dict(site="109")],
        history=rows,
        initial=rows[0]["weights"],
        best=1,
    )
    return r


def read_training(tmp_path, r):
    (tmp_path / "run.json").write_text(json.dumps(r), encoding="utf8")
    return ev.training_receipt(tmp_path, {"test": "hash"}, dict(source_sha256="package"), "tree")


def test_training_receipt_verifies_all_checkpoints(tmp_path):
    r = make_fit(tmp_path)
    assert read_training(tmp_path, r)["best"] == 1
    (tmp_path / "weights-0001.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint hash"):
        read_training(tmp_path, r)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("best", 2, "best training checkpoint"),
        ("mode", "direct", "training mode"),
        ("source", {}, "training source"),
        ("history", [], "incomplete training history"),
    ],
)
def test_training_receipt_rejects_incompatible_metadata(tmp_path, key, value, message):
    r = make_fit(tmp_path)
    r[key] = value
    with pytest.raises(ValueError, match=message):
        read_training(tmp_path, r)


def test_history_reproduction_rejects_wrong_training_targets():
    ref = trajectory(730)
    scores = ev.score(ref, ref, 365, 2002, np.ones(11))
    row = dict(parts=[0.0] * 6, loss=0.0, summary=[365.0, 365.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    proof = ev.history_check(scores, ref, 365, row)
    assert proof["summary_max_abs"] == 0.0
    assert proof["term_max_abs"] == 0.0
    row["summary"][0] += 1e-5
    with pytest.raises(AssertionError, match="training summary"):
        ev.history_check(scores, ref, 365, row)
