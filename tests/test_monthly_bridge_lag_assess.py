"""Synthetic B17 training pairing, path and new-state evidence."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag_assess as assess


def training(mode, seed):
    sites = [*assess.long.MAIN, *(f"mock{i}" for i in range(50))]
    network = assess.evaluator.network("m48", seed)
    joint = dict(
        task="expanded",
        variant="m48",
        mode="extended",
        objective="joint",
        network=network,
        parameters=34512,
        completed=232,
        control=False,
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(step=1450, report="old", weights="weights", folder="old-fit", network=network),
        rate=0.0001,
        epochs=4,
        batch=5,
        runtime={"backend": "cpu"},
        contract=dict(
            protocol=assess.pair.PLAN_SHA,
            seed=seed,
            updates=232,
            normalization_years=6,
            total_years=9840,
            coefficients=[1, 1],
            inputs="same",
            catalog="same",
            years={s: 24 if s in assess.long.MAIN else 6 for s in sites},
            epochs=4,
            batch=5,
            rate=0.0001,
            schedule="same",
        ),
    )
    lag = deepcopy(joint)
    lag.update(feedback=mode, network=assess.network(mode, seed), parameters=43267)
    lag["contract"]["protocol"] = assess.PROTOCOL
    return lag, joint


@pytest.mark.parametrize("mode", assess.MODES)
@pytest.mark.parametrize("seed", assess.SEEDS)
def test_registered_lag_fit_has_old_start_and_same_joint_recipe(mode, seed):
    lag, joint = training(mode, seed)
    for kind in assess.KINDS:
        active = assess.training_sites(lag, joint, mode, seed, kind)
        assert len(active) == 58
        assert set(assess.long.MAIN) <= active
    assert lag["network"]["memory"] == 48 and assess.MEMORY == 96
    for field, value in (("parameters", 34512), ("feedback", "other"), ("completed", 231)):
        with pytest.raises(ValueError):
            assess.training_sites(dict(lag, **{field: value}), joint, mode, seed, "long")
    wrong = deepcopy(lag)
    wrong["starting"]["network"]["feedback"] = mode
    with pytest.raises(ValueError):
        assess.training_sites(wrong, joint, mode, seed, "validation")
    for key, value in (("schedule", "other"), ("total_years", 9841), ("coefficients", [0, 1])):
        with pytest.raises(ValueError):
            assess.training_sites(dict(lag, contract=lag["contract"] | {key: value}), joint, mode, seed, "long")


def test_forecast_paths_and_new_fingerprint(tmp_path, monkeypatch):
    mode, seed = "water", 43
    lag, joint = training(mode, seed)
    path = assess.fit_path(tmp_path, mode, seed)
    assert path == tmp_path / assess.BASE / "fit/water/43"
    assert assess.forecast_path(tmp_path, mode, seed, "validation") == tmp_path / assess.ASSESS / "water/43/validation"
    with pytest.raises(ValueError):
        assess.forecast_path(tmp_path, mode, seed, "test")
    with pytest.raises(ValueError):
        assess.fit_path(tmp_path, "other", seed)
    ck = dict(report="lag", weights="lag-weights", step=232, network=lag["network"])
    joint_ck = dict(report="joint", weights="joint-weights", step=232, network=joint["network"])
    monkeypatch.setattr(assess, "predictor_source", lambda: {"bridge_lag_predict": "lag-source"})
    inputs = (path, lag, set(), ck, None, None, joint_ck)
    ids = dict(physics=lag["physics"], backend="cpu", precision="float64")
    args = SimpleNamespace(kind="validation", mode=mode, seed=seed)
    source = {"mock": "digest"}
    record = assess.assessment_record(args, lag["runtime"], ids, source, inputs)
    record["status"] = "complete"
    assert record["objective"] == mode and record["fit_objective"] == "joint"
    assert record["candidate"]["backend"] == "bridge_lag_strict"
    assert record["signed_candidate"]["backend"] == "bridge_lag_signed"
    assert record["candidate"]["fit"]["network"]["feedback"] == mode
    seal = assess.capacity.seal(record, "digest")
    assess.verify_receipt(record, "digest", seal, inputs, lag["runtime"], source)
    for changes in (
        {"joint_fit": ck},
        {"packed_memory": 48},
        {"network": joint["network"]},
        {"feedback": "canopy"},
        {"candidate": record["signed_candidate"]},
        {"training_windows": {}},
    ):
        with pytest.raises(ValueError):
            assess.verify_receipt(record | changes, "digest", seal, inputs, lag["runtime"], source)


@pytest.mark.parametrize("kind", assess.KINDS)
def test_successful_terminal_state_keeps_two_memories_and_failures(tmp_path, kind):
    site = "synthetic"
    path = tmp_path / site / "strict" / "base-end.npz"
    path.parent.mkdir(parents=True)
    entry = dict(status="ok", final=assess.package.save_npz(path, {"column.memory": np.zeros(96, np.float64)}))
    failed = dict(status="failed", reason="synthetic")
    if kind == "validation":
        row = {
            "strict": dict(status="model_failed", arms={"base": entry, **dict.fromkeys(assess.dev.ARMS[1:], failed)}),
            "signed": dict(status="model_failed", arms=dict.fromkeys(assess.dev.ARMS, failed)),
        }
    else:
        row = dict(status="model_failed", backends={"strict": entry, "signed": failed})
    record = dict(kind=kind, sites={site: row})
    assert assess.check_memories(tmp_path, record) == 1
    for invalid in (np.zeros(48, dtype=np.float64), np.zeros(96, dtype=np.float32), np.full(96, np.inf)):
        path.unlink()
        entry["final"] = assess.package.save_npz(path, {"column.memory": invalid})
        with pytest.raises(ValueError, match="persistent"):
            assess.check_memories(tmp_path, record)
