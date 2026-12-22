"""B20 synthetic fit identity and terminal rain-memory checks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_rain_assess as assess


def training(mode, seed):
    pair = assess.pair
    sites = [*pair.long.MAIN, *(f"synthetic{i}" for i in range(50))]
    network = pair.evaluator.network("m48", seed)
    joint = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        network=network,
        parameters=34512,
        completed=232,
        control=False,
        physics=pair.long.long_panel.PHYSICS,
        arms=list(pair.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(step=1450, report="old", weights="old", folder="old-fit", network=network),
        rate=0.0001,
        epochs=4,
        batch=5,
        runtime={"backend": "cpu"},
        contract=dict(
            protocol=pair.PLAN_SHA,
            seed=seed,
            updates=232,
            normalization_years=6,
            total_years=9840,
            coefficients=[1, 1],
            inputs="same",
            catalog="same",
            years={s: 24 if s in pair.long.MAIN else 6 for s in sites},
            epochs=4,
            batch=5,
            rate=0.0001,
            schedule="same",
        ),
    )
    rain = deepcopy(joint)
    rain.update(feedback=mode, network=assess.network(mode, seed), parameters=37704)
    rain["contract"]["protocol"] = assess.PROTOCOL
    return rain, joint


@pytest.mark.parametrize("mode", assess.MODES)
@pytest.mark.parametrize("seed", assess.SEEDS)
def test_nested_model_identity_same_old_recipe(mode, seed):
    rain, joint = training(mode, seed)
    assert len(assess.training_sites(rain, joint, mode, seed, "validation")) == 58
    assert len(assess.training_sites(rain, joint, mode, seed, "long")) == 58
    for key, value in (("parameters", 34512), ("feedback", "other"), ("completed", 231)):
        with pytest.raises(ValueError):
            assess.training_sites(rain | {key: value}, joint, mode, seed, "long")
    for key, value in (("schedule", "other"), ("coefficients", [1, 0]), ("total_years", 9841)):
        with pytest.raises(ValueError):
            assess.training_sites(rain | {"contract": rain["contract"] | {key: value}}, joint, mode, seed, "long")


def test_record_fingerprint_and_path_distinguish_three_architectures(tmp_path):
    mode, seed = "living", 71
    rain, joint = training(mode, seed)
    path = assess.fit_path(tmp_path, mode, seed)
    assert path == tmp_path / assess.BASE / "fit/living/71"
    assert assess.forecast_path(tmp_path, mode, seed, "long") == tmp_path / assess.ASSESS / "living/71/long"
    with pytest.raises(ValueError):
        assess.forecast_path(tmp_path, mode, seed, "test")
    ck = dict(report="rain", step=232, weights="rain-weights", network=rain["network"])
    before = dict(report="joint", step=232, weights="joint-weights", network=joint["network"])
    inputs = (path, rain, set(), ck, None, None, before)
    source = {"bridge_rain_predict": "source"}
    ident = rain["runtime"]
    args = SimpleNamespace(kind="validation", mode=mode, seed=seed)
    ids = dict(physics=rain["physics"], backend="cpu", precision="float64")
    record = assess.assessment_record(args, ident, ids, source, inputs)
    record["status"] = "complete"
    seal = assess.pair.capacity.seal(record, "digest")
    assert record["candidate"]["backend"] == "bridge_rain_strict"
    assert record["signed_candidate"]["backend"] == "bridge_rain_signed"
    assert record["packed_memory"] == 60 and record["parameters"] == 37704
    assess.verify_receipt(record, "digest", seal, inputs, ident, source)
    for change in (
        {"joint_fit": ck},
        {"packed_memory": 48},
        {"feedback": "today"},
        {"network": joint["network"]},
        {"candidate": record["signed_candidate"]},
        {"training_windows": {}},
    ):
        with pytest.raises(ValueError):
            assess.verify_receipt(record | change, "digest", seal, inputs, ident, source)


def test_terminal_rain_memory_is_nonnegative_and_today_exactly_zero():
    valid = np.r_[np.full(48, -2.0), np.arange(12, dtype=np.float64)]
    for mode in ("weather", "living"):
        assess.memory_field(mode, valid)
    with pytest.raises(ValueError, match="masked"):
        assess.memory_field("today", valid)
    valid[-12:] = 0
    assess.memory_field("today", valid)
    valid[-1] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        assess.memory_field("weather", valid)
    for invalid in (np.zeros(48), np.zeros(60, dtype=np.float32), np.full(60, np.nan)):
        with pytest.raises(ValueError):
            assess.memory_field("living", invalid)


def test_failed_trajectories_have_no_archive_and_successful_memory_is_checked(tmp_path):
    site = "synthetic"
    folder = tmp_path / site / "strict"
    folder.mkdir(parents=True)
    valid = np.r_[np.full(48, -1.0), np.zeros(12)]
    artifact = folder / "base-end.npz"
    item = dict(status="ok", final=assess.package.save_npz(artifact, {"column.memory": valid}))
    failed = dict(status="failed", reason="synthetic")
    record = dict(
        kind="long",
        feedback="today",
        sites={site: dict(status="model_failed", backends={"strict": item, "signed": failed})},
    )
    assert assess.check_memories(tmp_path, record) == 1
    artifact.unlink()
    valid[-1] = 1
    item["final"] = assess.package.save_npz(artifact, {"column.memory": valid})
    with pytest.raises(ValueError, match="masked"):
        assess.check_memories(tmp_path, record)
