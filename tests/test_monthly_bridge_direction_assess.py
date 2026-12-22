"""B18 synthetic ordinary architecture and rotation receipt gates."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_direction_assess as assess


def training(seed):
    sites = [*assess.pair.long.MAIN, *(f"synthetic{i}" for i in range(50))]
    network = assess.pair.evaluator.network("m48", seed)
    joint = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        network=network,
        parameters=34512,
        completed=232,
        control=False,
        physics=assess.pair.long.long_panel.PHYSICS,
        arms=list(assess.pair.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(step=1450, report="old", weights="weights", folder="old-fit", network=network),
        initial=dict(sha="weights", optimizer_sha="adam"),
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
            years={s: 24 if s in assess.pair.long.MAIN else 6 for s in sites},
            epochs=4,
            batch=5,
            rate=0.0001,
            schedule="a" * 64,
        ),
    )
    rotate = deepcopy(joint)
    rotate["rotation"] = "rotate"
    rotate["contract"].update(
        protocol=assess.PROTOCOL,
        rotation="rotate",
        original_schedule=joint["contract"]["schedule"],
        schedule="b" * 64,
        selection="c" * 64,
        teacher="d" * 64,
        joint="e" * 64,
        rotated_sites=[f"synthetic{i}" for i in range(38)],
    )
    return rotate, joint


@pytest.mark.parametrize("seed", assess.SEEDS)
def test_rotation_preserves_recipe_and_original_exposure(seed):
    rotate, joint = training(seed)
    for kind in assess.KINDS:
        assert len(assess.training_sites(rotate, joint, seed, kind)) == 58
    for key, value in (
        ("original_schedule", "f" * 64),
        ("total_years", 9841),
        ("rotated_sites", [assess.pair.long.MAIN[0]]),
        ("rotated_sites", ["synthetic0", "synthetic0"]),
        ("rotated_sites", [f"synthetic{i}" for i in range(39)]),
        ("teacher", "bad"),
    ):
        with pytest.raises(ValueError):
            assess.training_sites(dict(rotate, contract=rotate["contract"] | {key: value}), joint, seed, "long")
    for changed in (dict(initial={}), dict(network=dict(seed=seed, width=24, memory=96)), dict(completed=231)):
        with pytest.raises(ValueError):
            assess.training_sites(rotate | changed, joint, seed, "validation")


def test_receipt_reuses_ordinary_fingerprints_and_proves_rotation(tmp_path):
    seed = 43
    rotate, joint = training(seed)
    path = assess.fit_path(tmp_path, seed)
    assert path == tmp_path / assess.BASE / "fit/43"
    assert assess.forecast_path(tmp_path, seed, "long") == tmp_path / assess.ASSESS / "43/long"
    with pytest.raises(ValueError):
        assess.forecast_path(tmp_path, seed, "independent")
    ck = dict(report="rotate", weights="rotate-weights", step=232, network=rotate["network"])
    joint_ck = dict(report="e" * 64, weights="joint-weights", step=232, network=joint["network"])
    inputs = (path, rotate, set(), ck, joint_ck)
    ident = rotate["runtime"]
    ids = dict(physics=rotate["physics"], backend="cpu", precision="float64")
    source = {"mock": "digest"}
    record = assess.assessment_record(SimpleNamespace(seed=seed, kind="validation"), ident, ids, source, inputs)
    record["status"] = "complete"
    assert record["objective"] == "rotate" and record["fit_objective"] == "joint"
    assert record["candidate"] == assess.pair.evaluator.fingerprints(ck, rotate["physics"])["candidate"]
    seal = assess.pair.capacity.seal(record, "digest")
    assess.verify_receipt(record, "digest", seal, inputs, ident, source)
    for change in (
        {"rotation": record["rotation"] | {"teacher": "changed"}},
        {"joint_fit": ck},
        {"candidate": record["signed_candidate"]},
        {"training_windows": {}},
        {"objective": "joint"},
    ):
        with pytest.raises(ValueError):
            assess.verify_receipt(record | change, "digest", seal, inputs, ident, source)
