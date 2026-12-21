"""B10 uses a new final checkpoint without changing the original evaluation cohort."""

import copy

import pytest

from research.monthly_coarse_graining import bridge_pair_assess as assess
from research.monthly_coarse_graining import bridge_pair_assess_summary as read


def metadata(objective="joint", seed=43):
    sites = [*assess.long.MAIN, *(f"mock{i}" for i in range(50))]
    network = dict(seed=seed, width=24, memory=48)
    expected = assess.original.CONTROL[seed]
    return dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective=objective,
        completed=232,
        control=False,
        network=network,
        parameters=34512,
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        rate=0.0001,
        epochs=4,
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        contract=dict(
            seed=seed, protocol=assess.PLAN_SHA, years={s: 24 if s in assess.long.MAIN else 6 for s in sites}
        ),
        starting=dict(
            report=expected["fit"],
            weights=expected["weights"],
            step=1450,
            network=network,
            folder=assess.original.historical_path(assess.ROOT, "fit", seed).relative_to(assess.ROOT).as_posix(),
        ),
    )


@pytest.mark.parametrize("seed", assess.SEEDS)
@pytest.mark.parametrize("objective", assess.OBJECTIVES)
def test_all_eight_new_final_checkpoints_keep_original_sites(seed, objective):
    meta = metadata(objective, seed)
    assert len(assess.training_sites(assess.ROOT, meta, "validation", objective, seed)) == 58
    assert assess.training_sites(assess.ROOT, meta, "validation", objective, seed) == assess.training_sites(
        assess.ROOT, meta, "long", objective, seed
    )


def test_frozen_step_start_and_windows_reject_other_training():
    meta = metadata()
    wrong = [
        dict(meta, completed=1450),
        dict(meta, mode="short"),
        dict(meta, variant="m96"),
        dict(meta, objective="response"),
        dict(meta, control=True),
        dict(meta, rate=0.00025),
        dict(meta, starting=dict(meta["starting"], step=2900)),
        dict(meta, starting=dict(meta["starting"], weights="other")),
        dict(meta, contract=dict(meta["contract"], protocol="other")),
    ]
    for record in wrong:
        with pytest.raises(ValueError):
            assess.training_sites(assess.ROOT, record, "validation", "joint", 43)
    wrong = copy.deepcopy(meta)
    wrong["contract"]["years"][assess.long.MAIN[0]] = 6
    with pytest.raises(ValueError, match="windows"):
        assess.training_sites(assess.ROOT, wrong, "validation", "joint", 43)
    with pytest.raises(ValueError):
        assess.training_sites(assess.ROOT, meta, "test", "joint", 43)


def test_paths_only_allow_registered_new_fits():
    root = assess.ROOT
    assert assess.fit_location(root, root / assess.BASE / "fit/joint/71") == ("joint", 71)
    for path in (
        assess.original.historical_path(root, "fit", 43),
        root / assess.BASE / "fit/unknown/43",
        root / assess.BASE / "fit/base/17",
    ):
        with pytest.raises(ValueError):
            assess.fit_location(root, path)


def test_training_carbon_balance_with_five_arms_per_step():
    row = dict(examples=[dict(stats=[0, 0, 0, 0, 0, 0, 0, 1e-12, 0]) for _ in range(5)])
    meta = {"history": [copy.deepcopy(row) for _ in range(232)]}
    meta["history"][-1]["examples"][-1]["stats"][7] = 9e-12
    assert read.training_balance(meta) == 9e-12
    bad = copy.deepcopy(meta)
    bad["history"][-1]["examples"].pop()
    with pytest.raises(ValueError, match="five-arm"):
        read.training_balance(bad)
    bad = copy.deepcopy(meta)
    bad["history"][0]["examples"][0]["stats"][7] = 1e-8
    with pytest.raises(ValueError, match="carbon"):
        read.training_balance(bad)
