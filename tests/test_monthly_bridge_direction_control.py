"""Numerical and order guards on the five B18 pilot updates."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_control as c


def test_control_rejects_missing_direction_gradient_and_trajectory_mismatches():
    meta = {"years": {"a": 6, "b": 24}, "rotated_sites": ["a"]}
    tasks = [(i + 1, [("a", k) for k in c.fit.arms(ax)]) for i, ax in enumerate(c.fit.PAIRS)]
    tasks.append((1, [("b", k) for k in c.fit.SLOTS]))
    expected = c.comparisons(tasks, meta)
    assert tuple(expected) == ("original_6", "original_24", "resp", "alloc", "residence")
    checks = {
        name: dict(
            keys=[list(p) for p in keys],
            years=meta["years"][keys[0][0]],
            norm=1.0,
            update=2.0,
            cotangent_norm=3.0,
            discrete_equal=True,
            errors=dict.fromkeys(c.FIELDS, 0.0),
            max_abs=0.0,
            base_repeat=0.0,
            reference_type="original_joint" if name in c.BASE else "repeated_update",
        )
        for name, keys in expected.items()
    }
    c.validate(checks, tasks, meta)
    for change in (
        {"max_abs": 1e-6},
        {"discrete_equal": False},
        {"cotangent_norm": 0.0},
        {"norm": np.nan},
        {"keys": checks["resp"]["keys"]},
        {"update": 0.0},
        {"errors": dict(checks["alloc"]["errors"], adjoint=1e-6)},
    ):
        bad = deepcopy(checks)
        bad["alloc"].update(change)
        with pytest.raises((ValueError, AssertionError)):
            c.validate(bad, tasks, meta)


def test_update_checks_both_sides_and_full_state():
    rng = np.random.default_rng(11)
    labels = [rng.uniform(0.3, 4.0, (365, 6)) for _ in range(5)]
    obs = [x + rng.normal(0, 0.05, x.shape) for x in labels]
    reference = c.oracle.numpy_terms(obs, labels)
    stat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    payload = dict(obs=obs, labels=labels, grads=[np.ones(4) for _ in range(5)], adj=reference["adj"])
    samples = [dict(stats=stat, parts=[0.3] * 15, term=t, loss=0.6) for t in reference["term"]]
    row = dict(
        A=reference["A"],
        B=reference["B"],
        D=reference["D"],
        examples=samples,
        loss=0.6 + reference["term"][0] + reference["term"][1:].mean(),
        base_repeat=0.0,
        scales=reference["scales"].tolist(),
        cotangent_norm=float(np.linalg.norm(reference["adj"])),
    )
    original = (row, np.ones(4), payload)

    def update(p, state, g):
        return p - g, state + 1, np.linalg.norm(g), np.linalg.norm(g)

    def test_case(trial):
        return c.compare(original, trial, np.ones(4), np.array(1), update)

    assert test_case(deepcopy(original))["max_abs"] < 1e-12
    wrong = deepcopy(original)
    wrong[2]["adj"][0, 0] += 0.1
    with pytest.raises((ValueError, AssertionError)):
        test_case(wrong)
    wrong = deepcopy(original)
    wrong[0]["examples"][1]["stats"][4] += 1
    with pytest.raises((ValueError, AssertionError)):
        test_case(wrong)
