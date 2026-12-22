"""Synthetic B25 schedule, controls and binding checks."""

import copy
from pathlib import Path

import pytest

from research.monthly_coarse_graining import bridge_combined_fit as fit


def catalog(seed=43):
    before = {f"s{i}": 24 if i < 8 else 6 for i in range(58)}
    after = {f"s{i}": 24 if i < 20 else 6 for i in range(58)}
    return before, after, fit.pair.obj.schedule(before, seed)


@pytest.mark.parametrize("seed", [43, 71])
def test_b25_exposure_and_first_station_per_group(seed):
    before, after, tasks = catalog(seed)
    slots = fit.exposure(before, after, tasks, seed)
    assert before[slots["added"]] == 6 and after[slots["added"]] == 24
    assert 24 == before[slots["original"]] == after[slots["original"]]
    assert 6 == before[slots["short"]] == after[slots["short"]]
    index = {keys[0][0]: i for i, (_, keys) in enumerate(tasks[:58])}
    for site in slots.values():
        assert index[site] == min(index[k] for k in before if (before[k], after[k]) == (before[site], after[site]))
    assert sum(after[s] for _, keys in tasks for s, _ in keys) == 14160
    assert fit.sha(fit.PLAN) == fit.PLAN_SHA
    assert fit.pair.obj.COEFFICIENTS[fit.MODES["grouped20"]] == (0, 0)
    assert fit.pair.obj.COEFFICIENTS[fit.MODES["joint20"]] == (1, 1)


def test_b25_incorrect_roster_and_arm_permutation_rejected():
    a, b, t = catalog()
    for changed in [dict(b, s0=6, s39=24), dict(b, s12=6)]:
        with pytest.raises(ValueError):
            fit.exposure(a, changed, t, 43)
    t[1][1].reverse()
    with pytest.raises(ValueError):
        fit.exposure(a, b, t, 43)


def controls():
    a, b, t = catalog()
    sites = fit.exposure(a, b, t, 43)
    rows = {
        group: dict(
            site=s,
            years=b[s],
            arms=[dict(arm=arm, daily=0, stats=0, parts=0, loss=0, gradient=0) for arm in fit.pair.obj.ARMS],
            adam=0,
            gradient=0,
            base_repeat=0,
            cotangent_norm=0.2,
            paired_errors=dict.fromkeys(("A", "B", "D", "scales", "smooth", "adjoint", "same_forecast", "loss"), 0.0),
        )
        for group, s in sites.items()
    }
    return rows, sites, b


def test_b25_group_specific_control_failures():
    rows, sites, years = controls()
    fit.validate_controls(rows, sites, years)
    for what in (
        {"site": sites["original"]},
        {"years": 6},
        {"adam": 1.1e-8},
        {"cotangent_norm": 0},
        {"gradient": float("nan")},
        {"paired_errors": {}},
        {"arms": []},
    ):
        altered = copy.deepcopy(rows)
        altered["added"].update(what)
        with pytest.raises(ValueError):
            fit.validate_controls(altered, sites, years)


def test_b25_control_receipt_binds_same_release_and_sources(tmp_path):
    rows, samples, years = controls()
    inputs = dict(
        start=dict(step=1450), runtime={"float64": True}, years=years, samples=samples, release={"expand": "x"}
    )
    path = fit.location(tmp_path, "control", 43)
    path.mkdir(parents=True)
    sources = {"x": "abcdef"}
    fit.write(
        path / "run.json",
        dict(
            control=True,
            contract=dict(seed=43, protocol=fit.PLAN_SHA),
            sources_checked=inputs,
            starting=inputs["start"],
            source=sources,
            runtime=inputs["runtime"],
            physics=fit.pair.replay.PHYSICS,
            builds={"6": {}, "24": {}},
            checks=rows,
        ),
    )
    digest = fit.sha(path / "run.json")
    fit.write(path / "complete.json", dict(run=digest))
    assert fit.control_digest(tmp_path, 43, inputs, sources) == digest
    for options, code in [(inputs, {}), (dict(inputs, release={}), sources)]:
        with pytest.raises(ValueError):
            fit.control_digest(tmp_path, 43, options, code)
    (path / "failure.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        fit.control_digest(tmp_path, 43, inputs, sources)


@pytest.mark.parametrize("name", ["joint20", "grouped20"])
def test_b25_registry_calls_dedicated_verifier(monkeypatch, tmp_path, name):
    from research.monthly_coarse_graining import bridge_trials as trial

    _, years, _ = catalog()
    record = dict(roster={}, contract=dict(years=years))
    checks = []

    def verify_fit(root, path):
        checks.append((root, path))
        return record

    monkeypatch.setattr(fit, "verify_fit", verify_fit)
    monkeypatch.setattr(trial.pair.shared_assess, "provenance", lambda path, step, roster: {"step": step})
    path, meta, active, ck = trial._resolve(tmp_path, name, 43)
    assert checks == [(tmp_path, fit.location(tmp_path, name, 43))]
    assert path == checks[0][1] and meta == record and active == set(years) and ck["step"] == 232


def test_b25_no_alias_for_control_or_another_seed():
    for name, seed in [("joint", 43), ("../grouped20", 43), ("grouped20", 17)]:
        with pytest.raises(ValueError):
            fit.location(Path("."), name, seed)
    assert fit.location(Path("."), "joint20", 71).parts[-3:] == ("combined", "joint20", "71")
