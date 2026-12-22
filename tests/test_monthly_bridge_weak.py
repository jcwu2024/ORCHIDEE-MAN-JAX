"""B16 synthetic checks of checkpoints, weighted contrasts and planned station gates."""

import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_weak as forecast
from research.monthly_coarse_graining import bridge_weak_report as report
from research.monthly_coarse_graining import independent_response as independent
from research.monthly_coarse_graining import weak_directions as weak
from research.monthly_coarse_graining.compact_run import OBS


def test_registered_scope_and_paths():
    assert forecast.protocol_digest() == forecast.PLAN_SHA
    assert report.kinds(True) == ("historical", "grouped", "joint")
    assert report.kinds(False) == forecast.KINDS
    assert report.report_path(forecast.ROOT, True) == forecast.ROOT / forecast.BASE / "early"
    assert forecast.forecast_path(forecast.ROOT, "joint", 71) == forecast.ROOT / forecast.BASE / "forecast/joint/71"
    with pytest.raises(ValueError):
        forecast.forecast_path(forecast.ROOT, "validation", 43)


def training():
    rows = [dict(site=str(i), status="admitted", receipt=f"r{i}") for i in range(58)]
    train = dict(group="train", prefix=8, selection="original", rows=[*rows[:7], dict(site="failed", status="failed")])
    roster = dict(group="train", selection="expanded", rows=[dict(row, extra="metadata") for row in rows])
    network = forecast.seed_assess.network("m48", 43)
    meta = dict(
        contract=dict(seed=43, years={str(i): 24 if i < 8 else 6 for i in range(58)}),
        completed=232,
        variant="m48",
        network=network,
        task="expanded",
        mode="extended",
        arms=list(weak.FIT_ARMS),
        roster=roster,
        epochs=4,
        starting={"step": 1450},
        source={},
        runtime={},
    )
    return meta, dict(step=232, network=network), {str(i) for i in range(58)}, train


def test_training_proof_expanded_roster_and_original_seven():
    meta, ck, active, train = training()
    proof = forecast.training_proof(meta, ck, active, train, "grouped", 43)
    assert proof["roster"] == meta["roster"]
    assert proof["completed"] == 232
    for bad in ("historical", "expand"):
        with pytest.raises(ValueError):
            forecast.training_proof(meta, ck, active, train, bad, 43)
    changed = copy.deepcopy(meta)
    changed["roster"]["rows"][0]["receipt"] = "changed physical case"
    with pytest.raises(ValueError, match="training population"):
        forecast.training_proof(changed, ck, active, train, "joint", 43)
    with pytest.raises(ValueError):
        forecast.training_proof(meta, ck, active, train, "grouped", 71)


def test_half_contrast_and_zero_error_on_78_weighted_observations(monkeypatch):
    sigma = np.full(78, 2.0)
    axis = "slow_joint"
    minus, plus, h = independent.PAIRS[axis]
    actual = {"base": np.zeros(78), minus: -np.ones(78), plus: np.ones(78)}
    predicted = {"base": np.zeros(78), minus: np.zeros(78), plus: np.zeros(78)}
    monkeypatch.setattr(independent, "project", lambda values, **_: dict.fromkeys(independent.WINDOWS, values))
    monkeypatch.setattr(independent, "normalize", lambda _: sigma)
    for row in weak.central_metrics(actual, predicted).values():
        center = row[axis]
        expected = np.sqrt(78) / 2
        assert center[report.MAIN] == pytest.approx(expected)
        assert center["weighted_l2_error"] == pytest.approx(expected / h)
        assert report.zero_error(center["physical_norm"], axis) == pytest.approx(expected)
        assert center["cosine"] is None
    assert report.zero_error(None, axis) is None


def fake_model(kind, seed, error, missing=None, base_failure=False):
    model = dict(kind=kind, seed=seed, sites={})
    physical = {}
    for i in range(7):
        site = f"s{i}"
        item = model["sites"][site] = dict(status="physically_admitted", arms={})
        truth = physical[site] = dict(central={}, channels={})
        for arm in independent.ARM_NAMES:
            row = item["arms"][arm] = {"comparison": {}}
            for backend in weak.BACKENDS:
                fail = missing == (i, backend, arm) or (base_failure and arm == "base")
                row[backend] = dict(status="failed", reason="synthetic failure") if fail else dict(status="ok")
        for window in independent.WINDOWS:
            truth["central"][window] = {}
            truth["channels"][window] = {}
            for axis, (_, _, h) in independent.PAIRS.items():
                truth["central"][window][axis] = dict(physical_norm=10 / h)
                truth["channels"][window][axis] = {
                    name: dict(physical=1.0, threshold=0.1, informative=True) for name in OBS
                }
        for backend in weak.BACKENDS:
            result = item[backend] = dict(central={}, channels={})
            for window in independent.WINDOWS:
                result["central"][window] = {}
                result["channels"][window] = {}
                for axis, (minus, plus, h) in independent.PAIRS.items():
                    if any(item["arms"][arm][backend]["status"] == "failed" for arm in (minus, plus)):
                        continue
                    value = error(i, backend, window, axis)
                    result["central"][window][axis] = {
                        report.MAIN: value,
                        "weighted_l2_error": value / h,
                        "physical_norm": 10 / h,
                        "forecast_norm": value / h,
                        "relative_l2": value / 10,
                        "norm_ratio": 0.5,
                        "cosine": None,
                    }
                    response = -1.0 if i == 0 else (0.0 if i == 1 else 1.0)
                    result["channels"][window][axis] = {
                        name: dict(
                            physical=1.0,
                            threshold=0.1,
                            informative=True,
                            forecast=response,
                            same_direction=response > 0,
                        )
                        for name in OBS
                    }
    model["sites"]["inherited"] = dict(status="physical_failed", reason="archived source failure")
    return model, physical


def get_row(rows, **matching):
    return next(row for row in rows if all(row[k] == v for k, v in matching.items()))


def test_failed_direction_base_independence_and_informative_sign_reversals():
    minus = independent.PAIRS["resp"][0]
    model, physical = fake_model("joint", 43, lambda *args: 4, missing=(2, "strict", minus), base_failure=True)
    directions, channels, attempts = report.metric_rows(model, physical)
    failed = get_row(directions, site="s2", backend="strict", window="first_three", direction="resp")
    assert failed["status"] == "model_failed"
    assert failed[report.MAIN] is None
    assert failed["zero_error"] == pytest.approx(10)
    successful = get_row(directions, site="s2", backend="signed", window="first_three", direction="resp")
    assert successful["base_status"] == "failed"
    assert successful["status"] == "ok"
    assert successful["cosine"] is None
    summary = get_row(report.direction_summary(directions), backend="strict", window="first_three", direction="resp")
    assert summary["planned"] == 8
    assert summary["physically_admitted"] == 7
    assert summary["available"] == 6
    assert summary["zero_error_n"] == 7
    assert summary["cosine_n"] == 0
    signs = get_row(
        report.channel_summary(channels), backend="strict", window="first_three", direction="resp", channel=OBS[0]
    )
    assert signs["physical_informative"] == 7
    assert signs["available_informative"] == 6
    assert signs["informative_reversal"] == 1
    assert signs["informative_zero"] == 1
    assert signs["informative_mismatch"] == 2
    assert len(attempts) == 8 * 13 * 2


def test_complete_pairs_separate_seeds_windows_and_entries():
    selected = report.kinds(True)
    directions = []
    for kind in selected:
        for seed in forecast.SEEDS:
            missing = (0, "signed", independent.PAIRS["resp"][0]) if kind == "joint" and seed == 71 else None

            def error(site, backend, window, axis):
                if kind == "historical":
                    return 6
                if kind == "grouped":
                    return 5
                if seed == 43 and backend == "strict" and window == "last_three" and axis == "alloc":
                    return 1 if site < 3 else 6
                return 4

            model, physical = fake_model(kind, seed, error, missing=missing)
            rows, _, _ = report.metric_rows(model, physical)
            directions.extend(rows)
    pairs = report.pair_summary(report.pair_sites(directions, selected))
    stable = report.stable_summary(pairs)
    assert get_row(stable, comparison="joint_vs_grouped", direction="vc_fixed")["stable"]
    fail = get_row(
        pairs,
        comparison="joint_vs_grouped",
        seed=43,
        backend="strict",
        window="last_three",
        direction="alloc",
    )
    assert fail["difference_mean"] < 0
    assert fail["improved"] == 3
    assert not fail["passed"]
    assert not get_row(stable, comparison="joint_vs_grouped", direction="alloc")["stable"]
    incomplete = get_row(
        pairs,
        comparison="joint_vs_historical",
        seed=71,
        backend="signed",
        window="first_three",
        direction="resp",
    )
    assert incomplete["common"] == 6
    assert incomplete["before_error_all_n"] == 7
    assert incomplete["after_error_all_n"] == 6
    assert not incomplete["passed"]
    assert not get_row(stable, comparison="joint_vs_historical", direction="resp")["stable"]
    assert get_row(stable, comparison="historical_vs_zero", direction="alloc")["stable"]
    assert not any("expand" in row["comparison"] for row in stable)
    with pytest.raises(ValueError, match="distinct"):
        report.stable_summary(pairs[:-1])
