"""Synthetic B18 axis, teacher roster and target-free forecasting checks."""

import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_weak as study
from research.monthly_coarse_graining import independent_response as independent


def roster():
    new = [f"new-{i:02}" for i in range(46)]
    legacy = [f"old-{i}" for i in range(7)]
    selection = dict(new=new, diagnostic=new[:8], fit=new[8:], legacy=legacy)
    entries = [(dict(status="admitted"), dict(site=site, status="admitted")) for site in legacy]
    entries.append((dict(status="failed", reason="upstream"), dict(site=study.OLD_FAILURE, status="failed")))
    teachers = {
        site: dict(status="admitted" if i != 1 else "physical_failed", role="diagnostic" if i < 8 else "fit")
        for i, site in enumerate(new)
    }
    return selection, entries, teachers


def test_frozen_groups_and_exact_eleven_arms():
    assert study.protocol_digest() == study.PLAN_SHA
    assert len(study.ARMS) == 11
    assert set(study.PAIRS) == {"vc_fixed", "resp", "alloc", "residence", "slow_joint"}
    assert set(study.ARMS) == {"base", *(arm for minus, plus, _ in study.PAIRS.values() for arm in (minus, plus))}
    assert all("linked" not in arm for arm in study.ARMS)
    assert study.forecast_path(study.ROOT, "joint", 71) == study.ROOT / study.BASE / "weak/joint/71"
    with pytest.raises(ValueError):
        study.forecast_path(study.ROOT, "historical", 43)
    selected, entries, teacher = roster()
    groups = study.group_rosters(selected, entries, teacher)
    assert {k: len(v) for k, v in groups.items()} == study.GROUPS
    assert groups["legacy"][-1] == study.OLD_FAILURE
    assert groups["diagnostic"] == selected["diagnostic"]
    assert groups["training"] == selected["fit"]
    bad = copy.deepcopy(selected)
    bad["fit"][0] = bad["diagnostic"][0]
    with pytest.raises(ValueError, match="frozen groups"):
        study.group_rosters(bad, entries, teacher)
    bad = dict(teacher)
    bad.pop(selected["new"][0])
    with pytest.raises(ValueError):
        study.group_rosters(selected, entries, bad)


def test_half_contrast_identical_b16_formula_on_restricted_arms(monkeypatch):
    actual = {arm: np.zeros(78) for arm in study.ARMS}
    predicted = {arm: np.zeros(78) for arm in study.ARMS if arm != "base"}
    for minus, plus, _ in study.PAIRS.values():
        actual[minus] = -np.ones(78)
        actual[plus] = np.ones(78)
    predicted.pop("resp_minus")
    sigma = np.full(78, 2.0)
    monkeypatch.setattr(independent, "project", lambda values, **_: dict.fromkeys(independent.WINDOWS, values))
    monkeypatch.setattr(independent, "normalize", lambda _: sigma)
    monkeypatch.setattr(study.training_secants, "channel_responses", lambda *_: {})
    result, archive = study.metrics(actual, predicted)
    assert result["status"] == "model_failed"
    for window in independent.WINDOWS:
        central = result["central"][window]
        assert "resp" not in central
        assert "resp" in result["physical_norm"][window]
        for axis, center in central.items():
            h = study.PAIRS[axis][2]
            error = np.sqrt(78) / 2
            assert center[study.MAIN] == pytest.approx(error)
            assert center["weighted_l2_error"] == pytest.approx(error / h)
            assert center["physical_norm"] * h == pytest.approx(error)
            assert center["relative_l2"] == pytest.approx(1.0)
            assert center["norm_ratio"] == 0
            assert center["cosine"] is None
        assert archive[window + ".sigma"].shape == (78,)
    assert not any("linked" in key for key in archive)
    assert "forecast.daily.base" not in archive
    with pytest.raises(ValueError, match="configured"):
        study.metrics(actual, {"linked_plus": np.zeros(78)})


def test_forecast_attempts_all_and_only_eleven_from_same_case(tmp_path, monkeypatch):
    calls = []
    case = object()

    def intervene(original, arm):
        assert original is case
        return original, arm, {"parameters": arm, "arjv": 1.5}

    def attempt(predictor, original, arm):
        assert original is case
        calls.append((predictor, arm))
        return None, None, dict(status="failed", reason="synthetic model failure")

    monkeypatch.setattr(study.training_secants, "intervention", intervene)
    monkeypatch.setattr(study.weak, "attempt", attempt)
    pred, attempts, configs = study.evaluate_forecasts(case, dict(strict="strict", signed="signed"), tmp_path)
    assert calls == [(backend, arm) for arm in study.ARMS for backend in study.BACKENDS]
    assert list(attempts) == list(configs) == list(study.ARMS)
    assert all(a["comparison"]["status"] == "both_failed" for a in attempts.values())
    assert pred == dict(strict={}, signed={})
    assert all(not list((tmp_path / backend).iterdir()) for backend in study.BACKENDS)
