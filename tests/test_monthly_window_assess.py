from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import shared_score
from research.monthly_coarse_graining import window_assess as assess


def observations():
    i = np.arange(2190) / 2190
    baseline = np.column_stack((2 + i, 1 + i, 10 + i, 4 + i, 0.7 + i, 0.3 + i))
    return {arm: baseline * factor for arm, factor in zip(assess.ARMS, (1.0, 0.9, 1.15), strict=True)}


def receipt(ok=True):
    if not ok:
        return dict(status="failed", reason="example")
    return dict(status="ok", closure=dict(live_gC=0.0, npp_gC=1e-12), negative=[])


def test_official_score_and_shared_scale_base_error():
    actual = observations()
    predicted = {arm: v + 0.2 for arm, v in actual.items()}
    attempts = {arm: receipt() for arm in assess.ARMS}
    result = assess.score_entry(actual, predicted, attempts)
    official = shared_score.score(actual, predicted)
    assert result["status"] == "ok"
    assert result["score"] == official
    assert result["B"] == pytest.approx(np.mean(list(official["trajectory"]["base"].values())))
    assert result["base"]["shared_scale_error"] == official["trajectory"]["base"]
    assert all("diagnostics" in r for r in attempts.values())
    assert official["D"] < 1e-14


def test_partial_base_and_complete_site_denominators():
    actual = observations()
    predicted = {arm: v + 0.1 for arm, v in actual.items()}
    complete = assess.score_entry(actual, predicted, {arm: receipt() for arm in assess.ARMS})
    partial = assess.score_entry(actual, {"base": actual["base"]}, {arm: receipt(arm == "base") for arm in assess.ARMS})
    assert partial["status"] == "model_failed" and "score" not in partial and partial["B"] == 0
    summary = assess.backend_summary({"one": complete, "two": partial, "excluded": {"status": "physical_excluded"}})
    assert summary["planned"] == 3 and summary["successful"] == 1
    assert summary["B"]["n"] == 1
    assert summary["base_summary"]["B"]["n"] == 2
    assert summary["base_summary"]["B"]["mean"] == pytest.approx(complete["B"] / 2)
    assert summary["channel_summary"]["response"]["GPP"]["n"] == 1
    assert summary["execution"]["attempted_arms"] == 6
    assert summary["execution"]["failed_arms"] == 2


def successful(values):
    return (
        dict(obs=values, clock=np.array([48, 96])),
        {"column.clock": np.array(96)},
        receipt(),
    )


def test_signed_comparison_preserves_clock_and_all_observation_signs():
    x = np.ones((2, 6), dtype=np.float64)
    x[0, 1] = 1e-10
    left = successful(x)
    right = successful(x.copy())
    result = assess.compare(left, right)
    assert result["passed"] and result["clock_match"]
    assert not any(result["observation_sign_mismatches"].values())
    right[0]["obs"][0, 1] = -1e-10
    result = assess.compare(left, right)
    assert not result["passed"]
    assert result["max_abs"] < 1e-8
    assert result["observation_sign_mismatches"]["NPP"] == 1


def test_supplemental_signed_failure_and_recovery_are_reported():
    x = np.ones((2, 6), dtype=np.float64)
    x[0, 0] = -0.1
    record = dict(status="failed", reason="JaxRuntimeError: unsupported plant transition at 48 gpp=-0.1")
    result = assess.compare((None, None, record), successful(x))
    assert result["status"] == "strict_failed_signed_ok" and result["negative_recovered"]
    assert result["negative_days"] == 1


def test_summary_keeps_common_sites_and_negative_counts():
    actual = observations()
    complete = assess.score_entry(actual, actual, {arm: receipt() for arm in assess.ARMS})
    partial = assess.score_entry(actual, {}, {arm: receipt(False) for arm in assess.ARMS})
    signed = assess.score_entry(actual, actual, {arm: receipt() for arm in assess.ARMS})
    signed["arms"]["base"]["negative"] = [{"clock": 48, "gpp": -0.1}]
    failed_signed = assess.compare(
        (None, None, dict(status="failed", reason="unsupported plant transition at 48 gpp=-0.1")),
        successful(np.column_stack(([-0.1, 1.0], np.ones((2, 5))))),
    )
    overlap = assess.compare(successful(np.ones((2, 6))), successful(np.ones((2, 6))))
    cases = {
        "both": dict(strict=complete, signed=complete, comparison={"base": overlap}),
        "signed": dict(strict=partial, signed=signed, comparison={"base": failed_signed}),
        "excluded": {backend: {"status": "physical_excluded"} for backend in assess.BACKENDS},
    }
    summary = assess.summarize(cases)
    assert summary["common"]["sites"] == ["both"]
    assert summary["strict"]["successful"] == 1 and summary["signed"]["successful"] == 2
    assert summary["comparison"]["negative_recovered"] == 1
    assert summary["comparison"]["signed_negative_days"] == 1


def test_extended_has_no_historical_read():
    assert assess.historical_reports(None, None, None, "extended") == {}


def test_forecasts_use_independent_case_and_exact_multipliers(tmp_path, monkeypatch):
    case = SimpleNamespace(params=np.array([2.0, 3.0, 4.0, 5.0]))
    row = dict(site="mock", arms={arm: "ignored" for arm in assess.ARMS})
    calls = []

    def attempt(predictor, initial, params):
        assert initial is case
        calls.append((predictor, params.copy()))
        return successful(np.ones((2, 6)))

    monkeypatch.setattr(assess.weak_directions, "attempt", attempt)
    monkeypatch.setattr(assess.weak_directions, "persist", lambda *a: None)
    receipts, predicted, comparison = assess.forecasts(
        case, row, {"strict": "strict", "signed": "signed"}, tmp_path, {}
    )
    for i, arm in enumerate(assess.ARMS):
        for backend, (name, params) in zip(assess.BACKENDS, calls[2 * i : 2 * i + 2], strict=True):
            assert backend == name
            np.testing.assert_array_equal(params, case.params * assess.MULTIPLIERS[arm])
            assert receipts[backend][arm]["status"] == "ok" and arm in predicted[backend]
        assert comparison[arm]["passed"]
