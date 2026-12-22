from copy import deepcopy
from pathlib import Path

import pytest

from research.monthly_coarse_graining import bridge_expand_times as trial
from research.monthly_coarse_graining import window_long as long


def teacher_rows():
    transfer = [dict(site=f"transfer-{i}", rank=i, status="admitted", physical_verified=True) for i in range(1, 5)]
    additions = []
    for rank in range(5, 17):
        site = f"addition-{rank}"
        attempt = f"sites/{site}/attempt-01"
        row = dict(site=site, rank=rank, status="physical_failed", physical_verified=False)
        if rank <= 9:
            row.update(
                status="admitted",
                physical_verified=True,
                attempt=attempt,
                input=attempt,
                physical_attempt=attempt,
                control={"last_clock": long.END_CLOCK},
                arms=dict.fromkeys(trial.weak_directions.FIT_ARMS, "label"),
                arm_status=dict.fromkeys(trial.weak_directions.FIT_ARMS, "admitted"),
                case="case",
                physical_case="case",
            )
        elif rank <= 12:
            # The long BASE of an earlier attempt survived a failed five-arm label run.
            row.update(physical_verified=True, physical_attempt=attempt, control={"last_clock": long.END_CLOCK})
        additions.append(row)
    plan = dict(transfer=[r["site"] for r in transfer], order=[r["site"] for r in additions])
    return plan, transfer, additions


def test_cohort_keeps_all_slots_and_physical_only_separate():
    plan, transfer, additions = teacher_rows()
    sites = trial.cohort(plan, transfer, additions)
    assert [r["rank"] for r in sites.values()] == list(range(1, 17))
    assert [r["group"] for r in sites.values()] == (
        ["transfer"] * 4 + ["added"] * 5 + ["other_control"] * 3 + ["unavailable"] * 4
    )
    assert sites[additions[5]["site"]]["physical_verified"]
    assert sites[additions[5]["site"]]["teacher_status"] == "physical_failed"
    assert sites[additions[5]["site"]]["row_sha"] == trial.row_digest(additions[5])
    for change in (
        {"rank": 100},
        {"arms": {"base": "only one"}},
        {"physical_attempt": "wrong_attempt"},
        {"case": "different_case"},
    ):
        bad = deepcopy(additions)
        bad[0].update(change)
        with pytest.raises(ValueError):
            trial.cohort(plan, transfer, bad)


def test_only_admitted_added_sites_get_24_years_in_expanded_fit():
    plan, transfer, additions = teacher_rows()
    sites = trial.cohort(plan, transfer, additions)
    active = list(long.MAIN) + list(sites) + [f"filler-{i}" for i in range(58 - len(long.MAIN) - len(sites))]
    meta = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        completed=1450,
        control=False,
        network=trial.seed_assess.network("m48", 43),
        parameters=trial.seed_assess.COUNTS["m48"],
        physics=long.long_panel.PHYSICS,
        arms=list(trial.weak_directions.FIT_ARMS),
        roster={"group": "train", "rows": [{"site": s, "status": "admitted"} for s in active]},
        contract={"seed": 43, "years": {s: 24 if s in long.MAIN else 6 for s in active}},
    )
    trial.validate_windows(meta, "historical", 43, sites)
    with pytest.raises(ValueError):
        trial.validate_windows(meta, "expand", 43, sites)
    meta["objective"] = "expand"
    meta["contract"]["protocol"] = trial.study.PROTOCOL
    for s, r in sites.items():
        if r["group"] == "added":
            meta["contract"]["years"][s] = 24
    trial.validate_windows(meta, "expand", 43, sites)
    physical_only = next(s for s, r in sites.items() if r["group"] == "other_control")
    meta["contract"]["years"][physical_only] = 24
    with pytest.raises(ValueError):
        trial.validate_windows(meta, "expand", 43, sites)


def test_physical_attempt_stays_at_exact_site_folder(tmp_path):
    row = dict(physical_attempt="sites/abc/attempt-02")
    assert trial.attempt_path(tmp_path, "abc", row) == tmp_path / "sites" / "abc" / "attempt-02"
    for bad in ("sites/def/attempt-02", "sites/abc/attempt-no", "../elsewhere/attempt-01", str(tmp_path)):
        with pytest.raises(ValueError):
            trial.attempt_path(tmp_path, "abc", dict(physical_attempt=bad))


def test_readback_failure_retains_raw_forecast_attempts(monkeypatch, tmp_path):
    monkeypatch.setattr(trial, "load_input", lambda *a: ("case", "target", {"receipt": "physical"}))
    raw = dict(status="model_failed", backends={"strict": {"status": "failed"}, "signed": {"status": "ok"}})
    monkeypatch.setattr(trial.long, "evaluate", lambda *a: dict(raw))

    def fail(*args):
        raise ValueError("raw readback failed")

    monkeypatch.setattr(trial.original, "readback_site", fail)
    item = trial.evaluate_site(Path("root"), {}, "site", {}, {}, tmp_path)
    assert item["status"] == "verification_failed"
    assert item["forecast_status"] == "model_failed"
    assert item["backends"] == raw["backends"]
    assert "raw readback failed" in item["verification_reason"]
    assert trial.prior_to_verification(item)["status"] == "model_failed"
    assert item["status"] == "verification_failed"


def test_zero_change_accepts_exact_historical_failure_without_filling_it(monkeypatch, tmp_path):
    old = {
        "strict": (None, None, dict(status="failed", reason="negative GPP")),
        "signed": ("daily", "end", dict(status="ok", periods={"T": 0.1})),
    }
    physical = {"receipt": "physical"}
    previous = (
        tmp_path,
        {"sites": {"site": {"physical": physical, "backends": {k: v[2] for k, v in old.items()}}}},
        "prior",
    )
    monkeypatch.setattr(trial.original, "readback_site", lambda *a: old)
    monkeypatch.setattr(
        trial.weak_directions,
        "repeat_check",
        lambda folder, backend, arm, before, current: dict(passed=before == current[2]),
    )
    checks = trial.repeat_b1(previous, "site", "case", "target", physical, old)
    assert checks["passed"] and checks["checks"]["strict"]["passed"]
    changed = dict(old, strict=(None, None, dict(status="failed", reason="different clock")))
    assert not trial.repeat_b1(previous, "site", "case", "target", physical, changed)["passed"]


def test_no_physical_truth_does_not_call_forecast(monkeypatch, tmp_path):
    monkeypatch.setattr(trial, "load_input", lambda *args: (None, None, {"status": "physical_failed"}))

    def unexpected(*args):
        raise AssertionError("unavailable physical input should not start a prediction")

    monkeypatch.setattr(trial.long, "evaluate", unexpected)
    item = trial.evaluate_site(Path("root"), {}, "site", {}, {}, tmp_path)
    assert item == {"status": "physical_unavailable", "physical": {"status": "physical_failed"}}
