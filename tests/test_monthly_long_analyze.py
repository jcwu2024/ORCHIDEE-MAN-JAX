import json

import numpy as np
import pytest

from research.monthly_coarse_graining import long_analyze as audit
from research.monthly_coarse_graining import long_panel


def annual(year, ref=1.0, pred=1.1):
    physical = {name: ref * 365 if name in audit.FLUX else ref * year for name in audit.OBS}
    predicted = {name: pred * 365 if name in audit.FLUX else pred * year for name in audit.OBS}
    return dict(
        first_year=year,
        last_year=year,
        days=365,
        physical=physical,
        predicted=predicted,
        error={name: predicted[name] - physical[name] for name in audit.OBS},
        zero=dict(physical=3, predicted=4, difference=1, mismatches=3, false_zero=2, missed_zero=1, denominator=365),
    )


def test_period_sums_flux_and_uses_only_final_stock():
    rows = [annual(1963), annual(1964, ref=2, pred=3)]
    result = audit.period(rows)
    assert result["physical"]["GPP"] == 1095
    assert result["physical"]["AGB"] == 2 * 1964
    assert result["predicted"]["AGB"] == 3 * 1964
    assert result["zero"]["physical"] == 6
    assert result["zero"]["true_zero"] == 4
    assert result["zero"]["false_zero"] == 4 and result["zero"]["missed_zero"] == 2
    assert result["relative_percent"]["GPP"] == pytest.approx((1.1 + 3 - 3) / 3 * 100)


def test_missing_and_negative_denominators_are_explicit():
    assert audit.relative(2.0, 0.0) is None
    assert audit.relative(-1.0, -2.0) == -50.0
    stats = audit.distribution([None, 10.0, 20.0])
    assert stats["n"] == 2 and stats["missing"] == 1 and stats["median"] == 15.0
    assert audit.slope([1963, 1964, 1965], [1.0, None, 5.0])["per_year"] == pytest.approx(2.0)


def test_twenty_year_fallback_does_not_invent_late_windows():
    rows = [annual(y) for y in range(1963, 1983)]
    windows = audit.windows(rows, {"complete": True, "known_through_year": 1968})
    assert not windows["first24"]["available"] and not windows["years7to24"]["available"]
    assert not windows["second24"]["available"]
    assert windows["first6"]["training_exposure"] == "within_training_horizon"
    assert windows["last6"]["first_year"] == 1977 and windows["last6"]["last_year"] == 1982
    assert windows["last6"]["training_exposure"] == "after_training_horizon"
    assert (
        audit.windows(rows, {"complete": False, "known_through_year": 1968})["last6"]["training_exposure"] == "unknown"
    )


def test_zero_accounting_and_dates_reject_inconsistent_evidence():
    row = annual(1963)
    audit.validate_zero(row["zero"], 365)
    broken = dict(row["zero"], missed_zero=2)
    with pytest.raises(ValueError, match="zero accounting"):
        audit.validate_zero(broken, 365)
    with pytest.raises(ValueError, match="nonconsecutive"):
        audit.period([annual(1963), annual(1965)])


def test_training_ancestry_checks_digest_and_missing_link(tmp_path):
    first, last = tmp_path / "first", tmp_path / "last"
    first.mkdir()
    last.mkdir()
    (first / "weights.npz").write_bytes(b"checkpoint")
    weight_sha = long_panel.file_sha(first / "weights.npz")
    network = {"width": 24}
    (first / "run.json").write_text(
        json.dumps(
            dict(
                days=2190,
                kind="pre",
                starting=None,
                command=[],
                network=network,
                checkpoints={"5": {"file": "weights.npz", "sha": weight_sha}},
            )
        )
    )
    starting = {"report": long_panel.file_sha(first / "run.json"), "step": 5, "weights": weight_sha, "network": network}
    (last / "run.json").write_text(
        json.dumps(dict(days=8760, kind="joint", starting=starting, command=["--fit", str(first)]))
    )
    result = audit.exposure(last)
    assert result["complete"] and result["known_through_year"] == 1986 and len(result["chain"]) == 2
    (first / "weights.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights SHA"):
        audit.exposure(last)
    (first / "weights.npz").write_bytes(b"checkpoint")
    (first / "run.json").write_text(json.dumps(dict(days=365, kind="pre", starting=None, command=[])))
    with pytest.raises(ValueError, match="ancestor SHA"):
        audit.exposure(last)
    (last / "run.json").write_text(json.dumps(dict(days=2190, kind="joint", starting=starting, command=[])))
    assert not audit.exposure(last)["complete"]


def test_validation_or_test_completion_is_rejected_before_loading(tmp_path):
    (tmp_path / "complete.json").write_text(json.dumps(dict(group="test", run="unused")))
    with pytest.raises(ValueError, match="training-only completion"):
        audit.source_report(tmp_path, tmp_path)


def test_common_summary_retains_four_site_denominator():
    rows = [annual(y) for y in range(1963, 2011)]
    model = {s: {"status": "physical_failed"} for s in long_panel.SITES}
    for site in long_panel.SITES[:2]:
        model[site] = dict(
            status="ok",
            windows=audit.windows(rows, {"complete": True, "known_through_year": 1968}),
            annual=[
                dict(
                    year=r["first_year"],
                    relative_percent={k: audit.relative(r["predicted"][k], r["physical"][k]) for k in audit.OBS},
                )
                for r in rows
            ],
        )
    summary = audit.aggregate(model, list(long_panel.SITES[:2]), "first24")
    assert summary["planned"] == 4 and summary["cohort"] == summary["available"] == 2
    assert summary["excluded"][long_panel.SITES[2]] == "physical_failed"
    assert summary["zero"]["denominator"] == 2 * 24 * 365
    assert summary["variables"]["GPP"]["annual_percent_distribution"]["n"] == 48


def test_physical_control_check_detects_changed_annual_series():
    n = 20 * 365
    obs = np.ones((n, 6))
    physical = dict(obs=obs, clock=long_panel.CLOCK + 48 * np.arange(1, n + 1))
    annual_rows = []
    for y in range(1963, 1983):
        row = annual(y, ref=1, pred=1)
        row["physical"]["AGB"] = row["physical"]["BGB"] = 1.0
        row["predicted"]["AGB"] = row["predicted"]["BGB"] = 1.0
        row["error"] = {k: 0.0 for k in audit.OBS}
        row["zero"] = dict(
            physical=0, predicted=0, difference=0, mismatches=0, false_zero=0, missed_zero=0, denominator=365
        )
        annual_rows.append(row)
    periods = dict(annual=annual_rows)
    for key, a, b in (("full", 0, 20), ("first6", 0, 6), ("year7_onward", 6, 20), ("last6", 14, 20)):
        v = audit.period(annual_rows[a:b])
        periods[key] = dict(
            first_year=v["first_year"],
            last_year=v["last_year"],
            days=v["days"],
            physical=v["physical"],
            predicted=v["predicted"],
            error=v["difference"],
            zero={**v["zero"], "difference": v["zero"]["predicted"] - v["zero"]["physical"]},
        )
    entry = dict(years=20, days=n, periods=periods)
    assert audit.validate_annual(entry, physical) == annual_rows
    entry["periods"]["annual"][0]["physical"]["GPP"] += 1
    with pytest.raises(ValueError, match="physical 1963/GPP"):
        audit.validate_annual(entry, physical)
