"""C1 year weighting and retained scientific failures."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_summary as review


def trajectory(reference, predicted):
    periods = [
        dict(
            first_year=y,
            last_year=y,
            days=365,
            physical=dict(zip(review.OBS, a, strict=True)),
            predicted=dict(zip(review.OBS, b, strict=True)),
        )
        for y, a, b in zip(review.YEARS, reference, predicted, strict=True)
    ]
    return dict(
        status="ok",
        readback="verified",
        raw_status="ok",
        closure=dict(live_gC=1e-13, npp_gC=0.0),
        last_clock=876000,
        periods=dict(annual=periods),
    )


def test_annual_stock_errors_do_not_cancel_in_mae():
    ref = np.ones((48, 6))
    model = ref.copy()
    model[:24, 2] = 7
    model[24:, 2] += np.tile([-1.0, 1.0], 12)
    model[24:, 3] += 2.0
    rows = list(review.site_records(dict(site="test"), ref, model))
    stocks = {r["variable"]: r for r in rows if r["window"] == "future24"}
    assert stocks["AGB"]["mae"] == stocks["AGB"]["end_error"] == 1
    assert stocks["AGB"]["bias"] == stocks["AGB"]["abs_bias"] == 0
    assert stocks["AGB"]["above"] == stocks["AGB"]["below"] == 12
    assert stocks["BGB"]["rmse"] == stocks["BGB"]["abs_bias"] == 2
    assert next(r for r in rows if r["window"] == "past24" and r["variable"] == "AGB")["mae"] == 6


def test_reject_wrong_annual_source_and_calendar():
    ref = np.ones((48, 6))
    entry = trajectory(ref, ref)
    np.testing.assert_array_equal(review.values(entry, ref), ref)
    with pytest.raises(AssertionError):
        review.values(entry, ref + 2e-8)
    entry["periods"]["annual"][5]["days"] = 364
    with pytest.raises(ValueError, match="calendar"):
        review.values(entry, ref)


def test_groups_follow_original_design():
    assert review.group_for("original", review.read.LONG.MAIN[0], "main", 24) == "old8"
    assert review.group_for("original", "a", "transfer", 6) == "short4"
    assert review.group_for("extra", "a", "added", 6) == review.group_for("extra", "a", "added", 24) == "expanded"
    with pytest.raises(ValueError, match="outside"):
        review.group_for("dev48", review.cross.SITES[0], "development", 6)
    with pytest.raises(ValueError, match="remain short"):
        review.group_for("original", "a", "transfer", 24)


def test_unequal_model_coverage_keeps_every_planned_slot():
    ref = np.ones((48, 6))
    sites = review.cross.SITES
    ok = trajectory(ref, ref)
    fail = dict(status="failed", raw_status="failed", readback="verified", reason="model")
    rows = {
        s: dict(
            status="ok",
            readback="verified",
            role="development",
            physical_annual=ref,
            backends=dict(strict=fail if s == sites[0] else ok, signed=ok),
        )
        for s in sites[:-1]
    }
    rows[sites[-1]] = dict(
        status="physical_failed",
        raw_status="physical_failed",
        role="development",
        readback="verified_absence",
        physical=dict(reason="old"),
    )
    proof = dict(rehash=True, training_windows=dict.fromkeys(range(58), 6), counts=dict(strict=6, signed=7))
    t = review.long_tables("m96x20", 43, "dev48", rows, proof)
    assert len(t["attempts"]) == 16 and len(t["annual"]) == 13 * 48
    assert t["attempts"][0]["reason"] == "model" and t["attempts"][-1]["reason"] == "old"
    assert all(r["train_years"] == 0 for r in t["periods"])
    assert not any(r["site"] == sites[0] and r["backend"] == "strict" for r in t["annual"])
    proof["rehash"] = False
    with pytest.raises(ValueError, match="independent"):
        review.long_tables("m96x20", 43, "dev48", rows, proof)
