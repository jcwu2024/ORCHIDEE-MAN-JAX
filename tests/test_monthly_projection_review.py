"""Synthetic checks of nominal observations, daily error bookkeeping and cohort denominators."""

from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_inverse, shared_transfer
from research.monthly_coarse_graining import projection_review as review
from research.monthly_coarse_graining.compact_score import metrics


def test_base_three_year_observation_rms_and_six_year_totals():
    ref = np.broadcast_to([2.0, 1.25, 10.0, 20.0, 0.5, 0.25], (review.DAYS, 6)).copy()
    pred = ref.copy()
    pred[:1095, 0] += 0.2  # Two nominal GPP standard deviations in each month.
    pred[:1095, 2] += 1.0  # Two nominal stock standard deviations each year.
    pred[1095:, 0] += 0.4  # Outside the three-year nominal score.
    d = review.base_metrics(ref, pred, metrics(ref, pred))
    row = d["rms_by_channel"]
    assert row == pytest.approx(dict(mean_GPP=2, mean_autotrophic_respiration=0, end_AGB=2, end_BGB=0))
    expected = (shared_transfer.project(pred[:1095]) - shared_transfer.project(ref[:1095])) / daily_inverse.normalize(
        shared_transfer.project(ref[:1095])
    )
    assert d["rms_in_sigma"] == pytest.approx(np.sqrt(np.mean(expected**2)))
    assert d["six_year"]["GPP"]["difference"] == pytest.approx(657)
    assert d["six_year"]["GPP"]["percent"] == pytest.approx(15)
    assert d["six_year"]["AGB"]["difference"] == 0  # Stock uses the six-year endpoint.
    assert d["gpp_daily"]["abs_fraction_of_physical_sum"] == pytest.approx(0.15)
    assert d["gpp_daily"]["mean_bias"] == pytest.approx(0.3)


def test_exact_zero_confusion_and_partial_base_summary():
    ref = np.zeros((review.DAYS, 6))
    pred = ref.copy()
    ref[:4, 0] = [0.0, 2.0, 3.0, 4.0]
    pred[:4, 0] = [1.0, 0.0, 5.0, 4.0]
    base = review.base_metrics(ref, pred, metrics(ref, pred))
    d = base["gpp_daily"]
    assert base["zeros"] == dict(
        physical_zeros=2187, predicted_zeros=2187, missed_zeros=1, false_zeros=1, true_zeros=2186
    )
    assert d["absolute_sum"] == 5
    assert d["missed_zero_abs_fraction"] == pytest.approx(1 / 5)
    assert d["false_zero_abs_fraction"] == pytest.approx(2 / 5)
    assert d["both_nonzero_abs_fraction"] == pytest.approx(2 / 5)
    assert base["six_year"]["NPP"]["percent"] is None

    clean = review.base_metrics(ref, ref, metrics(ref, ref))
    assert clean["gpp_daily"]["missed_zero_abs_fraction"] is None
    sites = {
        "full": dict(status="ok", base=base),
        "partial": dict(status="model_failed", base=clean),
        "failed": dict(status="physical_failed", reason="test"),
    }
    report = review.summarize_base(sites)
    assert report["planned"] == 3 and report["available"] == 2 and report["complete"] == 1
    assert report["site_ids"] == ["full", "partial"]
    assert report["zeros"]["missed_zeros"] == 1
    assert report["gpp_daily"]["absolute_sum"]["mean"] == 2.5
    assert report["gpp_daily"]["missed_zero_abs_fraction"]["n"] == 1
    assert report["six_year"]["NPP"]["percent"]["n"] == 0


def test_forbidden_groups_rejected_before_paths_are_read():
    for group in ("test", "confirmation", "unknown"):
        with pytest.raises(ValueError, match="train/validation"):
            review.evaluate(Path("missing-panel"), Path("missing-report"), group, {"test": True})
