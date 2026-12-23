"""Bounded checks of D3 cumulative releases. No teacher arrays needed."""

import pytest

from research.monthly_coarse_graining import teacher_bulk_report as report


def row(site, base=True, extra=False, short=False):
    return dict(
        site=site,
        base="b" * 64 if base else None,
        extra="e" * 64 if extra else None,
        fit_last=1966 if short else 1995,
        inputs=None,
        failure=None,
    )


def test_incremental_planned_counts_and_time_cuts():
    expected = ((35, 11, 219), (58, 20, 370), (84, 20, 500))
    extra = set(report.design.selected_sites())
    for cohort, (n, additional, total) in zip(report.NAMES, expected, strict=True):
        sites = report.candidates(cohort)
        rows = [row(s, extra=s in extra, short=s in report.batch.accept.short_sites()) for s in sites]
        counts = report.tally(rows)
        assert (counts["base_sites"], counts["extra_sites"], counts["nominal_arms"]) == (n, additional, total)
        assert counts["accepted_arms"] == total
        assert counts["training_years"] == total * 35 - (32 * 29 if n > 35 else 0)
        assert counts["short_sites"] == (4 if n > 35 else 0)
    with pytest.raises(ValueError, match="cohort"):
        report.candidates("P4")


def test_failures_remain_in_denominators():
    x, y = report.design.selected_sites()[:2]
    rows = [row(x, base=False), row(y)]
    result = report.tally(rows)
    assert (result["failed_base"], result["unavailable_extra"]) == (1, 2)
    assert result["nominal_arms"] == 18 and result["accepted_arms"] == 5
    with pytest.raises(ValueError):
        report.tally([row(x, base=False, extra=True)])
    with pytest.raises(ValueError):
        report.tally([row(x), row(x)])
    with pytest.raises(ValueError):
        report.tally([row("021.0-111.0", extra=True)])


def test_publication_refuses_incomplete_or_unpinned_inputs(tmp_path):
    with pytest.raises(ValueError, match="external"):
        report.read(tmp_path, "P1", None)
    with pytest.raises(ValueError, match="batch"):
        report.read_batches(tmp_path, "P1")
    with pytest.raises(ValueError, match="missing"):
        report.release(tmp_path, "P1")


def test_failure_summary_no_claim_on_the_unfinished_arms():
    r = row(report.design.selected_sites()[0])
    r["failure"] = {"stage": "extra", "active": {"year": 1982, "arm": "alloc_minus"}, "reason": "bad\ncolumn"}
    out = report.summarize_site(r, "P1_train24")
    assert out["extra"] == 0 and out["base"] == 5 and out["reason"] == "bad column"
    assert out["year"] == 1982 and out["arm"] == "alloc_minus" and out["extra_planned"] == 4
