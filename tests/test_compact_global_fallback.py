"""Only annual evidence after a stop, and no extrapolation to missing stations."""

import pytest

from research.compact_physics.global_validation import fallback


def tseries():
    return [dict(year=str(y), paper_mean_GPP="0") for y in range(1961, 2011)]


def test_last_year_and_no_positive_mean_are_different():
    slab = tseries()
    slab[-2]["paper_mean_GPP"] = 12
    last = fallback.later_years(slab, 2010)
    assert last["later_years"] == 0 and last["years_positive"] is None and last["all_later_means_zero"] is None
    zero = fallback.later_years(slab, 2009)
    assert zero["later_years"] == 1 and zero["years_positive"] == 0 and zero["all_later_means_zero"]
    slab[-1]["paper_mean_GPP"] = -0.1
    assert not fallback.later_years(slab, 2009)["all_later_means_zero"]
    mixed = fallback.later_years(slab, 2008)
    assert mixed["first_positive_annual_GPP"] == 2009 and mixed["years_negative"] == 1


def test_time_and_missing_are_not_silently_repaired():
    slab = tseries()
    with pytest.raises(ValueError):
        fallback.later_years(slab[::-1], 1995)
    with pytest.raises(ValueError):
        fallback.later_years(slab, 1960)
    slab[-1]["paper_mean_GPP"] = "nan"
    with pytest.raises(ValueError):
        fallback.later_years(slab, 1995)


def test_paired_and_geographic_contrasts_are_distinct():
    done = dict(
        status="completed",
        paper="True",
        paper_end_AGB=20,
        paper_end_BGB=10,
        compact_end_AGB=19,
        compact_end_BGB=11,
        action="annual_only",
        full_fields=0,
    )
    stop = dict(
        status="forcing_excluded",
        raw_snow=True,
        reason="first_air",
        paper_end_AGB=4,
        paper_end_BGB=2,
        action="isolate",
        full_fields=0,
        later_years=1,
        years_positive=1,
    )
    results = {r["cohort"]: r for r in fallback.report([done, stop])}
    cohort = results["status/completed"]
    assert cohort["paired_difference_AGB"] == -1 and cohort["composition_shift_AGB"] == 8
    assert cohort["unmatched_difference_AGB"] == 7 and cohort["paired_mae_BGB"] == 1
    assert results["stop/snow_input"]["with_positive_annual_GPP"] == 1
    assert "compact_mean_AGB" not in results["population"]
    assert "compact_mean_AGB" not in results["stopped"]
    assert "annual/False" not in results
    with pytest.raises(ValueError):
        fallback.report([done, dict(stop, raw_snow=False)])
