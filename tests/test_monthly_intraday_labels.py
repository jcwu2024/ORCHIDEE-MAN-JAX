"""Unit, day and month checks on artificial rain records."""

import numpy as np
import pytest

from research.monthly_coarse_graining import intraday_labels as study


def archive(steps):
    legacy = steps.sum(1) * 1800
    means, season = study.response_timing.rainfall_seasons(legacy)
    return dict(precipitation=legacy[None], climatology=means[None], season=season[None])


def test_direct_daily_sum_and_original_season_classification():
    rain = np.zeros((2190, 48))
    rain[:, 21] = study.response_timing.MONTHS + 0.25
    rain[:, 20] = 0.75
    old = archive(rain)
    daily, means, season, changes = study.forcing_rain(rain, old, 0)
    np.testing.assert_array_equal(daily, study.response_timing.MONTHS + 1)
    np.testing.assert_array_equal(means, np.arange(1, 13))
    np.testing.assert_array_equal(season, old["season"][0])
    assert changes == 0


@pytest.mark.parametrize("field", ["precipitation", "climatology", "season"])
def test_inconsistent_source_records_are_refused(field):
    rain = np.zeros((2190, 48))
    old = archive(rain)
    old[field][0, 0] += 1
    with pytest.raises(AssertionError):
        study.forcing_rain(rain, old, 0)
