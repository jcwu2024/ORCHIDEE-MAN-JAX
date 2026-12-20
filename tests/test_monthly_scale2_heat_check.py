import numpy as np
import pytest

from research.monthly_coarse_graining import scale2_heat_check as check


def test_earliest_rejection_uses_strict_warm_limit_and_noleap_calendar():
    daily = np.full(365 * 2, 275.0)
    daily[365 + 59] = 274.10
    daily[-1] = np.nan
    states = np.full((48, 1, 32, 2), 275.0)
    states[1, 0, 0, 1] = 274.15
    states[1, 0, 2, 0] = 274.11
    states[2, 0, 1, 1] = 274.10
    states[3:] = np.nan
    event = check.crossing(daily, states, 274.15)
    assert event["date"] == "1964-03-01" and event["day_of_year"] == 60
    assert event["source_clock"] == 35040 + 424 * 48 + 2
    assert event["interval"] == 2 and event["minimum_K"] == 274.11
    assert event["affected"] == [dict(level=1, pft=14, K=274.15), dict(level=3, pft=1, K=274.11)]


def test_nonfinite_before_rejection_is_not_an_explanation():
    with pytest.raises(ValueError, match="nonfinite"):
        check.first_bad([275.0, np.nan, 272.0], 274.15)
    with pytest.raises(ValueError, match="no failed"):
        check.first_bad([275.0, 274.15001], 274.15)
