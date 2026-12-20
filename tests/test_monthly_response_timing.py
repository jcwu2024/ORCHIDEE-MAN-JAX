import numpy as np
import pytest

from research.monthly_coarse_graining import response_timing as timing


def test_paired_error_removes_bias_but_retains_response_mismatch():
    physical = np.zeros((2, 5, 5, 2))
    physical[:, 1:, :, :] = 2.0
    prediction = physical + 5.0
    prediction[:, 2, :, 0] += 1.0
    scales = np.array([[1.0, 2.0], [2.0, 4.0]])
    error, ref, hybrid, base = timing.paired(physical, prediction, scales)
    np.testing.assert_allclose(ref[:, 0, :, 0], np.repeat([[2.0], [1.0]], 5, axis=1))
    np.testing.assert_allclose(error[:, 1, :, 0], np.repeat([[1.0], [0.5]], 5, axis=1))
    np.testing.assert_array_equal(error[:, [0, 2, 3]], 0.0)
    np.testing.assert_allclose(hybrid - ref, error)
    np.testing.assert_allclose(base[:, 0, :], 5 / scales)


def test_scale_protocol_and_daily_floor():
    base = np.zeros((timing.DAYS, len(timing.METRICS)))
    base[:, 0] = 4.0
    base[:, 6] = 0.1
    s = timing.scale(base)
    assert s[0] == pytest.approx(4.0)
    assert s[6] == pytest.approx(0.1)
    assert s[7] == pytest.approx(0.001)
    assert s[9] == pytest.approx(1.0)


def test_persistent_onset_and_full_window():
    series = np.zeros((1, 1, 12, 1))
    series[:, :, 2:5] = 2.0
    series[:, :, 6:] = 2.0
    ew = timing.trailing_rms(series, window=2).squeeze()
    assert np.isnan(ew[0])
    np.testing.assert_allclose(ew[2:6], [np.sqrt(2), 2, 2, np.sqrt(2)])
    assert timing.persistent_onset(ew, 1.9, persist=3) == (8, 10)
    assert timing.persistent_onset(ew, 2.1, persist=2) == (None, None)
    assert timing.persistent_onset(ew, 1.9, persist=20) == (None, None)


def test_climatology_ties_use_month_and_period_days():
    means, mask = timing.rainfall_seasons(np.ones(timing.DAYS))
    np.testing.assert_array_equal(means, 1.0)
    np.testing.assert_array_equal(mask[timing.MONTHS < 4], -1)
    np.testing.assert_array_equal(mask[(timing.MONTHS >= 4) & (timing.MONTHS < 8)], 0)
    np.testing.assert_array_equal(mask[timing.MONTHS >= 8], 1)
    periods = dict(((a, b), c) for a, b, c in timing.period_select(mask[None]))
    assert periods[("month", "1963-02")].sum() == 28
    assert periods[("month", "1968-12")].sum() == 31
    assert periods[("year", "1964")].sum() == 365
    assert periods[("season", "wet")].sum() > 0


def test_cohort_summary_equal_arm_and_site():
    values = np.array([[0.0, 1, 2, 3], [4.0, 5, 6, 7]])
    q = timing.site_quantiles(timing.cohort_values(values))
    np.testing.assert_allclose(q[-1], [3.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(q[0], [2.0, 1.0, 2.0, 3.0])


def test_period_summary_separate_signed_and_rms():
    n = len(timing.METRICS)
    error = np.zeros((1, 4, timing.DAYS, n))
    error[:, :, ::2] = -1
    error[:, :, 1::2] = 1
    one = np.ones_like(error)
    base = np.ones((1, timing.DAYS, n)) * 5
    seasons = timing.rainfall_seasons(np.ones(timing.DAYS))[1][None]
    rows = timing.period_rows(error, one, one + error, base, seasons)
    row = next(r for r in rows if r["period"] == "all" and r["group"] == "all_perturbations" and r["metric"] == "GPP")
    assert row["error_rms_median"] == pytest.approx(1.0)
    assert row["error_signed_mean"] == pytest.approx(0.0)
    assert row["base_error_rms_median"] == pytest.approx(5.0)
