"""Synthetic source days. Do not open experiment output here."""

import numpy as np
import pytest

from research.monthly_coarse_graining import intraday_times as a


def pair(sw):
    def sample():
        return dict(humrel=np.full_like(sw, 0.5), gpp=np.zeros_like(sw), transpir=np.zeros_like(sw))

    return sample(), sample()


def test_continuous_light_and_dawn_split_follow_the_source_clock():
    sw = np.zeros((3, 48))
    flat = sw.ravel()
    flat[:2] = 10
    flat[5] = 2
    flat[6] = a.GATE
    flat[46:51] = 4
    flat[67:71] = 2
    flat[-6:] = 7
    days = a.spans(sw)
    assert (days.boundary, days.singletons) == (2, 1)
    np.testing.assert_array_equal(days.start, [46, 67])
    np.testing.assert_array_equal(days.mid, [48, 69])
    np.testing.assert_array_equal(days.stop, [51, 71])
    np.testing.assert_array_equal(days.crossing, [True, False])
    for x in (sw, (sw > 0)):
        np.testing.assert_array_equal(
            a.interval_sum(x, days.mid, days.stop), [x.ravel()[48:51].sum(), x.ravel()[69:71].sum()]
        )


def test_more_early_transpiration_then_a_late_supply_disagreement():
    sw = np.zeros((2, 48))
    sw.ravel()[46:50] = 10
    high, low = pair(sw)
    high["transpir"][0, 46] = 0.3
    high["gpp"][0, 47] = 0.1
    high["gpp"][1, 0] = -0.05
    high["humrel"][1, 0] = a.GATE
    result = a.events(a.spans(sw), sw * 0, high, low)
    assert all(result[k][0] for k in ("crossing", "less05", "dry_close", "lost_after", "lost_after_gpp"))
    assert not result["gained_after"][0]
    assert result["early_transpir"][0] == 0.3
    assert result["early_gpp"][0] == 0.1
    assert result["late_gpp"][0] == -0.05
    groups = a.masks(sw, high, low, result)
    for flag in groups.values():
        np.testing.assert_array_equal(flag, [False, True])
    parts = a.describe(result)
    assert [r["spans"] for r in parts] == [1, 0, 1, 1, 0, 1]
    assert parts[1]["initial_h_mean"] is None


def test_a_preexisting_difference_or_rain_is_not_a_new_dry_loss():
    sw = np.zeros((1, 48))
    sw[0, 4:8] = 4
    high, low = pair(sw)
    high["transpir"][0, 5] = 0.2
    high["humrel"][0, 4:8] = 0
    result = a.events(a.spans(sw), np.zeros_like(sw), high, low)
    assert result["lost"][0] and not result["lost_after"][0] and not result["dry_close"][0]
    high["humrel"][0, 4:6] = 0.5
    rain = np.zeros_like(sw)
    rain[0, 7] = 0.001
    result = a.events(a.spans(sw), rain, high, low)
    assert result["lost_after"][0] and not result["dry_close"][0]
    high["transpir"][0, 5] = a.GATE
    assert not a.events(a.spans(sw), rain, high, low)["more"][0]


def test_day_counts_are_unique_and_only_affected_late_rows_are_used():
    sw = np.zeros((2, 48))
    sw.ravel()[42:52] = 10
    sw.ravel()[54:60] = 1
    high, low = pair(sw)
    high["transpir"][:] = 0.1
    high["humrel"].ravel()[49] = 0
    high["humrel"].ravel()[58] = 0
    high["humrel"].ravel()[7] = 0
    result = a.events(a.spans(sw), sw * 0, high, low)
    assert result["lost_after"].sum() == 2
    groups = a.masks(sw, high, low, result)
    for v in groups.values():
        np.testing.assert_array_equal(v, [False, True])
    truth = np.array([3.0, -5.0])
    for r in a.contributions(groups, truth, np.array([2.0, -2.0])):
        assert r["day_fraction"] == 0.5 and r["error_fraction"] == 0.75
    for prediction in (None, truth):
        assert a.contributions(groups, truth, prediction)[0]["error_fraction"] is None


def test_time_order_and_null_comparison():
    sw = np.zeros((3, 48))
    high, low = pair(sw)
    result = a.events(a.spans(sw), sw, high, low)
    assert all(r["spans"] == 0 for r in a.describe(result))
    assert not any(v.any() for v in a.masks(sw, high, low, result).values())
    for arm in high, low:
        arm.update(vcmax=np.zeros(3), gsmean=sw.copy(), qsurf=sw.copy(), obs=np.zeros((3, 6)))
    high["vcmax"][1] = 2
    high["gsmean"][1, 0] = 1
    high["humrel"][1, 1] = 0.25
    row = a.opening(high, low)
    assert row["first_day_changed"] == "none"
    assert (row["first_vcmax"], row["first_gsmean"], row["first_humrel"]) == (2, 49, 50)
    assert row["first_transpir"] is None
    with pytest.raises(ValueError, match="radiation"):
        a.spans(sw[:, :4])
