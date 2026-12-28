"""The post-processing views must not grant qualifications or infer missing history."""

import numpy as np
import pytest

from research.compact_physics.global_validation import inspection, platforms


def test_missing_and_conflicting_inputs():
    record = dict(
        status="completed",
        paper_full_annual="True",
        full_fields="10",
        paper_annual="True",
        simultaneous_strict="True",
        simultaneous_d7="True",
        needs_driver_resolution="False",
        use="strict",
    )
    assert inspection.operating(record) == "strict_research"
    assert inspection.operating(dict(record, needs_driver_resolution="True")) == "resolve_inputs"
    assert inspection.operating(dict(record, paper_annual="False")) == "review_annual"
    assert inspection.operating(dict(record, paper_full_annual="False")) == "compare_conflict"
    assert inspection.operating(dict(record, status="physical_exit")) == "full_fallback"
    assert inspection.operating(dict(record, status="physical_exit", paper_full_annual="False")) == "isolate"
    assert inspection.operating(dict(record, status="started_no_terminal")) == "pending"
    assert inspection.operating(dict(record, simultaneous_strict="False")) == "D7_research"
    assert (
        inspection.operating(
            dict(record, full_fields="0", paper_full_annual="", simultaneous_strict="", simultaneous_d7="")
        )
        == "annual_only"
    )


def test_display_of_single_failure():
    ref = np.ones((50, 4))
    x = ref.copy()
    x[35, 2] += 0.0011
    result = inspection.extent(x, ref)
    assert (result["first"], result["last"], result["first_fields"]) == (1996, 1996, "GPP")
    assert result["annual"] == 199 and result["series"] == 4 and not result["passed"]
    assert result["last15_years"] == 1 and not result["above_2010"]
    assert inspection.extent(ref, ref)["first"] is None


def test_station_dry_day_groups_keep_missingness():
    assert [inspection.dry_band({"dry_days": q}) for q in ["", "0", "365", "366", "1825", "3651"]] == [
        None,
        "0",
        "1-365",
        "366-1825",
        "366-1825",
        "3651+",
    ]


def test_comparison_preserves_static_shape_and_dtype():
    a = {str(k): np.array([1.0]) for k in range(136)}
    b = {**a, "17": np.array([np.nextafter(1.0, 2.0)])}
    result = platforms.origin(a, b)
    assert list(result) == ["17"] and result["17"]["changed"] == 1
    for x in (np.array([1], dtype=np.int64), np.array([1.0, 1.0]), np.array([np.nan])):
        with pytest.raises(ValueError):
            platforms.origin(a, {**b, "17": x})


def test_negative_window_is_clock_bound():
    old = dict(site="x", old_clock=96, old_year="1961", old_doy="2", old_gpp="-0.1", old_npp="-0.1", old_leaf="3")
    obs = dict(
        obs=np.array([[0, 0, 0, 0, 0, 0], [-0.1, 0, 1.0, 2.0, -0.1, 0.0]]),
        **{"carbon.available_carbon": [0, 0], "carbon.balance": [0, 0], "carbon.valid": [True, True]},
    )
    detail = dict(leaf=[0, 3], root=[0, 4], negative_intervals=[0, 1])
    t = platforms.first_case(old, 96, obs, detail)
    assert t["gpp"] < 0 and t["resp_maint"] < 0 and t["npp_error"] == 0
    with pytest.raises(ValueError):
        platforms.first_case(old, 48, obs, detail)
    with pytest.raises(ValueError):
        platforms.first_case(dict(old, old_doy="3"), 96, obs, detail)
