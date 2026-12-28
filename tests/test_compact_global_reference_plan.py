"""Budget groups are not release decisions or an authorized task list."""

import pytest

from research.compact_physics.global_validation import reference_plan as p


def category(n, **extra):
    row = dict(
        role="train",
        full_fields=str(n),
        needs_daily_state_10=str(n != 10),
        needs_independent_half_hour="True",
        training_authorized="False",
        cross_platform_review="False",
        needs_driver_resolution="False",
        full_source="",
        status="completed",
        paper_annual="True",
    )
    return p.group(row | extra)


def test_protocol_and_reuse_are_disjoint():
    assert category(10) == "ten_available"
    assert category(10, cross_platform_review="True") == "review_control"
    assert category(10, cross_platform_review="True", needs_driver_resolution="True") == "review_january"
    assert category(6) == "six_only"
    assert category(0, role="dev") == "annual_only"
    assert category(0, paper_annual="False") == "annual_conflict"
    assert category(0, status="physical_exit", first_reason="soil_balance") == "water"
    assert category(0, status="forcing_excluded") == "snow"
    with pytest.raises(ValueError):
        category(10, needs_daily_state_10="True")
    with pytest.raises(ValueError):
        category(0, cross_platform_review="True")
    with pytest.raises(ValueError):
        category(0, status="pending")
    with pytest.raises(ValueError):
        category(0, status="physical_exit", first_reason="unknown")


def test_independent_physics_not_sliced_by_outcome():
    for status in ("forcing_excluded", "physical_exit", "completed"):
        assert category(0, role="test", status=status) == "independent_physics"
    with pytest.raises(ValueError):
        category(10, role="test")
    with pytest.raises(ValueError):
        category(0, role="test", full_source="other")


def test_no_double_charge_for_review_or_half_hour():
    rows = [
        dict(need_daily=False, category="review_control", role="train"),
        dict(need_daily=True, category="leaf", role="dev"),
    ]
    data = dict(
        daily=dict(
            sample=dict(wall=dict(p50=3600.0, p90=7200.0)),
            counted_bytes=dict(p50=2**30),
            entries_per_site=354,
        ),
        windows=dict(core=2**29, union=2**30),
    )
    report = p.estimate("sample", rows, data)
    assert report["n"] == 2 and report["new_daily"] == report["separate_input_reviews"] == 1
    assert report["p50_cny"] == 0.05 and report["p90_cny"] == 0.1
    assert report["daily_gib_p50"] == 1 and report["daily_entries_unpacked"] == 354
    assert report["hh15_raw_gib"] == 1 and report["hh25_raw_gib"] == 2
