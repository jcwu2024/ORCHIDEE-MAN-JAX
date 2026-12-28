"""Offline visual inspection must preserve missing values and physical isolation."""

import pytest

from research.compact_physics.global_validation import viewer


def history():
    return [
        {
            tag + "_" + field: (
                "" if tag == "full" or (tag == "paper" and field.startswith("end") and i < 48) else str(i)
            )
            for tag in viewer.TAGS
            for field in viewer.MODES
        }
        for i in range(50)
    ]


def test_daily_means_must_not_fill_terminal_stocks():
    years = history()
    assert viewer.curve(years, "full") is None
    paper = viewer.curve(years, "paper")
    assert paper[0][0] == 0.0 and paper[4] == [None] * 48 + [48.0, 49.0]
    years[29]["paper_end_AGB"] = "42"
    with pytest.raises(ValueError):
        viewer.curve(years, "paper")
    years = history()
    years[-1]["compact_end_BGB"] = "nan"
    with pytest.raises(ValueError):
        viewer.curve(years, "compact")


def test_holdout_roles_do_not_show_historical_teacher_traces():
    r = dict(
        site="001.0-071.0",
        role="test",
        status="completed",
        full_fields="0",
        first_reason="",
        training_authorized="False",
        gradient_authorized="False",
        certified_50y_supervision="False",
        needs_driver_resolution="False",
        paper_annual="True",
        simultaneous_strict="",
        simultaneous_d7="",
        paper_C108="",
    )
    station = viewer.station(r, history())
    assert station["action"] == "annual_only" and station["plots"][2] is None
    for bad in (dict(paper_C108="True"), dict(training_authorized="True"), dict(full_fields="10")):
        with pytest.raises(ValueError):
            viewer.station(dict(r, **bad), history())
