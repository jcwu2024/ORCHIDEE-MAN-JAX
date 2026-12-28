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


def test_keep_reconstructed_values_separate_from_original_and_exclude_sealed_roles():
    stations = {"trial": dict(role="dev", plots=[None, viewer.curve(history(), "paper"), None])}
    rec = dict(site="trial", role="dev", origin="reconstructed", year="1995", k="613200", reference="2.75")
    a, b = [dict(rec, stock=k) for k in ("AGB", "BGB")]
    assert viewer.reconstructed([a, b], stations) == 1
    assert stations["trial"]["reconstructed"] == {"1995": [2.75, 2.75]}
    assert stations["trial"]["plots"][1][4][34] is None
    for bad in ([a], [a, b, b], [dict(a, k="613248"), b], [dict(a, reference="nan"), b], [dict(a, role="test"), b]):
        with pytest.raises(ValueError):
            viewer.reconstructed(bad, stations)
    with pytest.raises(ValueError):
        viewer.reconstructed([dict(t, role="test") for t in (a, b)], {"trial": dict(role="test")})


def test_final_view_requires_verified_reconstruction_data(tmp_path):
    assert viewer.add_references(tmp_path, {}, "source", False) == 0
    with pytest.raises(ValueError):
        viewer.add_references(tmp_path, {}, "source", True)
