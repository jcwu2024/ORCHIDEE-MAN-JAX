"""Regression checks for matched changes, denominators and the independent baseline."""

import pytest

from research.monthly_coarse_graining import v2_figure as figure


def metric(value):
    return {"status": "ok", "score": {"D": value}}


def long_term(prediction, error, physical="x"):
    window = dict(
        available=True,
        first_year=1987,
        last_year=2010,
        relative_percent={"GPP": error},
        physical={"GPP": 100},
        predicted={"GPP": prediction},
    )
    return {"status": "ok", "physical_daily": physical, "windows": {"second24": window}}


def test_zero_error_is_observed_and_failed_reference_remains_empty():
    missing = {"status": "physical_failed"}
    base = {"a": metric(1), "b": missing, "c": metric(0)}
    series = {"a": metric(0), "b": missing, "c": metric(2)}
    rows = list(figure.paired(series, base, "D", "control"))
    assert [r["change"] for r in rows] == [-1, None, 2]
    assert rows[0]["candidate"] == 0
    assert rows[1]["original_status"] == "physical_failed"


def test_changes_use_absolute_percent_errors_in_percentage_points():
    base = {"a": long_term(91, -9)}
    candidate = {"a": long_term(104, 4)}
    assert list(figure.paired(candidate, base, "GPP", "checked_control"))[0]["change"] == -5


def test_reject_changes_in_station_order_or_physical_target():
    with pytest.raises(ValueError, match="station identity"):
        list(figure.paired({"a": metric(1), "b": metric(1)}, {"b": metric(1), "a": metric(1)}, "D", "all"))
    with pytest.raises(ValueError, match="different physical"):
        list(figure.paired({"x": long_term(103, 3)}, {"x": long_term(104, 4, "changed")}, "GPP", "all"))


def test_reject_incompatible_window_total():
    with pytest.raises(ValueError, match="cumulative GPP"):
        figure.value(long_term(108, 3), "GPP")


@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_invalid_metrics_are_never_rendered_as_improvements(value):
    with pytest.raises(ValueError, match="invalid error"):
        figure.value(metric(value), "D")


def test_reject_modified_review(tmp_path):
    folder = tmp_path / "review" / "observation"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text('{"study": "observation"}')
    (folder / "complete.json").write_text('{"run": "other"}')
    with pytest.raises(ValueError, match="review identity"):
        figure.read_reviews(tmp_path)
