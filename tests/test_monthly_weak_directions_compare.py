import pytest

from research.monthly_coarse_graining import weak_directions_compare as compare
from research.monthly_coarse_graining.compact_run import OBS


def row(error, informative=True, same_direction=True):
    channel = {
        "physical": 1.0,
        "forecast": 1.0 if same_direction else -1.0,
        "informative": informative,
        "same_direction": same_direction,
        "period_rmse": error,
        "normalized_rmse": error,
        "relative_l2": error,
        "norm_ratio": 1.0,
        "cosine": 1.0 if same_direction else -1.0,
    }
    center = {k: error for k in compare.CENTER_METRICS}
    return {"center": center, "channels": {k: dict(channel) for k in OBS}, "sides": None}


def test_deterioration_retains_one_station_and_low_signal_errors():
    before = {"a": row(1.0), "b": row(2.0), "c": row(1.0, informative=False)}
    after = {"a": row(1.01, same_direction=False), "b": row(1.0), "c": row(1.01, informative=False)}
    result = compare.worsened(before, after)
    assert result["deterioration_sites"] == ["a", "c"]
    assert len(result["deterioration"]) == 14
    assert {r["site"] for r in result["informative_sign_losses"]} == {"a"}
    assert len(result["informative_sign_losses"]) == 6
    assert result["deterioration"][0]["difference"] == pytest.approx(0.01)


def test_common_direction_summary_preserves_extremes_missing_sides_and_threshold():
    rows = {"a": row(1.0), "b": row(3.0, informative=False), "c": row(2.0, same_direction=False)}
    result = compare.summarize_direction(rows)
    stat = result["central"]["weighted_l2_error"]
    assert stat["mean"] == 2.0 and stat["maximum_site"] == "b" and stat["minimum_site"] == "a"
    assert result["channels"]["GPP"]["informative"] == 2
    assert result["channels"]["GPP"]["correct"] == 1
    assert result["sides"]["lower"]["cosine"]["n"] == 0
    assert compare.summarize_direction({})["central"]["weighted_l2_error"]["mean"] is None
