import json

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_inverse as inverse
from research.monthly_coarse_graining import forward_metrics as fm
from research.monthly_coarse_graining.shared_transfer import project


def daily(values=(2, 1, 4, 5, 0.5, 0.25)):
    return np.tile(np.asarray(values, dtype=float), (fm.DAYS, 1))


def primary(row):
    return row["windows"][fm.PRIMARY_WINDOW]


def test_calendar_projection_and_flux_stock_metrics():
    truth = daily((2, 0, 4, 5, 0.5, 0.25))
    truth[:, 2] += np.arange(fm.DAYS)
    main = truth + 1
    row = fm.site_metrics({"base": truth, "truth": truth, "main": main}, {})
    years = {
        "1963-1965": (0, 3),
        "1966-1968": (3, 6),
        "1969-2010": (6, 48),
        "1987-2010": (24, 48),
        "2005-2010": (42, 48),
        "1963-2010": (0, 48),
    }
    assert fm.PRIMARY_WINDOW == "1969-2010"
    for name, (first, last) in years.items():
        w = row["windows"][name]
        ndays = (last - first) * 365
        expected_truth = truth[first * 365 : last * 365]
        expected_main = main[first * 365 : last * 365]
        assert w["first_year"] == 1963 + first
        assert w["last_year"] == 1963 + last - 1
        assert w["days"] == ndays
        assert w["observations"] == 26 * (last - first)
        result = w["physical"]["main"]
        clean = project(expected_truth)
        residual = (project(expected_main) - clean) / inverse.normalize(clean)
        assert result["rms_in_sigma"] == pytest.approx(np.sqrt(np.mean(residual**2)))
        assert result["half_sum_squares"] == pytest.approx(np.sum(residual**2) / 2)
        fields = result["daily"]["metrics"]
        assert fields["GPP"]["physical"] == 2 * ndays
        assert fields["GPP"]["difference"] == ndays
        assert fields["GPP"]["percent"] == 50
        assert fields["GPP"]["abs_percent"] == 50
        assert fields["NPP"]["percent"] is None
        assert fields["NPP"]["abs_percent"] is None
        assert fields["AGB"]["physical"] == 4 + last * 365 - 1
        assert fields["AGB"]["difference"] == 1
        assert fields["BGB"]["predicted"] == 6
        assert fields["resp_maint"]["difference"] == ndays
        assert fields["resp_growth"]["difference"] == ndays
        assert w["comparisons"]["main_vs_base"]["ratio"] is None
        assert w["comparisons"]["main_vs_base"]["direction"] == "degraded"
    assert primary(row)["observations"] == 1092
    assert row["status"] == "partial"
    json.dumps(row, allow_nan=False)


def test_short_improvement_long_degradation_and_equal_site_aggregation():
    truth = daily()
    base = truth * 1.2
    main = truth * 1.5
    main[: 365 * 3] = truth[: 365 * 3] * 1.1
    metric = truth * 1.2
    a = fm.site_metrics(dict(truth=truth, base=base, main=main, metric=metric), {})
    b = fm.site_metrics(dict(truth=truth, base=base, main=truth), {})
    missing = fm.site_metrics({}, {})
    assert a["short_to_long"]["main_vs_base"] == dict(short="improved", long="degraded", improved_then_degraded=True)
    assert a["short_to_long"]["metric_vs_base"]["short"] == "same"
    assert a["short_to_long"]["metric_vs_main"]["long"] == "improved"
    summary = fm.summarize(dict(a=a, b=b, missing=missing))
    assert summary["planned_sites"] == 3
    assert summary["short_to_long"]["main_vs_base"] == dict(
        common=2,
        missing=1,
        short_improved=2,
        long_degraded=1,
        improved_then_degraded=1,
        improved_then_degraded_sites=["a"],
    )
    comp = primary(summary)["comparisons"]["main_vs_base"]
    assert comp["common_sites"] == ["a", "b"]
    assert comp["improvement"] == dict(improved=1, same=0, degraded=1)
    assert primary(summary)["comparisons"]["metric_vs_main"]["missing"] == 2
    dist = primary(summary)["physical"]["main"]["rms_in_sigma"]
    assert dist["n"] == 2 and dist["missing"] == 1
    # AGB alone uses the stock-scale floor of 0.25 (residual 8); the other 25 residuals are 10.
    expected = np.sqrt((25 * 100 + 64) / 26)
    np.testing.assert_allclose([dist["mean"], dist["median"], dist["p90"]], expected * np.array([0.5, 0.5, 0.9]))
    assert dist["worst_site"] == "a"
    assert dist["worst_value"] == pytest.approx(expected)
    json.dumps(summary, allow_nan=False)


def test_same_parameter_and_response_use_base_scales_and_independent_differences():
    base = daily((2, 0, 0, 5, 0, 0))
    physical_delta = np.array([0.2, 0.001, 0.005, -0.5, 0, -0.1])
    hybrid_delta = np.array([0.1, -0.005, 0.2, 0.5, 0.1, 0])
    hybrid_base = base + 1
    physical = dict(base=base, truth=base + physical_delta, main=base, metric=base)
    hybrid = dict(base=hybrid_base, truth=hybrid_base + hybrid_delta, main=base, metric=base)
    row = fm.site_metrics(physical, hybrid)
    assert row["status"] == "complete"
    w = primary(row)
    assert w["base_scale"] == dict(zip(fm.OBS, (2, 0.2, 1, 5, 0.1, 0.05), strict=True))
    pair = w["hybrid"]["base"]
    assert pair["normalized_rmse"]["GPP"] == pytest.approx(0.5)
    assert pair["normalized_rmse"]["AGB"] == pytest.approx(1)
    assert w["hybrid"]["main"]["mean_normalized_rmse"] == 0
    ndays = w["days"]
    result = w["response"]["fields"]
    gpp = result["GPP"]
    assert gpp["physical_change"] == pytest.approx(0.2 * ndays)
    assert gpp["hybrid_change"] == pytest.approx(0.1 * ndays)
    assert gpp["threshold"] == pytest.approx(0.02 * ndays)
    assert gpp["same_direction"] is True
    assert gpp["percent"] == pytest.approx(-50)
    assert gpp["normalized_rmse"] == pytest.approx(0.05)
    assert result["NPP"]["informative"] is False
    assert result["NPP"]["same_direction"] is None
    assert result["AGB"]["physical_change"] == pytest.approx(0.005)
    assert result["AGB"]["threshold"] == pytest.approx(0.01)
    assert result["AGB"]["informative"] is False
    assert result["BGB"]["threshold"] == pytest.approx(0.05)
    assert result["BGB"]["same_direction"] is False
    assert result["resp_maint"]["percent"] is None
    assert result["resp_growth"]["same_direction"] is False
    one_sided = fm.site_metrics(physical, {})
    aggregated = primary(fm.summarize({"complete": row, "one_sided": one_sided}))["response"]
    assert aggregated["physical"]["common"] == 2 and aggregated["paired"]["common"] == 1
    assert aggregated["fields"]["GPP"]["informative_physical"] == 2
    assert aggregated["fields"]["GPP"]["correct_direction"] == 1
    assert aggregated["fields"]["GPP"]["informative_unpaired"] == 1
    assert aggregated["fields"]["BGB"]["wrong_direction"] == 1
    assert aggregated["fields"]["AGB"]["uninformative_physical"] == 2
    assert aggregated["fields"]["AGB"]["uninformative_paired"] == 1
    json.dumps(row, allow_nan=False)
    json.dumps(aggregated, allow_nan=False)


def test_zero_gpp_and_partial_pairs_without_base():
    truth = daily()
    candidate = truth.copy()
    first = 365 * 6
    truth[first : first + 2, 0] = 0
    candidate[first + 1 : first + 3, 0] = 0
    row = fm.site_metrics({"truth": truth}, {"truth": candidate})
    assert row["availability"]["physical"]["base"] is False
    w = primary(row)
    pair = w["hybrid"]["truth"]
    assert pair["normalized_rmse"] is None
    zeros = pair["daily"]
    assert zeros["physical_zeros"] == zeros["predicted_zeros"] == 2
    assert zeros["missed_zeros"] == zeros["false_zeros"] == 1
    assert zeros["zero_mismatches"] == 2
    assert w["zero_days"]["physical"] == dict(base=None, truth=2, main=None, metric=None)
    standalone = fm.site_metrics({}, {"base": candidate, "truth": truth})
    assert primary(standalone)["response"]["hybrid_available"] is True
    assert primary(standalone)["response"]["paired_available"] is False
    empty = fm.site_metrics({}, {})
    assert empty["status"] == "empty"
    summary = fm.summarize(dict(pair=row, standalone=standalone, empty=empty))
    hybrid_truth = primary(summary)["hybrid"]["truth"]
    assert hybrid_truth["common"] == 1
    assert hybrid_truth["normalized_sites"] == []
    assert hybrid_truth["fields"]["NPP"]["daily_rmse"]["n"] == 1
    assert hybrid_truth["fields"]["NPP"]["normalized_rmse"]["n"] == 0
    assert hybrid_truth["fields"]["NPP"]["normalized_rmse"]["missing"] == 3
    assert hybrid_truth["zero_gpp"]["zero_mismatches"]["mean"] == 2
    assert primary(summary)["response"]["hybrid"]["common"] == 1
    assert primary(summary)["response"]["paired"]["common"] == 0
    assert fm.summarize({})["planned_sites"] == 0
    for x in (row, standalone, empty, summary, fm.summarize({})):
        json.dumps(x, allow_nan=False)


def test_invalid_input_rejected():
    truth = daily()
    with pytest.raises(ValueError, match="unknown trajectory arm"):
        fm.site_metrics({"typo": truth}, {})
    with pytest.raises(ValueError, match="complete finite"):
        fm.site_metrics({}, {"base": truth[:-1]})
    truth[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete finite"):
        fm.site_metrics({"truth": truth}, {})
    with pytest.raises(ValueError, match="complete finite"):
        fm.site_metrics({"truth": np.zeros((fm.DAYS, 6), dtype=complex)}, {})
