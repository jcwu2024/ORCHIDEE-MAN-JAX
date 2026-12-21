"""Accounting tests for autonomous forecasts under the B5 objectives."""

from itertools import product

import pytest

from research.monthly_coarse_graining import bridge_process_summary as report


def test_inlet_errors_weight_nonempty_bins_by_actual_light_steps():
    bins = [dict(steps=n, **dict.fromkeys(report.LIGHT, v)) for n, v in [(1, 3.0), (3, 1.0), (0, None)]]
    assert report.light_values(bins, 4) == dict.fromkeys(report.LIGHT, 1.5)
    with pytest.raises(ValueError):
        report.light_values(bins, 3)
    with pytest.raises(ValueError):
        report.light_values([bins[-1]], 0)


def test_pairing_requires_all_objectives_and_both_seeds_at_one_site():
    sites = ["021.0-111.0", "other"]
    labels = ("extended", "water", "humidity", "both")
    levels = dict(zip(labels, (0.5, 0.4, 0.3, 0.1), strict=True))
    scores = {
        (m, i, s): dict(A=levels[m] + (i == 71) + 10 * (s == "other")) for m, i, s in product(labels, (43, 71), sites)
    }
    del scores["water", 43, "other"]
    rows = {(r["cohort"], r["seed"]): r for r in report.paired(scores, sites, labels)}
    all_seeds = rows["all58", "both"]
    assert all_seeds["n"] == 1 and all_seeds["missing"] == "other"
    assert all_seeds["extended"] == 1.0
    assert all_seeds["both"] == pytest.approx(0.6)
    assert all_seeds["interaction"] == pytest.approx(-0.1)
    assert all_seeds["both_lower"] == 1 and all_seeds["both_higher"] == 0
    assert rows["all58", 71]["n"] == 2 and rows["all58", 71]["extended"] == 6.5
    assert rows["other50", 43]["n"] == 0 and rows["other50", 43]["both"] is None


def test_signed_change_distinct_from_abs_change_and_response_error():
    changes = [dict(physical=-3.0, predicted=-1.0), dict(physical=3.0, predicted=1.0)]
    rows = []
    for seed, values in zip((43, 71), changes, strict=True):
        row = dict(mode="water", site="021.0-111.0", cohort="long8", arm="vc110", seed=seed)
        for var in report.audit.RESPONSE_VARS:
            for name, value in dict(values, error=values["predicted"] - values["physical"]).items():
                row[var + "_" + name] = value
                row[var + "_" + name + "_abs"] = abs(value)
        rows.append(row)
    results = report.audit.response_summary(rows)
    pair = next(r for r in results if r["seed"] == "both" and r["variable"] == "qsurf")
    assert pair["physical"] == pair["predicted"] == pair["error"] == 0.0
    assert pair["physical_abs"] == 3.0 and pair["predicted_abs"] == 1.0 and pair["error_abs"] == 2.0
