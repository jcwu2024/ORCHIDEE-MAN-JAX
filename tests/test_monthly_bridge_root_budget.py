from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_root_budget as budget


def fixture():
    n = budget.report.long.DAYS
    initial = 30000.0
    cut = 24 * 365
    reference = np.broadcast_to([10.0, 7.0, 300.0, 298.0, 2.0, 1.0], (n, 6)).copy()
    predict = reference.copy()
    predict[:cut, 0] += 2.0
    predict[cut:, 0] -= 2.0
    predict[:, 4:] += 0.5
    predict[:, 1] = predict[:, 0] - predict[:, 4] - predict[:, 5]
    ref_death, ref_turnover = np.full(n, 2.0), np.full(n, 5.0)
    death = ref_death.copy()
    death[:cut] += 0.5
    death[cut:] -= 0.5
    turnover = ref_turnover.copy()
    turnover[cut:] -= 0.5
    live = initial + np.cumsum(predict[:, 1] - death - turnover)
    predict[:, 2] += budget.CONVERSION * (live - initial - 10.0) + 100.0
    predict[:, 3] -= 100.0
    a = {"obs": reference, budget.LIVE: np.full(n, initial), budget.DEATH: ref_death, budget.TURNOVER: ref_turnover}
    b = {"obs": predict, budget.LIVE: live, budget.DEATH: death, budget.TURNOVER: turnover}
    return a, b, initial


def test_opening_and_annual_cumulative_flux_terms():
    a, b, initial = fixture()
    rows, checks = budget.decomposition(a, b, initial)
    assert len(rows) == 96
    assert rows["first6", 1963]["opening_live"] == 0
    assert rows["full", 2010]["opening_live"] == 0
    row = rows["future24", 1987]
    assert row["opening_live"] == pytest.approx(87.6)
    assert row["GPP"] == pytest.approx(-14.6)
    assert row["resp_maint"] == row["resp_growth"] == pytest.approx(-3.65)
    assert row["death"] == row["turnover"] == pytest.approx(3.65)
    assert row["excluded_live_end"] == pytest.approx(-0.2)
    assert row["NPP"] == pytest.approx(-21.9)
    assert row["combined_error"] == pytest.approx(sum(row[k] for k in budget.TERMS))
    assert row["combined_error"] == rows["full", 1987]["combined_error"]
    assert checks["future24_max_closure"] < budget.CUMULATIVE_ATOL


def test_absolute_contributions_use_combined_stock_error_sign():
    a, b, initial = fixture()
    rows, _ = budget.decomposition(a, b, initial)
    first, end = (rows["future24", y] for y in (1987, 2010))
    assert first["combined_error"] > 0 and end["combined_error"] < 0
    assert first["AGB_error"] > 0 and first["BGB_error"] < 0
    assert first["combined_abs"] < first["AGB_abs"] + first["BGB_abs"]
    assert first["abs_contribution_opening_live"] == first["opening_live"]
    assert end["abs_contribution_opening_live"] == -end["opening_live"]
    means = budget.window_means(rows)["future24"]
    assert means["years"] == 24
    assert means["combined_abs"] == pytest.approx(sum(means[k] for k in budget.CONTRIBUTIONS))
    assert means["combined_error"] == pytest.approx(sum(means[k] for k in budget.TERMS))


def test_zero_combined_stock_error_has_zero_absolute_contributions():
    a, _, initial = fixture()
    b = {k: v.copy() for k, v in a.items()}
    b["obs"][:, 2] += 5
    b["obs"][:, 3] -= 5
    rows, _ = budget.decomposition(a, b, initial)
    row = rows["future24", 2010]
    assert row["AGB_abs"] == row["BGB_abs"] == 5
    assert row["combined_abs"] == 0 and all(row[k] == 0 for k in budget.CONTRIBUTIONS)


def test_corrupted_first_day_balance_is_rejected():
    a, b, initial = fixture()
    b[budget.LIVE][0] += 0.01
    with pytest.raises(ValueError, match="daily live and NPP balance"):
        budget.decomposition(a, b, initial)


def test_daily_archive_digest_and_six_carbon_fields(tmp_path):
    a, _, initial = fixture()
    a.update(clock=budget.annual.CLOCKS, **{"carbon.valid": np.ones(budget.report.long.DAYS, dtype=bool)})
    a.update({"carbon." + name: a["obs"][:, i].copy() for i, name in enumerate(budget.annual.CARBON)})
    path = tmp_path / "daily.npz"
    np.savez(path, **a)
    data = budget.read_budget(path, budget.sha(path))
    assert budget.check_daily(data, initial)["live_gC"] == 0
    a["carbon.gpp"][0] += 1.0
    np.savez(path, **a)
    with pytest.raises(AssertionError):
        budget.read_budget(path, budget.sha(path))


def test_signed_error_and_source_annual_report_agree():
    a, b, initial = fixture()
    rows, _ = budget.decomposition(a, b, initial)
    key = ("strict", "both", 43, budget.SITES[0])
    metrics = ("AGB_error", "BGB_error", "AGB_abs", "BGB_abs")
    expected = {(*key, year): {k: format(rows["full", year][k], ".12g") for k in metrics} for year in budget.YEARS}
    budget.check_annual(key, rows, expected)
    expected[(*key, 2010)]["AGB_abs"] = "1000.0"
    with pytest.raises(ValueError, match="budget to annual report"):
        budget.check_annual(key, rows, expected)


def test_group_means_use_complete_same_station_and_seed_denominators():
    a, b, initial = fixture()
    rows, _ = budget.decomposition(a, b, initial)
    values = budget.window_means(rows)
    sites = budget.SITES[:2]
    data = {
        (backend, mode, seed, site): values
        for backend, mode, seed, site in product(budget.BACKENDS, budget.MODES, budget.SEEDS, sites)
    }
    del data["strict", "both", 71, sites[-1]]
    means, pairs = budget.report.group_tables(data, ("future24",), budget.METRICS, sites=sites)
    result = next(
        r
        for r in pairs
        if r["backend"] == "strict"
        and r["candidate"] == "both"
        and r["seed"] == "both"
        and r["metric"] == "combined_abs"
    )
    assert result["n"] == 1 and result["missing"] == sites[-1] and result["delta"] == 0
    signed = next(r for r in means if r["backend"] == "signed" and r["mode"] == "both" and r["seed"] == "both")
    assert signed["n"] == 2
    assert signed["combined_abs"] == pytest.approx(sum(signed[k] for k in budget.CONTRIBUTIONS))
