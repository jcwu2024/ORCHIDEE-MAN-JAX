from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_co2_report as r


def co2_source():
    return np.r_[np.linspace(320.0, r.forecast.LIMIT, 24), np.linspace(347.0, 387.99, 24)]


def test_exposure_verifies_native_prefix_and_three_actual_suffixes():
    src = co2_source()
    for mode, slope in r.forecast.SLOPES.items():
        actual = src.copy()
        actual[24:] = r.forecast.LIMIT + slope * (src[24:] - r.forecast.LIMIT)
        rows = r.exposure_rows(("strict", mode, 43, r.SITES[0]), src, dict(status="ok", network_co2=actual))
        assert len(rows) == 48 and all(row["exposure_verified"] for row in rows)
        assert rows[-1]["actual_network_ppm"] == pytest.approx(r.forecast.LIMIT + slope * (387.99 - r.forecast.LIMIT))
    actual = src.copy()
    actual[0] += 0.1
    with pytest.raises(AssertionError):
        r.exposure_rows(("strict", "full", 43, r.SITES[0]), src, dict(status="ok", network_co2=actual))
    with pytest.raises(AssertionError):
        r.exposure_rows(("strict", "half", 43, r.SITES[0]), src, dict(status="ok", network_co2=src))
    failed = r.exposure_rows(("strict", "hold", 71, r.SITES[0]), src, dict(status="failed"))
    assert failed[-1]["actual_network_ppm"] is None and not failed[-1]["exposure_verified"]
    assert failed[-1]["expected_network_ppm"] == r.forecast.LIMIT


def daily_fixture():
    n = r.LONG.DAYS
    obs = np.broadcast_to([8.0, 4.0, 10.0, 3.0, 2.0, 2.0], (n, len(r.LONG.OBS))).copy()
    roots = np.zeros((n, 11))
    roots[:, 0] = 1.0
    ref = dict(
        obs=obs, roots=roots, clock=r.LONG.CLOCK + 48 * np.arange(1, n + 1), **{"carbon.valid": np.ones(n, bool)}
    )
    pred = {k: v.copy() for k, v in ref.items()}
    pred["h_mean"] = np.full(n, 0.2)
    return ref, pred


def test_late10_reuses_original_t_and_annual_stock_flux_scaling():
    ref, pred = daily_fixture()
    start = (2001 - r.YEARS[0]) * 365
    pred["obs"][start:, 0] += 1.0
    pred["obs"][start:, 1] += 1.0
    pred["obs"][start:, 2] += 2.0
    pred["obs"][-1, 2] += 10.0
    pred["roots"][-1, :2] = [0.0, 1.0]
    pred["h_mean"][start:] += 0.3
    known = r.LONG.periods(ref["obs"], pred["obs"])
    annual, windows = r.scores(ref, pred, known)
    assert tuple(windows) == tuple(r.WINDOWS)
    assert set(windows["late10"]) == set(windows["future24"])
    row = windows["late10"]
    expected_t = r.LONG.score_period(ref["obs"][start:], pred["obs"][start:], 2001, 2010)
    assert row["T"] == expected_t["T"] and row["T_AGB"] == expected_t["components"]["AGB"]
    assert row["AGB_annual_mae"] == row["AGB_annual_bias"] == 3.0
    assert row["AGB_last_year_abs"] == 12.0
    assert row["GPP_annual_mae"] == 365.0 and row["GPP_period_error"] == 3650.0
    assert row[r.SUPPLY] == pytest.approx(0.5) and annual[2000][r.SUPPLY] == pytest.approx(0.2)
    assert row["root_support_mismatch_rate"] == 1 / 3650
    assert all("h_mean_" not in name or name == r.SUPPLY for name in row)


def test_archived_period_score_still_checked():
    ref, pred = daily_fixture()
    saved = r.LONG.periods(ref["obs"], pred["obs"])
    saved["future24"]["T"] = 0.01
    with pytest.raises(AssertionError, match="future24.T"):
        r.scores(ref, pred, saved)


def gain_fixture():
    data = {
        (b, m, s, site): {"future24": dict.fromkeys(r.GATE_METRICS, 10.0)}
        for b, m, s, site in product(r.BACKENDS, r.MODES, r.SEEDS, r.SITES)
    }
    for backend, seed, site in product(r.BACKENDS, r.SEEDS, r.SITES[:5]):
        for mode, loss in (("hold", 8.0), ("half", 9.0)):
            row = data[backend, mode, seed, site]["future24"]
            row["AGB_annual_mae"] = row["BGB_annual_mae"] = loss
    return data


def test_joint_all_stock_flux_gate_and_signed_support():
    data = gain_fixture()
    _, pairs, _, _ = r.group_tables(data, ("future24",), r.GATE_METRICS)
    gates, stable = r.gains(pairs)
    assert stable["hold"]["strict_with_signed"] and stable["half"]["strict_with_signed"]
    assert all(row["passed"] and row["AGB_annual_mae_lower"] == 5 for row in gates)
    data["signed", "hold", 71, r.SITES[0]]["future24"]["NPP_annual_mae"] = 11.0
    _, pairs, _, _ = r.group_tables(data, ("future24",), r.GATE_METRICS)
    gates, stable = r.gains(pairs)
    assert stable["hold"]["strict"] and not stable["hold"]["strict_with_signed"]
    gate = next(row for row in gates if row["backend"] == "signed" and row["candidate"] == "hold" and row["seed"] == 71)
    assert gate["AGB_passed"] and gate["BGB_passed"] and not gate["NPP_passed"]
    data["strict", "half", 43, r.SITES[0]]["future24"]["BGB_last_year_abs"] = 10.1
    _, pairs, _, _ = r.group_tables(data, ("future24",), r.GATE_METRICS)
    _, stable = r.gains(pairs)
    assert not stable["half"]["strict_with_signed"]


def test_direction_and_missing_seed_are_same_station_and_backend():
    data = gain_fixture()
    del data["strict", "half", 43, r.SITES[-1]]
    data["signed", "half", 71, r.SITES[0]]["future24"]["AGB_annual_mae"] = 11.0
    means, pairs, sites, directions = r.group_tables(data, ("future24",), r.GATE_METRICS, include_site_pairs=True)
    paired = next(
        row
        for row in pairs
        if row["backend"] == "strict"
        and row["seed"] == "both"
        and row["candidate"] == "half"
        and row["metric"] == "AGB_annual_mae"
    )
    assert paired["n"] == 7 and paired["missing"] == r.SITES[-1]
    assert (
        len(
            [
                x
                for x in sites
                if x["backend"] == "strict"
                and x["seed"] == "both"
                and x["candidate"] == "half"
                and x["metric"] == "AGB_annual_mae"
            ]
        )
        == 7
    )
    row = next(
        row
        for row in directions
        if row["backend"] == "signed" and row["seed"] == 71 and row["metric"] == "AGB_annual_mae"
    )
    assert row["n"] == 8 and row["half_between"] == 7 and row["opposite_direction"] == 1
    assert (
        next(row for row in means if row["backend"] == "signed" and row["seed"] == "both" and row["mode"] == "half")[
            "n"
        ]
        == 8
    )
    _, stable = r.gains(pairs)
    assert not stable["half"]["strict"]


def test_forecast_daily_archive_reads_supply_and_hash(tmp_path):
    _, pred = daily_fixture()
    path = tmp_path / "full.npz"
    np.savez(path, **pred)
    read = r.read_forecast(path, dict(daily=r.sha(path)))
    np.testing.assert_array_equal(read["h_mean"], pred["h_mean"])
