from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_root_long_report as r


def daily_fixture():
    shape = (r.long.DAYS, len(r.long.OBS))
    obs = np.broadcast_to([8.0, 4.0, 0.0, 3.0, 2.0, 2.0], shape).copy()
    obs[:, 2] = np.arange(len(obs))
    roots = np.zeros((len(obs), 11))
    roots[:, 0] = 1.0
    return dict(
        obs=obs,
        roots=roots,
        clock=r.long.CLOCK + 48 * np.arange(1, len(obs) + 1),
        **{"carbon.valid": np.ones(len(obs), bool)},
    )


def test_annual_flux_totals_stock_end_and_respiration():
    data = daily_fixture()
    values = r.annual_quantities(data["obs"])
    np.testing.assert_array_equal(values["GPP"], 365 * 8)
    np.testing.assert_array_equal(values["Ra"], 365 * 4)
    np.testing.assert_array_equal(values["AGB"], np.arange(364, len(data["obs"]), 365))
    np.testing.assert_array_equal(values["BGB"], 3.0)


def test_four_windows_annual_stock_and_total_flux_error():
    reference = daily_fixture()
    prediction = {k: v.copy() for k, v in reference.items()}
    start = 24 * 365
    obs = prediction["obs"]
    obs[start:, 0] += 2.0
    obs[start:, 1] += 2.0
    obs[start:, 2] += 10.0
    obs[-1, 2] += 24.0
    obs[-1, 3] -= 2.0
    prediction["roots"][[0, -1], :2] = [0.0, 1.0]
    known = r.long.periods(reference["obs"], obs)
    annual, windows = r.scores(reference, prediction, known)

    assert tuple(windows) == tuple(r.long.WINDOWS)
    assert tuple(annual) == r.YEARS
    future = windows["future24"]
    assert future["AGB_annual_mae"] == future["AGB_annual_bias"] == 11.0
    assert future["AGB_annual_rmse"] == pytest.approx(np.sqrt((23 * 10**2 + 34**2) / 24))
    assert future["AGB_last_year_abs"] == 34.0
    assert future["BGB_last_year_error"] == -2.0
    assert future["GPP_annual_mae"] == 730.0
    assert future["GPP_period_error"] == 730.0 * 24
    assert future["root_support_mismatch_days"] == 1
    assert windows["first6"]["root_support_mismatch_days"] == 1
    assert windows["full"]["root_support_mismatch_rate"] == 2 / r.long.DAYS
    assert annual[2010]["AGB_error"] == 34.0 and annual[1963]["GPP_error"] == 0
    assert annual[2010]["T_AGB"] == known["annual"][-1]["components"]["AGB"]


def test_readback_rejects_changed_period_score():
    reference = daily_fixture()
    stored = r.long.periods(reference["obs"], reference["obs"])
    stored["future24"]["T"] += 0.01
    with pytest.raises(AssertionError, match="future24.T"):
        r.scores(reference, reference, stored)


def gates_fixture():
    metrics = tuple(f"{v}_{m}" for v in r.STOCKS for m in ("annual_mae", "last_year_abs"))
    data = {}
    for backend, mode, seed, site in product(r.BACKENDS, r.MODES, r.SEEDS, r.SITES):
        data[backend, mode, seed, site] = dict(future24=dict.fromkeys(metrics, 10.0))
    return data, metrics


def test_strict_gate_requires_signed_support_and_separate_stock_end_error():
    data, metrics = gates_fixture()
    for backend, seed, site in product(r.BACKENDS, r.SEEDS, r.SITES[:5]):
        row = data[backend, "both", seed, site]["future24"]
        row["AGB_annual_mae"] = 9.0
        if backend == "strict":
            row["BGB_annual_mae"] = 9.0
    _, pairs = r.group_tables(data, ("future24",), metrics)
    rows, stable = r.stock_gates(pairs)
    assert stable["both"]["AGB"]["strict_with_signed"]
    assert stable["both"]["BGB"]["strict"] and not stable["both"]["BGB"]["strict_with_signed"]
    assert not next(
        x
        for x in rows
        if x["candidate"] == "both" and x["seed"] == 43 and x["stock"] == "BGB" and x["backend"] == "strict"
    )["supported_pass"]
    data["signed", "both", 71, r.SITES[0]]["future24"]["AGB_last_year_abs"] = 10.01
    _, pairs = r.group_tables(data, ("future24",), metrics)
    _, stable = r.stock_gates(pairs)
    assert not stable["both"]["AGB"]["signed"]


def test_missing_strict_site_is_not_recovered_from_signed_or_other_seed():
    data, metrics = gates_fixture()
    del data["strict", "both", 43, r.SITES[-1]]
    for key, row in data.items():
        if key[1] == "both":
            row["future24"]["AGB_annual_mae"] = 9.0
    means, pairs = r.group_tables(data, ("future24",), metrics)
    row = next(
        x
        for x in pairs
        if x["backend"] == "strict"
        and x["seed"] == "both"
        and x["candidate"] == "both"
        and x["metric"] == "AGB_annual_mae"
    )
    assert row["n"] == row["lower"] == 7 and row["missing"] == r.SITES[-1]
    rows, stable = r.stock_gates(pairs)
    gate = next(
        x
        for x in rows
        if x["backend"] == "strict" and x["seed"] == 43 and x["candidate"] == "both" and x["stock"] == "AGB"
    )
    assert gate["n"] == 7 and gate["mae_lower"] == 7 and not gate["passed"]
    assert stable["both"]["AGB"]["signed"] and not stable["both"]["AGB"]["strict"]
    assert next(x for x in means if x["backend"] == "signed" and x["seed"] == "both" and x["mode"] == "both")["n"] == 8


def test_raw_receipt_checks_clock_and_failure_cost(tmp_path):
    data = daily_fixture()
    path = tmp_path / "daily.npz"
    np.savez(path, **data)
    assert r.read_daily(path, r.sha(path))["obs"].shape == data["obs"].shape
    r.check_reference(path, r.sha(path), data)
    other = {**data, "obs": data["obs"] + 1.0}
    with pytest.raises(AssertionError, match="original B10 reference obs"):
        r.check_reference(path, r.sha(path), other)
    data["clock"][-1] += 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        r.read_daily(path, r.sha(path))
    row = r.record_attempt(
        ("strict", "network", 43, r.SITES[0]), dict(status="failed", reason="threshold", cpu_s=1.0, wall_s=2.0)
    )
    assert row["status"] == "failed" and row["reason"] == "threshold" and row["cpu_s"] == 1.0
