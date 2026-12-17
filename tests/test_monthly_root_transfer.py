"""Training panel selection and calendar handling for the cross-site comparison."""

import numpy as np
import pytest

from research.monthly_coarse_graining.native_supply import recover, scenarios
from research.monthly_coarse_graining.root_transfer import matched, monthly_cases
from research.monthly_coarse_graining.summarize_transfer import CASES, group_stats
from research.monthly_coarse_graining.water_frames import group_mean


def test_matched_nearest_pair_ignores_other_fields():
    rows = [
        dict(site=site, year=y, single=layer)
        for site, layers in (("a", (2, 5, 2)), ("b", (2, 2, 2)), ("c", (2, 0, 7)), ("d", (0, 2, 4)))
        for y, layer in zip((1963, 1990, 2004), layers, strict=True)
    ]
    assert list(matched(rows, {"c"})) == [("a", 2004, 1990), ("d", 1990, 2004)]


def test_month_decision_uses_only_previous_day_and_resets_year():
    entry = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    roots = np.zeros((6, 11))
    roots[:2, 2] = 1.0
    roots[2:, 1] = 1.0
    mean = np.full(6, 0.5)
    mean[5] = 0.0
    paths, days, months, bad = monthly_cases(entry, roots, mean, np.full((6, 4), 0.01), np.array([0, 2, 4, 6]))
    np.testing.assert_array_equal(days, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(months, [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(bad, [0, 0, 0, 0, 0, 1])
    for a in paths.values():
        np.testing.assert_array_equal(a[-1], 0.0)
        np.testing.assert_allclose((a[:-1, 1:].sum(1) + entry[1:-1]) / 48, mean[:-1])


def test_mean_cannot_cross_day_boundaries():
    water = np.arange(96, dtype=float).reshape(2, 48) / 100
    hourly = group_mean(water, 2)
    np.testing.assert_allclose(hourly[:, 0], [0.005, 0.485])
    np.testing.assert_allclose(hourly.mean(1), water.mean(1))
    with pytest.raises(ValueError):
        group_mean(water, 32)
    lag = water / 100
    surface = lag + water[:, ::-1] / 100
    cases = {k: (w, q) for k, w, q in scenarios(water, surface, lag)}
    w, q = cases["hour_six"]
    np.testing.assert_allclose(w, hourly)
    np.testing.assert_allclose(q - lag, group_mean(surface - lag, 12))
    np.testing.assert_array_equal(cases["reference"][1], surface)


def test_synthetic_recovery_reports_return_error_and_boundary():
    grid = np.arange(75, 126)
    truth = grid[:, None] * np.ones((1, 12))
    rows = list(recover(grid, dict(reference=truth, biased=truth + 20)))
    results = {(r["case"], r["criterion"], r["target"]): r for r in rows}
    assert results["reference", "monthly", 110]["recovered"] == 110
    raw = results["biased", "monthly", 110]
    assert raw["recovered"] == 90 and raw["fit_month_pct"] == 0 < raw["return_month_pct"]
    assert results["biased", "monthly", 90]["boundary"]
    assert results["biased", "offset", 110]["recovered"] == 110


def test_pooled_error_keeps_zero_month_and_does_not_cancel_signed_errors():
    rows = {"actual": np.array([0.0, 2.0]), "shallow": np.array([1, 0])}
    for key in CASES:
        rows[key] = np.ones(2)
        rows[key + "_abs"] = np.ones(2)
    scores = {r["state"]: r for r in group_stats(rows, "test")}
    assert scores["all"]["monthly_pct"] == 100
    assert scores["all"]["bias_pct"] == 0
    assert scores["layer2"]["monthly_pct"] is None
    assert scores["layer2"]["error_share_pct"] == 50
