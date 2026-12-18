"""The inverse pilot must make its proposals before seeing the other physical runs."""

import numpy as np
import pytest

from research.monthly_coarse_graining.inverse_budget import benchmark, choose, expand_if_needed, shortlist
from research.monthly_coarse_graining.inverse_screen import CHECK, GRID, collapse


def test_rollup_keeps_closing_stocks_and_sums_only_fluxes():
    days = np.arange(89 * 4, dtype=float).reshape(89, 4)
    v = collapse(days, (31, 59, 90))
    np.testing.assert_array_equal(v[:, 2:], days[[29, 57, 88], 2:])
    np.testing.assert_array_equal(v[:, :2], np.add.reduceat(days[:, :2], [0, 30, 58]))
    with pytest.raises(ValueError):
        collapse(days[:88], (31, 59, 90))


def test_anchor_removes_bias_and_unselected_truth_cannot_affect_decision():
    physical = np.array(GRID)[:, None]
    scale = np.ones(1)
    obs = np.array([[0.1], [-0.1]])
    pool = shortlist(obs, physical + 2.0, physical[2], scale, 2)
    np.testing.assert_array_equal(pool, [[2, 4, 3], [2, 0, 1]])
    for i in range(2):
        hidden = physical.copy()
        hidden[~np.isin(np.arange(5), pool[i])] = np.nan
        pick, redo = expand_if_needed(obs[i : i + 1], hidden, scale, pool[i : i + 1], 0.01)
        assert not redo[0] and pick[0] == pool[i, 1]


def test_reconsider_only_bad_fits():
    physical = np.array(GRID)[:, None]
    obs = np.array([[0.1], [0.002]])
    scale = np.ones(1)
    pool = np.array([[2, 1, 3], [2, 1, 3]])
    np.testing.assert_array_equal(choose(obs, physical, scale, pool), [3, 2])
    chosen, redo = expand_if_needed(obs, physical, scale, pool, 0.01)
    np.testing.assert_array_equal(redo, [True, False])
    np.testing.assert_array_equal(chosen, [4, 2])


def test_no_future_window_or_held_out_truth_in_selection():
    t = np.array([np.ones((4, 4)) * (1 + x) for x in GRID + CHECK])
    first, _ = benchmark(t, t, 4)
    changed = t.copy()
    changed[:, 3] *= 2
    changed[5:] += 0.5
    second, _ = benchmark(changed, changed, 4)
    for a, b in zip(first, second, strict=True):
        if a["window"] == "1962":
            for k in ("calls", "recovered", "match", "mae_pp"):
                assert a[k] == b[k]
            if a["method"] == "adaptive3":
                assert 3 <= a["calls"] <= 5
                assert a["match"] == 1
