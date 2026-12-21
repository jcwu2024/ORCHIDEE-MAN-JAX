import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_error as d


def test_support_change_and_annual_reset():
    reset = np.array([0.0, 0.5, 0.5])
    end = np.tile(reset, (2 * d.YEAR, 1))
    end[2 : d.YEAR, 1:] = [0, 1]
    entry = d.root_entry(reset, end)
    assert not entry[3, 1] and entry[d.YEAR, 1]
    losses = d.first_losses(end > 0)
    assert losses[0, 1] == 2 and losses[1, 1] == d.YEAR
    end[3, 1] = 0.1
    with pytest.raises(ValueError, match="reappearance"):
        d.root_entry(reset, end)


def test_root_and_water_categories_and_onset():
    a = np.array([[1, 1], [1, 1], [1, 0], [1, 0]], bool)
    b = np.array([[1, 1], [1, 0], [1, 1], [0, 1]], bool)
    np.testing.assert_array_equal(d.root_categories(a, b), [0, 1, 2, 3])
    np.testing.assert_array_equal(d.regime(np.array([0, 1e-8, 0.5, 1 - 1e-10, 1.0])), [0, 0, 1, 2, 2])
    event = np.zeros(2 * d.YEAR, bool)
    event[2] = True
    np.testing.assert_array_equal(d.onset(event)[:4], [0, 0, 1, 2])
    assert np.all(d.onset(event)[d.YEAR :] == 3)


def test_contributions_recover_mae_with_empty_condition(monkeypatch):
    monkeypatch.setattr(d, "WINDOWS", {"early": slice(0, 2)})
    e = np.array([[1.0, -3.0], [2.0, 0.0]])
    mask = np.array([[True, True], [True, False]])
    classes = np.array([[0], [1]])
    rows = d.partition(dict(site="a", arm="base"), "level", "root", ("a", "b", "c"), classes, e, mask)
    assert sum(r["share"] for r in rows) == 1
    assert sum(r["contribution"] for r in rows) == 2
    assert rows[2]["contribution"] == 0 and rows[2]["conditional_mae"] is None
    assert rows[0]["conditional_bias"] == -1


def test_loss_events_associate_first_discrepancy_and_future_days():
    reset = np.array([0.0, 0.5, 0.5])
    n = d.e.DAYS
    a = np.tile(reset, (n, 1))
    b = a.copy()
    a[20 : d.YEAR, 1:] = [0, 1]
    b[10 : d.YEAR, 1:] = [0, 1]
    err = np.ones((n, 2))
    err[10] = 2.0
    err[11:18] = 3.0
    light = np.ones_like(err, bool)
    layers, rows = d.layers_and_events({}, reset, a, b, d.root_entry(reset, a), d.root_entry(reset, b), err, light)
    layer = next(row for row in layers if row["window"] == "early" and row["layer"] == 2)
    assert layer["timing_bias"] == -10 and layer["earlier"] == 0.25 and layer["missing"] == 10 / (4 * d.YEAR)
    parts = {
        r["period"]: r for r in rows if r["window"] == "early" and r["layer"] == 2 and r["direction"] == "pred_earlier"
    }
    assert parts["before30"]["conditional_mae"] == 1
    assert parts["event"]["conditional_mae"] == 2
    assert parts["after01_07"]["conditional_mae"] == 3
