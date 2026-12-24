"""The log and endpoint summaries are different estimands."""

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_training as g


def test_station_balanced_log_uses_every_configuration_once():
    steps = [dict(terms=[float(a == "base")]*15, loss=2.*(a == "base"), key=[i, "s", a])
             for i, a in enumerate(("base", "b", "c", "d", "e", "base", "b", "c", "d"))]
    row, = g.balance(steps)
    assert row["original_visits"] == 2 and row["total"] == pytest.approx(.4)
    assert row["temperature_term"] == row["moisture_term"] == .2
    assert row["stock_share"] == pytest.approx(.2)
    with pytest.raises(ValueError, match="partial"):
        g.balance(steps[:-1])


def test_offset_and_increment_have_different_end_stock_scores():
    y = np.full(50, 20.)
    x = y + 1
    x[35:] = y[35:] - 1
    summary = g.endpoint_index(x, y)
    assert summary["end_term"] == .5 and summary["late_mae"] == 1
    assert summary["train_gain5"] == 0 and summary["late_net"] == 2
    assert summary["ceiling_1981_95"] == 1
    y[:5] = 0
    z = g.endpoint_index(x, y)
    assert z["ceiling_1961_65"] == 4 and z["ceiling_1981_95"] == 1
