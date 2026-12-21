import copy

import pytest

from research.monthly_coarse_graining import bridge_nodes_cost as cost


def twins():
    rows = []
    for m in cost.b.MODES:
        rec = dict.fromkeys(
            (*cost.fit.TIED, "pilot", "fields", "parameters", "learning_rate", "seed", "physics"), "same"
        )
        rec["mode"] = m
        rec["epochs"] = [
            dict(epoch=i, order=str(i), steps=len(order), length=n, daily_exposures=cost.b.roll.N)
            for i, (n, order) in enumerate(cost.b.schedule(71), 1)
        ]
        rows.append(rec)
    return rows


def test_common_history_and_windows():
    rows = twins()
    cost.check_group(rows)
    for k in ("order", "daily_exposures", "steps", "length"):
        bad = copy.deepcopy(rows)
        bad[0]["epochs"][-1][k] = -1
        with pytest.raises(ValueError, match="order mismatch"):
            cost.check_group(bad)
    for k in ("initial", "nodes", "archive", "pilot", "source", "dz"):
        bad = copy.deepcopy(rows)
        bad[0][k] = "different"
        with pytest.raises(ValueError, match="training mismatch"):
            cost.check_group(bad)
