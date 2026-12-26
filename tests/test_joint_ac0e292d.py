"""Scope and training gates for the bounded D7 experiment."""

import csv

import pytest

from research.monthly_coarse_graining import joint_plan as plan
from research.monthly_coarse_graining import multisoil_common as common


def test_d7_scope():
    rows = list(csv.DictReader(common.roster.TABLE.read_text(encoding="utf8").splitlines(), delimiter="\t"))
    assert [plan.check(s, rows) for s in plan.SITES] == [3, 5] * 4
    assert len(set(plan.OLD + plan.EXTRA + plan.UNSEEN)) == 19
    assert plan.HARD in plan.UNSEEN
    for s in (*plan.PREVIOUS, plan.HARD, "249.0-113.0", "281.0-089.0", "221.0-087.0"):
        with pytest.raises(ValueError, match="outside"):
            plan.check(s, rows)
    next(r for r in rows if r["site"] == plan.EXTRA[0])["block_roles"] = "test"
    with pytest.raises(ValueError, match="static evidence"):
        plan.check(plan.EXTRA[1], rows)


def test_use_budget_prevents_cancellation_and_ignores_no_years():
    import numpy as np

    from research.monthly_coarse_graining import joint_use as u

    a = np.ones((18250, 10))

    def budget(b, humidity=0):
        jan = dict(peak_scaled=1.1, max_abs=dict.fromkeys(u.BOUNDARY, 0))
        dec = dict(peak_scaled=1.1, max_abs={v[0]: 0 for v in u.BOUNDARY.values()})
        jan["max_abs"]["next_qsurf"] = humidity
        return u.budget(a, b, dict(daily=u.pairs.check.ten(a, b), january=jan, december=dec))

    assert budget(a)["processes"]
    assert not budget(a, 2e-7)["processes"]
    b = a.copy()
    b[:300, 1] += np.tile([0.0005, -0.0005], 150)
    result = budget(b)
    assert result["biomass"] and not result["processes"]
    b = a.copy()
    b[364, 2] += 0.0007
    b[6 * 365 - 1, 2] -= 0.0007
    assert not budget(b)["biomass"]
    b = a.copy()
    b[45, 0] = -1
    assert budget(b)["signs"] == 1 and not budget(b)["biomass"]
    b[100, 1] = np.nan
    with pytest.raises(ValueError):
        budget(b)
