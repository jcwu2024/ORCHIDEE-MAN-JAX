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
