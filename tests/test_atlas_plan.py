from collections import Counter

import pytest

from research.monthly_coarse_graining import atlas_plan as plan


def test_frozen_roles():
    plan.registered()
    assert Counter(r["role"] for r in plan.ROWS.values()) == dict(train=451, dev=68, test=150)
    roles = {}
    for site, r in plan.ROWS.items():
        key = plan.geo.block(r)
        assert roles.setdefault(key, r["role"]) == r["role"]
        if r["role"] == "test":
            assert not r["membership"] and site not in plan.SITES
    assert len(roles) == 107
    assert sum(bool(r["near"]) for r in plan.ROWS.values() if r["role"] == "test") == 61
    assert set(plan.meta.HOLDOUT_DIAGNOSTIC) <= set(plan.TRAIN)


def test_no_crossing():
    final = next(s for s in plan.ROWS if s not in plan.SITES)
    plan.fit_only(plan.TRAIN)
    for wrong in ((), [plan.TRAIN[0]] * 2, [plan.DEV[0]], [final]):
        with pytest.raises(ValueError):
            plan.fit_only(wrong)
    with pytest.raises(ValueError):
        plan.check(final, [])
