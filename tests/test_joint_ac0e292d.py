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


def test_update_pool_and_equal_budget():
    from research.monthly_coarse_graining import joint_common as jc
    from research.monthly_coarse_graining import joint_fit as fit

    def sample(s):
        return dict(site=s, group=jc.group(s), train=True, supervision=True, strict=s in plan.OLD[:6])

    old = {s: sample(s) for s in plan.OLD}
    all_rows = {s: sample(s) for s in plan.OLD + plan.EXTRA}
    assert fit.pools("S", old) == (plan.OLD[:6], plan.OLD[:6])
    assert fit.pools("A", old) == fit.pools("B", old) == (plan.OLD, plan.OLD)
    first, second = fit.pools("C", all_rows)
    x = fit.draw(first, 0)
    y = fit.draw(second, 1)
    assert x == fit.draw(plan.OLD, 0) and len(x) == len(y) == 140
    assert {s for _, _, s in y} == set(plan.OLD + plan.EXTRA)
    assert [sum(k[-1] == s for k in y) for s in second] == [10] * 14
    with pytest.raises(ValueError):
        fit.draw(plan.UNSEEN, 1)
    with pytest.raises(ValueError):
        fit.pools("C", dict(all_rows, **{plan.HARD: sample(plan.HARD)}))
    all_rows[plan.EXTRA[0]].update(train=False, supervision=False)
    assert plan.EXTRA[0] not in fit.pools("C", all_rows)[1]


def test_legacy_exposure_and_process_time_alignment():
    from types import SimpleNamespace

    import numpy as np

    from research.monthly_coarse_graining import joint_eval as ev

    assert set(ev.exposure()) == {"021.0-111.0", "319.0-073.0", "101.0-117.0"}
    assert set(ev.PANELS["prior"]).isdisjoint(ev.PANELS["new"])
    assert set(ev.PANELS["prior"] + ev.PANELS["new"]) == set(ev.jc.SITES)
    data = np.arange(18250 * 2).reshape(-1, 2)
    data2 = data.copy()
    data2[365:730] -= 2

    def field(x):
        return SimpleNamespace(**dict.fromkeys(ev.PROCESS, x))

    result = ev.process(field(data2), field(data))
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_array_equal(result[1], [[2, -2]] * 4)
    np.testing.assert_array_equal(result[2:], 0)


def test_bundle_validation_does_not_erase_scientific_failure():
    from research.monthly_coarse_graining import joint_archive as archive

    site = plan.EXTRA[0]
    sample = {
        "native": {"last_clock": 876000},
        "pairs": {"full": True, "native": "n", "through": 2010, "passed": False},
    }
    archive.check_site(site, "reference", sample, {"native": "n", "pairs": "p"})
    with pytest.raises(ValueError):
        archive.check_site(site, "reference", sample, {"native": "x", "pairs": "p"})
    assert not sample["pairs"]["passed"]
