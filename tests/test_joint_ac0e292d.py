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


def test_internal_diagnostics_are_unseen_sites_but_not_unseen_blocks():
    from research.monthly_coarse_graining import joint_results as results

    rows = {s: dict(site=s, fit_allowed=s not in plan.UNSEEN) for s in results.jc.SITES}
    results.block_exposure(rows.values())
    unseen = [rows[s] for s in plan.UNSEEN]
    assert [r["same_block_other_d4"] for r in unseen] == [6, 11, 6, 1, 1]
    assert [r["same_block_other_expanded"] for r in unseen] == [0, 0, 0, 0, 1]
    assert [r["same_block_other_unseen"] for r in unseen] == [1, 0, 1, 0, 0]
    rows[plan.HARD]["fit_allowed"] = True
    with pytest.raises(ValueError, match="internal diagnostic"):
        results.block_exposure(rows.values())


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


def test_nominal_scores_split_old_stock_from_late_growth():
    import numpy as np

    from research.monthly_coarse_graining import joint_scores as scores

    ref = np.zeros((50, 6))
    ref[:, 0] = np.arange(1, 51)
    pred = ref.copy()
    pred[:, 0] += 2
    pred[35:, 0] -= np.arange(1, 16)
    values = scores.metrics(ref, pred)
    assert values["late_net_true_AGB"] == 15
    assert values["opening_bias_AGB"] == 2
    assert values["late_net_pred_AGB"] == 0
    assert values["late_net_abs_AGB"] == values["late_net1_mae_AGB"] * 15 == 15
    assert values["end_bias_AGB"] == -13
    assert values["late_net5_mae_AGB"] == 5
    assert values["net1_mae_AGB"] == 17 / 50
    assert values["net5_mae_AGB"] == (2 + 1 + 2 + 3 + 4 + 5 * 11) / 46
    assert values["mae_BGB"] == 0
    with pytest.raises(ValueError):
        scores.metrics(ref[1:], pred)


def test_common_support_keeps_failures_in_denominator():
    from research.monthly_coarse_graining import joint_scores as scores

    sites, models = plan.EXTRA, ("M96", "C")
    proof = {
        (s, m, "strict"): dict(use=s, metrics=None if (s, m) == (sites[0], "C") else {}) for s in sites for m in models
    }
    shared, counts = scores.comparison(proof, sites, models, "strict")
    assert shared == list(sites[1:])
    assert counts == {"M96": 4, "C": 3}
    proof[sites[2], "C", "strict"]["use"] = "changed"
    with pytest.raises(ValueError):
        scores.comparison(proof, sites, models, "strict")


def test_annual_rows_start_from_zero_and_keep_a_physical_reference():
    import numpy as np

    from research.monthly_coarse_graining import joint_results as results

    truth = np.broadcast_to(np.arange(1, 51)[:, None], (50, 6))
    record = dict(metrics={}, physical=truth, annual=truth * 2, process=np.zeros((50, 4, 2)))
    rows = list(results.annual_rows({(plan.HARD, "A", "strict"): record}))
    assert len(rows) == 50
    assert rows[0]["network_net1_AGB"] == 2 and "network_net5_AGB" not in rows[0]
    assert rows[4]["network_net5_AGB"] == 10 and rows[4]["jax_net5_AGB"] == 5
    assert rows[-1]["network_net5_AGB"] == 10
    assert len(results.tsv(rows).splitlines()) == 51
    with pytest.raises(ValueError):
        results.tsv([dict(stocks=np.nan)])


def test_study_archive_extra_member_and_digest(tmp_path):
    import zipfile

    from research.monthly_coarse_graining import joint_bundle as archive
    from research.monthly_coarse_graining.delivery_capture import sha

    key = archive.jc.OUT.as_posix() + "/fit/A-01/example"
    index = {key: dict(size=1, sha256=sha(b"x"))}
    file = tmp_path / "study.zip"
    with zipfile.ZipFile(file, "x") as z:
        z.writestr(key, b"x")
    archive.verify_zip(file, index, tmp_path / "restored")
    assert (tmp_path / "restored" / key).read_bytes() == b"x"
    with pytest.raises(ValueError):
        archive.verify_zip(file, {key: dict(size=1, sha256=sha(b"z"))})
    with pytest.raises(ValueError):
        archive.member_ok(archive.jc.OUT.as_posix() + "/../../other")
    with zipfile.ZipFile(file, "a") as z:
        z.writestr("foreign", b"")
    with pytest.raises(ValueError):
        archive.verify_zip(file, index)


def test_canopy_trace_counts_inclusive_edges_only_when_foliage_exists():
    import numpy as np

    from research.monthly_coarse_graining import joint_canopy as canopy

    lai = np.zeros(18250)
    lai[0:3] = [2.99, 3, 3.01]
    rows = list(canopy.years("A", lai, np.arange(20), np.zeros((50, 6))))
    assert rows[0]["reach3"] == 3 and rows[0]["reach4"] == 2
    assert len(rows) == 50 and rows[1]["mean_layers"] == 0
