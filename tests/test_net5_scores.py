"""D8 paired scoring and failure accounting on synthetic annual series."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import joint_plan as plan
from research.monthly_coarse_graining import net5_common as study
from research.monthly_coarse_graining import net5_eval as ev
from research.monthly_coarse_graining import net5_scores as score


def mock():
    data = {}
    for s in score.jc.SITES:
        for m in score.MODELS:
            for mode in score.ev.MODES:
                true = np.zeros((50, 6))
                sim = np.zeros_like(true)
                sim[:, 0] = np.arange(1, 51) * (1 if m == "C" else 0.5)
                sim[:, 1] = -2 * sim[:, 0]
                data[s, m, mode] = dict(
                    use=s,
                    metrics=score.scores.metrics(true, sim),
                    physical=true,
                    annual=sim,
                    row=dict(site=s, strict_pair=1, model=m, mode=mode, status="ok"),
                    process=np.zeros((50, 4, 2)),
                )
    return data


def test_groups_match_exact_site_pairs_and_omissions():
    data = mock()
    cohorts = score.cohorts()
    assert len(cohorts["train_strict"]) == 8 and len(cohorts["train_method"]) == 6
    assert set(cohorts["new4"]) == set(plan.UNSEEN) - {plan.HARD}
    assert set(cohorts["omit_143_219_323"]) == {"307.0-087.0", "329.0-085.0"}
    assert set(cohorts["train"]).isdisjoint(cohorts["unseen"])
    results = score.groups(data, cohorts)
    assert score.decision(results, [])["default_candidate"]
    for r in results:
        scale = 2 if r["stock"] == "BGB" else 1
        exact = dict(mae=25.5, net5_mae=5, late_net_abs=15)
        assert r["common"] == r["n"] == r["better"]
        assert r["C"] == scale * exact[r["metric"]]
        assert r["delta"] == -0.5 * r["C"]
        if r["metric"] == "late_net_abs":
            assert r["G_low"] == (r["n"] if scale == 2 else 0)


def test_failure_keeps_denominator_and_cannot_be_offset_by_signed():
    data = mock()
    failed = data[plan.HARD, "G", "strict"]
    failed["row"].update(status="failed", reason="negative day", first_failure=48)
    failed["metrics"] = None
    pairs, sites, failures = score.contrast(data)
    results = score.groups(data, score.cohorts())
    assert len(pairs) == 38 and len(sites) == 76 and failures == [plan.HARD]
    assert not score.decision(results, failures)["default_candidate"]
    for r in results:
        if r["group"] == "unseen":
            assert r["n"] == r["C_ok"] == 5 and r["common"] == r["G_ok"] == (4 if r["mode"] == "strict" else 5)
        if r["group"] == "hard" and r["mode"] == "strict":
            assert r["common"] == 0 and "delta" not in r
    data[plan.HARD, "G", "signed"]["use"] = "mismatched station"
    with pytest.raises(ValueError, match="unequal"):
        score.groups(data, score.cohorts())


def test_stock_guard_and_increment_criterion_are_separate():
    rows = score.groups(mock(), score.cohorts())
    stock = next(r for r in rows if r["mode"] == "strict" and r["group"] == "train" and r["metric"] == "mae")
    stock["G"] = stock["C"] * 1.051
    assert not score.decision(rows, [])["default_candidate"]
    stock["G"] = stock["C"] * 1.05
    assert score.decision(rows, [])["default_candidate"]
    for group in ("new4", "unseen"):
        r = next(r for r in rows if r["mode"] == "strict" and r["group"] == group and r["metric"] == "late_net_abs")
        r["delta"] = 0
        verdict = score.decision(rows, [])
        assert not verdict["stable_on_three_single_omissions"]
        assert verdict["default_candidate"] == (group == "new4")


def test_matching_history_rejects_order_or_scale_change():
    def entry(i):
        return dict(
            step=i + 1,
            key=[i // 140, i % 10, study.TRAIN[i % 14]],
            days=18250,
            terms=[0.0] * 15,
            summary=[0.0] * 9,
            net5=[1.0, 2.0],
            scale=[3.0, 4.0],
            grad_norm=2.0,
            update_norm=0.01,
            original=0.0,
            loss=0.3,
        )

    h = [entry(i) for i in range(280)]
    b = dict(order=deepcopy([x["key"] for x in h]))
    assert set(ev.trace(h, b)) == set(study.TRAIN)
    h[14]["scale"][0] += 1
    with pytest.raises(ValueError, match="scale"):
        ev.trace(h, b)
    h[14]["key"][-1] = plan.HARD
    with pytest.raises(ValueError, match="update"):
        ev.trace(h, b)


def test_independent_label_scales_signed_and_first_window():
    obs = np.zeros((18250, 6))
    obs[364::365, 2] = np.arange(1, 51) * -3
    obs[364::365, 3] = 5
    np.testing.assert_allclose(ev.label_scales(obs), [1.5, 0.25])
