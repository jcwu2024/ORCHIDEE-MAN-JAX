from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_eval as trial
from research.monthly_coarse_graining import bridge_eval_summary as summary
from research.monthly_coarse_graining import window_long as long

SITES = ("s1", "s2", "s3", "s4")


def examples():
    records = []
    for b, f, seed, m, site in product(summary.BACKENDS, trial.FAMILIES, trial.SEEDS, trial.MODES, SITES):
        value = dict(short=2.0, more=1.5, extended=1.0)[m]
        records.append(
            dict(
                backend=b, family=f, seed=seed, mode=m, site=site, status="ok", **dict.fromkeys(summary.METRICS, value)
            )
        )
    return records


def result(rows, backend="strict", scope="full", compare="extended"):
    _, _, contrasts, loo = summary.aggregate(SITES, rows)
    return next(r for r in contrasts if (r["backend"], r["scope"], r["compare"]) == (backend, scope, compare)), loo


def test_complete_panel_excludes_groups_with_one_missing_method_site():
    rows = examples()
    for r in rows:
        if (r["backend"], r["family"], r["seed"], r["mode"], r["site"]) == ("strict", "m48", 43, "more", "s1"):
            r["status"] = "failed"
        if r["backend"] == "strict" and r["family"] == "m48" and r["seed"] == 43:
            r["T"] = dict(short=2.0, more=3.0, extended=10.0)[r["mode"]]
    strict, _ = result(rows)
    common, _ = result(rows, scope="matched")
    signed, _ = result(rows, backend="signed")
    assert strict["n_groups"] == 7 and strict["n_pairs"] == 28
    assert strict["delta_T"] == -1.0 and strict["favorable"] and strict["interpretation"] == "favorable"
    # At s1 the omitted group does not contribute, at the other sites all eight do.
    assert common["n_groups"] == 8 and common["n_pairs"] == 31
    assert common["delta_T"] == pytest.approx((-1 + 3 * (1 / 8)) / 4)
    assert signed["n_groups"] == 8


def test_no_complete_panel_retains_pairs_without_a_primary_call():
    rows = examples()
    for r in rows:
        if r["backend"] == "strict" and r["mode"] == "more" and r["site"] == "s4":
            r["status"] = "failed"
    primary, loo = result(rows)
    paired, _ = result(rows, scope="matched")
    assert primary["n_groups"] == primary["n_pairs"] == 0
    assert primary["interpretation"] == "not_evaluable" and "favorable" not in primary
    assert paired["n_pairs"] == 24 and "favorable" not in paired
    assert all(r["backend"] == "signed" for r in loo)


def test_favorable_requires_biomass_and_enough_complete_groups_and_signed_agreement():
    rows = examples()
    for r in rows:
        if (
            r["backend"] == "strict"
            and r["mode"] == "more"
            and r["site"] == "s1"
            and (r["family"] != "m48" and (r["family"], r["seed"]) != ("m96", 43))
        ):
            r["status"] = "failed"
    favorable, _ = result(rows)
    assert favorable["n_groups"] == 3 and favorable["favorable"] and favorable["interpretation"] == "preliminary"
    for r in rows:
        if r["backend"] == "strict":
            r["status"] = "ok"
        if r["backend"] == "signed" and r["mode"] == "extended":
            r["AGB_abs_error"] = 3.0
    favorable, _ = result(rows)
    signed, _ = result(rows, backend="signed")
    assert favorable["n_groups"] == 8 and favorable["favorable"] and favorable["interpretation"] == "preliminary"
    assert not signed["favorable"]
    for r in rows:
        if r["backend"] == "strict" and r["mode"] == "extended":
            r["BGB_abs_error"] = 3.0
    unfavorable, _ = result(rows)
    assert not unfavorable["favorable"] and unfavorable["interpretation"] == "unfavorable"


def test_leave_one_out_keeps_the_initial_complete_groups():
    rows = examples()
    for r in rows:
        if r["mode"] == "extended":
            r["T"] = 1.0 if r["site"] != "s1" else 6.0
    primary, loo = result(rows)
    assert primary["delta_T"] > 0 and primary["n_better_T"] == 3 and not primary["favorable"]
    removal = next(r for r in loo if (r["backend"], r["compare"], r["excluded"]) == ("strict", "extended", "s1"))
    assert removal["n_pairs"] == 24 and removal["delta_T"] == -1.0 and removal["reversed_T"]


def test_stock_growth_is_measured_against_end_1986():
    p = np.ones((long.DAYS, 6))
    h = p.copy()
    h[: 24 * 365, 2] += 1.0
    h[24 * 365 :, 2] += 3.0
    h[: 24 * 365, 3] += 2.0
    h[24 * 365 :, 3] -= 0.5
    saved = long.periods(p, h)
    metrics = summary.score(p, h, saved)
    assert metrics["AGB_net_error"] == 2.0
    assert metrics["AGB_error"] == metrics["AGB_abs_error"] == 3.0
    assert metrics["BGB_net_error"] == -2.5
    assert metrics["BGB_abs_net_error"] == 2.5
    assert metrics["BGB_error"] == -0.5 and metrics["BGB_abs_error"] == 0.5
    assert metrics["T"] == pytest.approx(sum(metrics[n] for n in long.OBS) / 6)


def test_reject_previously_long_or_not_six_year_training_sites():
    active = set(SITES) | {trial.CONTROL_SITE}
    meta = dict(contract=dict(years=dict.fromkeys(active, 6)))
    trial.check_training_sites(meta, active, SITES)
    with pytest.raises(ValueError):
        trial.check_training_sites(meta, active, (*SITES[:3], trial.CONTROL_SITE))
    meta["contract"]["years"]["s1"] = 24
    with pytest.raises(ValueError):
        trial.check_training_sites(meta, active, SITES)


def test_secondary_transfer_uses_identical_complete_groups_and_keeps_winner_reversal():
    old_sites = tuple(f"o{i}" for i in range(8))
    old = []
    for r in examples():
        if r["site"] != "s1":
            continue
        for site in old_sites:
            copy = dict(r, site=site)
            copy["T"] = dict(short=2.0, more=1.0, extended=1.5)[r["mode"]]
            if (r["backend"], r["family"], r["seed"], r["mode"], site) == ("strict", "m48", 43, "short", "o0"):
                copy["status"] = "failed"
            old.append(copy)
    new = examples()
    for r in new:
        if (r["backend"], r["family"], r["seed"], r["mode"], r["site"]) == ("strict", "m96", 43, "more", "s1"):
            r["status"] = "failed"
    result = summary.same_model_transfer(old_sites, SITES, old, new)
    row = next(r for r in result if (r["backend"], r["scope"], r["compare"]) == ("strict", "common_panel", "extended"))
    assert (row["old_complete_groups"], row["new_complete_groups"], row["common_groups"]) == (7, 7, 6)
    assert row["old_delta_T"] == -0.5 and row["new_delta_T"] == -1.0
    assert row["old_winner_T"] == "more" and row["new_winner_T"] == "extended"
    assert row["winner_reversed_T"] and not row["contrast_sign_reversed_T"]
    for r in old:
        if r["backend"] == "strict" and (r["family"], r["seed"]) != ("m96", 43):
            r["status"] = "failed"
    result = summary.same_model_transfer(old_sites, SITES, old, new)
    row = next(r for r in result if (r["backend"], r["scope"], r["compare"]) == ("strict", "common_panel", "extended"))
    assert row["status"] == "not_evaluable" and row["common_groups"] == 0 and "old_delta_T" not in row
