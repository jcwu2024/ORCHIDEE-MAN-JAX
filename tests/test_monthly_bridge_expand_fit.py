"""Trainer-only controls for B15b. No physical data required."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import bridge_expand_fit as fit


def test_final_only_and_seed_identity():
    for phase, seed in (("pilot", 17), ("short", 43)):
        with pytest.raises(ValueError):
            fit.folder(Path("root"), phase, seed)
    with pytest.raises(ValueError, match="final fit"):
        fit.verify_fit(Path("root"), fit.folder(Path("root"), "pilot", 43))


def test_repeated_update_gate():
    tasks = [(1, [("old", "base"), ("short", "vc90")])]
    years = dict(old=24, short=6, new=24)
    sample = fit.pilot_plan(tasks, years, "new")
    assert sample == [(1, [("short", "vc90"), ("new", "base")])]
    assert tasks[0][1][0] == ("old", "base")
    proof = dict(pass_all=True, max_abs=0.0, count=10)
    row = dict(examples=[dict(years=6), dict(years=24)], update=0.0001)
    r = dict(
        history=[row], prefix={k: proof.copy() for k in fit.data.ARMS}, repeat=dict(row=proof.copy(), tree=proof.copy())
    )
    fit.check_pilot(r, sample, "new")
    for where, key in ((r["repeat"], "row"), (r["repeat"], "tree"), (r["prefix"], "base")):
        where[key]["max_abs"] = 2e-8
        with pytest.raises(ValueError):
            fit.check_pilot(r, sample, "new")
        where[key] = proof.copy()
    row["update"] = 0
    with pytest.raises(ValueError):
        fit.check_pilot(r, sample, "new")


def test_pilot_both_windows():
    with pytest.raises(ValueError, match="windows"):
        fit.pilot_plan([(1, [("a", "base")])], dict(a=6, b=6), "b")
