"""Seasonal windows preserve the 101-day diagnostics and entry clock."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.margin_check import paired, seasonal
from research.monthly_coarse_graining.water_ledger import Labels, Output


def fixture():
    shape = (365, 48)
    nodes = (*shape, 11)
    dz = np.broadcast_to(np.r_[0.0, 2.0 ** np.arange(10)], nodes)
    mc = np.full(nodes, 0.2)
    roots = np.zeros(nodes)
    roots[..., 1] = 1
    us = roots * 0.4
    f = dict(
        dz=dz,
        final_mc=mc,
        roots=roots,
        inlet_us=us,
        humrel=us.sum(-1),
        swdown=np.ones(shape),
        under=np.zeros(shape, bool),
        sink=us * 0.1,
        runoff=np.zeros(shape),
        drain=np.zeros(shape),
        limit=np.full(shape, 0.5),
        limit_out=np.full(shape, 0.5),
        potential=np.full(shape, 2.0),
        transpir=np.full(shape, 0.04),
    )
    labels = Labels(np.zeros((*shape, 13)), np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape))
    out = Output(
        Soil(mc.copy(), roots.copy(), us.copy()),
        np.zeros(shape),
        np.zeros(shape, bool),
        np.zeros(shape),
        np.zeros(shape),
        np.full(shape, 0.5),
        mc.copy(),
        mc.copy(),
        f["sink"].copy(),
        np.zeros(shape),
        np.ones(shape, bool),
        np.zeros(shape),
    )
    return f, labels, labels.proposal.copy(), out


def test_full_year_period_boundaries_and_prefix():
    f, labels, q, out = fixture()
    for day in (83, 100):
        out.soil.us[day, -1] = 0
        out.limit[day, -1] = 0.2
    out.soil.roots[99:103, -1] = 0
    out.balance[101, 0] = 0.3
    report = seasonal(f, labels, q, out)
    assert report["fit"]["days"] == 84 and report["rewet"]["days"] == 17
    assert report["later"]["days"] == 264 and report["full"]["days"] == 365
    assert report["rewet"]["light_gate_steps"] == report["later"]["light_gate_steps"] == 1
    assert report["later"]["unmet_demand_mm"] == pytest.approx(0.04)
    assert report["later"]["potential_limit_exposure_mm"] == pytest.approx(0.6)
    assert report["later"]["first_root_day"] == 102
    assert report["later"]["longest_root_run_days"] == 2
    assert report["full"]["longest_root_run_days"] == 4
    assert report["later"]["max_balance_mm"] == 0.3
    json.dumps(report, allow_nan=False)


def test_invalid_values_and_pairs_do_not_drop_failures():
    f, labels, q, out = fixture()
    out.soil.mc[-1, 0, 1] = np.nan
    with pytest.raises(ValueError, match="invalid seasonal mc"):
        seasonal(f, labels, q, out)
    trials = {}
    for seed in (17, 41, 83):
        for group, value in (("C", 1), ("P", 2), ("R", 3)):
            trials[f"feedback_{seed}_{group}"] = {"109": {"fit": {"days": 84, "mc_rmse": value}}}
    result = dict(trials=trials, failures={"feedback_17_P_109_fit": {}})
    rows = paired(result)
    pair = next(
        r for r in rows if r["group"] == "P-C" and r["site"] == "109" and r["period"] == "fit" and r["seed"] == 17
    )
    median = next(
        r for r in rows if r["group"] == "P-C" and r["site"] == "109" and r["period"] == "fit" and r["seed"] == "median"
    )
    assert pair["status"] == "failure" and pair["mc_rmse"] == 1
    assert median["status"] == "incomplete_or_failed" and median["mc_rmse"] == 1
