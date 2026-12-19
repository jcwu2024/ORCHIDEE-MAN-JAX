"""Horizon diagnostics preserve continuous entry clocks and physical units."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.decoder_metrics import summarize as legacy
from research.monthly_coarse_graining.horizon_metrics import daily, summarize
from research.monthly_coarse_graining.water_ledger import Labels, Output


def fixture(n):
    shape = (n, 48)
    nodes = (*shape, 11)
    dz = np.r_[0.0, 2.0 ** np.arange(10)]
    mc = np.full(nodes, 0.2)
    roots = np.zeros(nodes)
    roots[..., 1] = 1
    us = roots * 0.4
    f = dict(
        dz=np.broadcast_to(dz, nodes),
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


def test_periods_and_carried_entries():
    f, labels, q, out = fixture(101)
    # A mismatch at each window boundary is counted at the following entry.
    out.soil.us[6, -1] = 0
    out.soil.us[83, -1] = 0
    out.limit[6, -1] = 0.2
    out.limit[83, -1] = 0.3
    out.soil.roots[6:9, -1] = 0
    out.soil.roots[83:86, -1] = 0
    out.balance[7, 0] = -0.25
    out.feasible[7, 0] = False
    out.under[7, 0] = True
    out.sink[7, 0, 1] -= 0.04
    before = f["inlet_us"].copy()
    report = summarize(f, labels, q, out)
    days = daily(f, labels, q, out)
    assert set(report) == {"full", "early", "dry", "rewet", "fit"}
    assert all(set(x) == set(report["full"]) for x in report.values())
    assert report["dry"]["light_gate_steps"] == report["rewet"]["light_gate_steps"] == 1
    assert report["dry"]["unmet_demand_mm"] == pytest.approx(0.04)
    assert report["dry"]["signed_take_gap_mm"] == pytest.approx(-0.04)
    assert report["dry"]["potential_limit_exposure_mm"] == pytest.approx(0.6)
    assert report["rewet"]["potential_limit_exposure_mm"] == pytest.approx(0.4)
    assert report["early"]["first_root_day"] == 7
    assert report["dry"]["first_root_day"] == 8
    assert report["dry"]["longest_root_run_days"] == 2
    assert report["rewet"]["first_root_day"] == 85
    assert report["full"]["longest_root_run_days"] == 3
    assert report["dry"]["max_balance_mm"] == 0.25
    assert report["dry"]["infeasible_steps"] == report["dry"]["under_steps"] == 1
    assert days["light_gate_steps"][7] == 1
    assert days["potential_limit_exposure_mm"][7] == pytest.approx(0.6)
    assert all(v.shape == (101,) for v in days.values())
    np.testing.assert_array_equal(f["inlet_us"], before)
    json.dumps(report, allow_nan=False)


def test_full_matches_legacy_and_seven_days():
    f, labels, q, out = fixture(7)
    out.soil.mc[0, 0, 1] += 0.01
    out.soil.us[0, -1] = 0
    out.soil.roots[3:5, -1] = 0
    out.limit[2, 2] = 0.7
    out.drain[3, 1] = 0.2
    current = summarize(f, labels, q, out)
    reference = legacy(f, labels, q, out, continuous=True)
    assert set(current) == {"full"}
    for key in (
        "mc_rmse",
        "mc_max",
        "h_mae",
        "root_days",
        "root_steps",
        "first_root_day",
        "longest_root_run_days",
        "gate_steps",
        "light_gate_steps",
        "limit_mae",
        "max_balance_mm",
        "end_storage_gap_mm",
        "signed_take_gap_mm",
        "signed_drain_gap_mm",
        "under_errors",
    ):
        assert current["full"][key] == pytest.approx(reference[key])


def test_rejects_bad_shape_and_nonfinite():
    f, labels, q, out = fixture(7)
    with pytest.raises(ValueError, match="complete unbatched"):
        summarize(f, labels, q[:6], out)
    out.soil.us[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite.*us"):
        daily(f, labels, q, out)
