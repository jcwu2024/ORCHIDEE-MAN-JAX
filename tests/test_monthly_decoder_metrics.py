"""Diagnostics use the rollout clock, proposal masks, and physical layers."""

import json

import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.decoder_metrics import summarize
from research.monthly_coarse_graining.water_ledger import Labels, Output


def fixture():
    shape = (3, 48)
    nodes = (*shape, 11)
    dz = np.r_[0.0, 2.0 ** np.arange(10)]
    mc = np.full(nodes, hy.USDA_MCW[1] + 0.001)
    roots = np.zeros(nodes)
    roots[..., 1] = 1.0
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
        limit_out=np.zeros(shape),
    )
    target = Labels(
        np.zeros((*shape, 13)),
        np.zeros(shape, bool),
        np.zeros(shape, bool),
        np.zeros(shape),
    )
    out = Output(
        Soil(mc.copy(), roots.copy(), us.copy()),
        np.zeros(shape),
        f["under"].copy(),
        f["runoff"].copy(),
        f["drain"].copy(),
        f["limit_out"].copy(),
        mc.copy(),
        mc.copy(),
        f["sink"].copy(),
        np.zeros(shape),
        np.ones(shape, bool),
        np.zeros(shape),
    )
    return f, target, target.proposal.copy(), out


def test_entry_clock_and_root_run():
    f, target, q, out = fixture()
    # These steps affect the next entry, including the cross-day boundary.
    out.soil.us[0, -1] = 0
    out.soil.us[1, 3] = 0
    f["humrel"][1, 5] = f["humrel"][1, 6] = 0
    f["swdown"][1, 6] = 0

    # A transient mask flip is counted only in root_steps.
    out.soil.roots[0, 0] = 0.0
    out.soil.roots[1:, -1] = 0.0
    continuous = summarize(f, target, q, out, continuous=True)
    reset = summarize(f, target, q, out, continuous=False)
    assert continuous["gate_steps"] == 4
    assert reset["gate_steps"] == 3
    assert continuous["light_gate_steps"] == 3
    assert reset["light_gate_steps"] == 2
    assert continuous["missed_light_supply_steps"] == 2
    assert reset["missed_light_supply_steps"] == 1
    assert continuous["false_light_supply_steps"] == 1
    assert continuous["h_mae"] == pytest.approx(1.6 / 144)
    assert continuous["root_steps"] == 3
    assert continuous["root_days"] == 2
    assert continuous["first_root_day"] == 2
    assert continuous["longest_root_run_days"] == 2


def test_channel_masks_signed_faces_and_independent_windows():
    f, target, q, out = fixture()
    q[..., 0] = np.nan
    q[..., 12] = 999.0
    target.alpha_mask[0, 1] = target.alpha_mask[2, 6] = True
    q[0, 1, 0], q[2, 6, 0] = 2.0, -4.0
    target.b_mask[0, 0] = True
    q[0, 0, 12] = 0.25
    q[:, 0, 1] = [1.0, 2.0, -1.0]
    q[1, 0, 2] = -4
    q[..., 11] = 0.125

    continuous = summarize(f, target, q, out, continuous=True)
    reset = summarize(f, target, q, out, continuous=False)
    alpha = continuous["channels"]["alpha"]
    assert alpha == dict(count=2, mae=3.0, rmse=np.sqrt(10.0), bias=-1.0, max_abs=4.0)
    assert continuous["channels"]["b"]["count"] == 1
    assert continuous["channels"]["b"]["bias"] == 0.25
    assert continuous["channels"]["D"]["count"] == 144
    assert continuous["channels"]["D"]["bias"] == 0.125
    assert continuous["face_bias"]["F1"] == dict(signed_sum_mm=2.0, peak_abs_cumulative_mm=3.0)
    assert reset["face_bias"]["F1"] == dict(signed_sum_mm=2.0, peak_abs_cumulative_mm=2.0)
    assert continuous["net_face_bias"]["2"]["signed_sum_mm"] == 6.0
    assert continuous["net_face_bias"]["1"]["signed_sum_mm"] == -2.0
    assert continuous["cumulative_scope"] == "continuous_window"
    assert reset["cumulative_scope"] == "daily_reset"
    assert continuous["root_days"] == 0
    assert continuous["first_root_day"] is None
    assert continuous["longest_root_run_days"] == 0

    target.b_mask[:] = False
    unavailable = summarize(f, target, q, out, continuous=False)
    assert unavailable["channels"]["b"] == dict(count=0, mae=None, rmse=None, bias=None, max_abs=None)
    json.dumps(unavailable, allow_nan=False)


def test_wilting_uses_layer_integral_and_signed_storage_and_flows():
    f, target, q, out = fixture()
    # Layer 2's node remains above wilting but both neighbors draw its
    # integrated layer below. With dz[1]=1, dz[2]=2, the margin is -0.002625 mm.
    out.soil.mc[0, 4, [0, 2]] = hy.USDA_MCW[1] - 0.01
    out.soil.mc[-1, -1, -1] += 0.001
    out.balance[0, 0] = -0.2
    out.feasible[0, 0] = False
    out.sink[0, 0, 1] -= 0.01
    out.drain[0, 0] = 0.2
    out.runoff[0, 0] = 0.1
    out.limit[0, 0] = 0.5
    report = summarize(f, target, q, out, continuous=True)
    layer = report["wilting"]["2"]
    assert layer["threshold_mismatches"] == 1
    assert layer["teacher_margin_min_mm"] == pytest.approx(0.0015)
    assert layer["predicted_margin_min_mm"] == pytest.approx(-0.002625)
    assert report["end_storage_gap_mm"] == pytest.approx(0.256)
    assert report["max_balance_mm"] == 0.2
    assert report["infeasible_steps"] == 1
    assert report["signed_take_gap_mm"] == pytest.approx(-0.01)
    assert report["signed_drain_gap_mm"] == pytest.approx(0.2)
    assert report["signed_runoff_gap_mm"] == pytest.approx(0.1)
    assert report["limit_mae"] == pytest.approx(0.5 / 144)
    assert report["mc_max"] == pytest.approx(0.011)
    assert report["mc_rmse"] == pytest.approx(np.sqrt((2 * 0.011**2 + 0.001**2) / (144 * 11)))
    json.dumps(report, allow_nan=False)
