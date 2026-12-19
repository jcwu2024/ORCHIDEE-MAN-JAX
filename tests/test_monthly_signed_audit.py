"""Synthetic checks of signed overlap, recovery classification and process loss bookkeeping."""

import numpy as np
import pytest

from research.monthly_coarse_graining import process_control
from research.monthly_coarse_graining import signed_audit as audit


def records(gpp):
    obs = np.zeros((len(gpp), 6), dtype=np.float64)
    obs[:, 0] = gpp
    return {"obs": obs, "active": np.ones(len(gpp), dtype=np.int64), "clock": np.arange(len(gpp)) * 48}


def test_strict_overlap_keeps_discrete_gates_and_absolute_tolerance():
    old = records([0.0, 1.0])
    new = records([0.0, 1.0 + 0.5e-8])
    end = {"column.clock": np.array(48), "column.roots": np.array([0.0, 1.0])}
    assert audit.compare_success(old, end, new, end)["passed"]
    new["obs"][0, 0] = 0.5e-8
    result = audit.compare_success(old, end, new, end)
    assert result["zero_mismatches"] == 1 and not result["passed"]
    new["obs"][0, 0] = 0
    new["active"][0] = 2
    assert not audit.compare_success(old, end, new, end)["passed"]


def test_recovered_negative_event_versus_other_failures():
    failed = {"status": "failed", "reason": "JaxRuntimeError: unsupported plant transition at 123 gpp=-5.9e-06"}
    event = audit.negative_event(failed["reason"])
    assert event == {"clock": 123, "gpp": -5.9e-6}
    r = audit.compare_failures(failed, np.array([0.0, -5.9e-6]), np.array([75, 123]))
    assert r["status"] == "strict_failed_signed_ok"
    assert r["negative_recovered"]
    mismatch = audit.compare_failures(failed, np.array([0.0, +5.9e-6]), np.array([75, 123]))
    assert not mismatch["negative_recovered"]
    different = {"status": "failed", "reason": "negative value in another gate"}
    other = audit.compare_failures(different, np.array([0.0, -5.9e-6]), np.array([75, 123]))
    assert other["strict_negative_event"] is None and "negative_recovered" not in other
    assert audit.compare_failures({"status": "ok"}, reason="signed failed")["passed"] is False


def test_conditional_loss_and_site_equal_aggregation():
    truth = np.array([0.0, 1.0, 2.0])
    draw = np.array([0.0, 0.2, 0.4])
    phys = np.column_stack((truth, draw))
    values = phys.copy()
    values[0, 0] = -0.01
    values[1, 1] = 0.3
    autonomous = np.array([0.0, 1.0, 1.5])
    c = audit.conditional_metrics(
        values,
        phys,
        process_control.oracle(values, truth, draw),
        process_control.oracle(phys, truth, draw),
        truth,
        draw,
        autonomous,
        np.array([48, 96, 144]),
    )
    assert c["passed"] and c["conditional_negative"] == [{"clock": 48, "gpp": -0.01}]
    assert c["conditional_gpp"]["daily_abs"] == pytest.approx(0.01)
    assert c["autonomous_gpp"]["daily_abs"] == pytest.approx(0.5)
    assert (
        audit.condition_summary(
            {
                "a": {"arms": {"base": {"condition": c}, "arm2": {"condition": c}}},
                "b": {"arms": {"base": {"status": "failed"}}},
            }
        )["all_arms"]["available_arms"]
        == 2
    )
    assert (
        audit.condition_summary(
            {
                "a": {"arms": {"base": {"condition": c}}},
                "b": {"arms": {"base": {"status": "failed"}}},
            }
        )["base"]["planned_arms"]
        == 2
    )
