"""Lightweight checks of the profiling evidence and comparisons."""

import numpy as np
import pytest

from research.monthly_coarse_graining.active_profile import array_digest, compare_arrays, hlo_summary, thread_delta
from research.monthly_coarse_graining.profile_transfer import divergence


def test_thread_cpu_accounting_and_deterministic_order():
    start = {11: (1.0, 0.5), 12: (2.0, 0.25), 14: (1.0, 0.0)}
    end = {11: (1.5, 0.75), 12: (2.125, 0.25), 13: (0.25, 0.0)}
    threads = thread_delta(start, end, {11: "worker", 13: "new"})
    assert [r["id"] for r in threads] == [11, 13, 12]
    assert [r["cpu_s"] for r in threads] == [0.75, 0.25, 0.125]
    assert [r["name"] for r in threads] == ["worker", "new", ""]


def test_numerical_evidence_rejects_different_layout():
    reference = [np.array([1.0, 2.0]), np.array([False, True])]
    unchanged = [x.copy() for x in reference]
    assert compare_arrays(reference, unchanged)["unequal_values"] == 0
    assert array_digest(reference) == array_digest(unchanged)
    changed = [np.array([1.0, 2.0 + 1e-5]), np.array([False, False])]
    report = compare_arrays(reference, changed)
    assert report["unequal_values"] == 2
    assert report["discrete_unequal_values"] == 1
    assert report["max_abs"] == 1.0
    assert array_digest(reference) != array_digest(changed)
    with pytest.raises(ValueError, match="leaf layout"):
        compare_arrays(reference, [reference[0].astype(np.float32), reference[1]])
    with pytest.raises(ValueError, match="leaf count"):
        compare_arrays(reference, reference[:1])


def test_hlo_summary_tracks_parallel_partitions():
    text = """ROOT %x = f64[6] fusion(p), backend_config={"outer_dimension_partitions":["2"]}
%d = dot(%x, %w)
%loop = while(%arg)
%call = custom-call(%y), custom_call_target="ffi"
"""
    result = hlo_summary(text)
    assert result["dots"] == 1
    assert result["fusions"] == 1
    assert result["while_loops"] == 1
    assert result["parallel_partitions"] == {'"2"': 1}
    assert result["custom_calls"] == {"ffi": 1}


def test_full_schedule_distinguishes_early_and_late_weight_trajectory():
    a = np.zeros((360, 7))
    b = a.copy()
    b[87, 0] = 1e-4
    delta = divergence(a, b)
    assert delta["loss_gap_over"]["1e-06"] == 88
    assert delta["first12"][0] == 0 and delta["loss_gap_over"]["0.001"] is None
    b[-1, -1] = 1
    with pytest.raises(ValueError, match="feasible"):
        divergence(a, b)
