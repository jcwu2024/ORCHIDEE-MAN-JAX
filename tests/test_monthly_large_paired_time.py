"""The paired execution summary must compare like-for-like complete 50-year calls."""

import pytest

from research.monthly_coarse_graining import large_paired_time as audit


def times(wall):
    return dict(wall_s=wall, cpu_s=wall * 0.75)


def test_physical_segments_count_only_execute():
    kernels = ["cold", "364"] + ["365"] * 49
    calls = [
        dict(kernel=k, clock=i * 17520 if i else 48, wall_s=2.0, cpu_s=1.5 if i else 0.0) for i, k in enumerate(kernels)
    ]
    row = dict(calls=calls, simulate_wall_s=102.0, simulate_cpu_s=75.0, wall_s=999.0)
    assert audit.physical_seconds(row) == dict(wall_s=102.0, cpu_s=75.0)
    row["simulate_cpu_s"] = 0.0
    with pytest.raises(ValueError, match="sum"):
        audit.physical_seconds(row)
    calls.pop(2)
    with pytest.raises(ValueError, match="clocks"):
        audit.physical_seconds(row)


def test_forecast_uses_only_call_and_rejects_changed_inputs():
    q = [2, 3, 4, 5]
    call = dict(
        parameters=q,
        signed=True,
        initial_clock=0,
        first_day_clock=48,
        last_clock=876000,
        days=18250,
        status="ok",
        call=times(4),
        wall_s=200.0,
    )
    row = dict(calls=dict(full=call), outcome={})
    assert audit.hybrid_seconds(row, q, "signed") == times(4)
    with pytest.raises(ValueError, match="mismatch"):
        audit.hybrid_seconds(row, [2, 3, 4, 6], "signed")
    with pytest.raises(ValueError, match="mismatch"):
        audit.hybrid_seconds(row, q, "strict")
    call["last_clock"] -= 48
    with pytest.raises(ValueError, match="clock"):
        audit.hybrid_seconds(row, q, "signed")
    call["status"] = "failed"
    with pytest.raises(ValueError, match="score"):
        audit.hybrid_seconds(row, q, "signed")
    row["outcome"] = None
    assert audit.hybrid_seconds(row, q, "signed") is None


def test_failures_reduce_all_denominators_and_no_pairs_is_missing():
    physical = dict(a=times(100), b=times(5), c=times(80))
    one = dict(a=times(2), b=times(1), c=times(10))
    two = dict(a=times(3), b=None, c=times(12))
    rows = list(audit.summarize(physical, dict(A=one, B=two)))
    assert len(rows) == 4 and all(r["common"] == 2 and r["eligible"] == 3 for r in rows)
    assert rows[0]["ratio_of_sums"] == 15 and rows[0]["median_ratio"] == 29
    assert rows[0]["passed"] == 3 and rows[2]["passed"] == 2 and rows[2]["failed"] == "b"
    one["a"] = one["c"] = None
    rows = list(audit.summarize(physical, dict(A=one, B=two)))
    assert all(r["common"] == 0 and r["ratio_of_sums"] is None for r in rows)
    two.pop("a")
    with pytest.raises(ValueError, match="unmatched"):
        list(audit.summarize(physical, dict(A=one, B=two)))
