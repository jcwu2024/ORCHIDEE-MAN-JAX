"""Do not confuse five-step agreement with full replay agreement."""

import pytest

from research.monthly_coarse_graining import bridge_scale_cpu as review


def samples():
    steps = [
        dict(step=i, count=53, mismatch=0, max_abs=0.0, discrete=0, native_wall_s=2.0, cluster_wall_s=3.0)
        for i in range(1, 11)
    ]
    ck = [
        dict(step=i, count=7, mismatch=0, max_abs=0.0, part=k)
        for i in (0, 1, 5, 10)
        for k in ("weights", "normalization", "Adam")
    ]
    return steps, ck


def test_divergence_after_prefix():
    a, b = samples()
    a[7].update(discrete=2, mismatch=2, max_abs=1.0)
    b[-1].update(mismatch=1, max_abs=2e-8)
    result = review.diagnostics(a, b)
    assert result["prefix_ok"] and not result["all_ok"]
    assert result["steps"]["first_over"] == result["first_discrete"] == 8
    assert result["states"]["first_over"] == 10
    assert result["final"]["Adam"] == 2e-8 and result["discrete"] == 2
    assert result["cluster_step_wall_s"] == 30.0 and result["native_step_wall_s"] == 20.0


def test_prefix_failure_and_incomplete_state():
    a, b = samples()
    b[6].update(max_abs=2e-8, mismatch=1)
    result = review.diagnostics(a, b)
    assert not result["prefix_ok"] and not result["all_ok"]
    with pytest.raises(ValueError, match="scope"):
        review.diagnostics(a, b[:-1])


def test_unknown_run_ids_cannot_address_other_locations(tmp_path):
    for bad in ("paid", "../paid-10", "other-1", "probe-0", "probe-1/data"):
        with pytest.raises(ValueError, match="declared"):
            review.inspect(tmp_path, bad)
