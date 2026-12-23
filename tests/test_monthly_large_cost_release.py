"""Check compact report validation without reading any trajectory."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_cost_release as pub


def elapsed(t):
    return dict(wall_s=t, cpu_s=t)


def measurements(t):
    return dict(
        build=dict(compile=elapsed(1.0), lower=elapsed(1.0), temp_bytes=500),
        warmup=elapsed(2.0),
        changed=elapsed(t),
        calls=[elapsed(t), elapsed(t * 0.5), elapsed(t * 2)],
        median_wall_s=t,
        median_cpu_s=t,
    )


def test_recompute_repeated_inference_cost_and_reject_inconsistent_error():
    a = np.arange(5, dtype=float)
    b = a + 1.0e-11
    c = dict(raw=a.tolist(), cached=b.tolist(), absolute=np.abs(a - b).tolist())
    r = dict(raw=measurements(3.0), cached=measurements(2.0), speedup=1.5, comparisons=[c, c])
    assert pub.comparison("reverse", r)["saved_fraction"] == pytest.approx(1 / 3)
    c["absolute"][3] = 0
    with pytest.raises(AssertionError):
        pub.comparison("reverse", r)
    valid = dict(discrete=1, continuous=2, zero_mask_equal=True, max_absolute=1.0e-11)
    r["comparisons"] = [valid, valid]
    assert pub.comparison("forward", r)["vc110_error"] == 1.0e-11
    valid["zero_mask_equal"] = False
    with pytest.raises(ValueError):
        pub.comparison("forward", r)
