"""The diagnostic trace must align physical and predicted fields before scoring."""

from hashlib import sha256

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_trace as trace


def test_inlet_never_resets_at_new_year():
    out = np.arange(366 * 48, dtype=float).reshape(-1, 48)
    h = trace.inlet(-1.0, out)
    assert h.shape == out.shape
    np.testing.assert_array_equal(h.ravel(), np.arange(-1, out.size - 1))
    assert h[365, 0] == out[364, -1]
    with pytest.raises(ValueError):
        trace.inlet(-1.0, out[:, :-1])


def test_profiles_preserve_half_hour_error_and_paired_changes(tmp_path):
    a = np.zeros((2, 48, 11))
    b = a.copy()
    b[:, 1::2, 3] = 0.5
    b[:, ::2, 3] = -0.5
    assert b.sum() == 0
    z = {k: a for k in trace.PROFILES}
    original = {k: b for k in trace.PROFILES}
    changed = {k: -b for k in trace.PROFILES}
    errors = {}
    trace.archive(tmp_path / "base.npz", original, {}, z, "base", errors)
    dest = tmp_path / "vc110.npz"
    assert trace.archive(dest, changed, {}, z, "vc110", errors) == sha256(dest.read_bytes()).hexdigest()
    with np.load(dest, allow_pickle=False) as f:
        for k in trace.PROFILES:
            np.testing.assert_array_equal(f[k][0, 3], [0, 24, 12])
            np.testing.assert_array_equal(f[k + "_delta"][0, 3], [0, 48, 48])
        assert (f["profile_switch"][:, 3] == 24).all()
    with pytest.raises(FileExistsError):
        trace.archive(dest, changed, {}, z, "vc110", errors)
    with pytest.raises(ValueError):
        trace.layer_sums(a[:, :, :10])


def test_protocol_and_weight_grid():
    assert sha256(trace.PLAN.read_bytes()).hexdigest() == trace.PLAN_SHA
    assert set(trace.REPORTS) == {(mode, s) for mode in ["short", "extended"] for s in (43, 71)}
    assert len(set(trace.REPORTS.values())) == 4
