"""Lightweight protocol, separation and readout checks without access to campaign data."""

import numpy as np
import pytest

from research.compact_physics import eco_case as ec
from research.compact_physics import eco_handoff as d7
from research.compact_physics import eco_trace
from research.monthly_coarse_graining import compact_run, multisoil_grad


def test_pinned_local_cases_and_fit_roster_are_different():
    rows = d7.roster()
    assert len({r["site"] for r in rows}) == len(rows) == 14
    assert sum(int(r["old_strict"]) for r in rows) == 8
    assert [sum(r["unified"] == mode for r in rows) for mode in ("compact", "full_jax", "not_registered")] == [6, 4, 4]
    assert [k for k in ec.CASES if any(k == r["site"] for r in rows)] == ["141.0-075.0"]
    for site in ec.CASES:
        spec, row = ec.spec(site)
        assert spec["params"] == list(compact_run.PARAMS)
        assert spec["original_h"] == [1e-5, 1e-6] and spec["initial_clock"] == 0
        assert row["files"]["compact_day1"] != row["files"]["native_day1"]
        assert all(len(v["sha256"]) == 64 for v in row["files"].values())
    with pytest.raises(ValueError, match="unregistered"):
        ec.spec("unknown")


def test_signed_jumps_and_original_gate():
    slope = np.asarray([-0.27947, 1e-9])
    h = 1e-6
    base = np.array([7.0, 2.0])
    minus = base - h * slope - [1.05832e-6, 0.0]
    plus = base + h * slope
    left, right, fd = ec.differences(minus, base, plus, h)
    assert fd[0] > 0 and left[0] > 0 and right[0] < 0
    np.testing.assert_allclose(fd, (left + right) / 2, atol=1e-12)
    result = multisoil_grad.compare(slope, fd, atol=1e-6, rtol=1e-4)
    assert np.max(ec.gap(slope, fd)) == result["max_scaled"] and result["misses"] == 1
    assert ec.zero(np.array([0.0]), np.array([-0.0])) == dict(bits_changed=1, max_abs=0.0)
    with pytest.raises(ValueError, match="derivatives"):
        ec.gap(slope, np.array([0.0, np.nan]))


def test_half_hour_origin_does_not_shift_midnight():
    a = {"half.gpp": np.zeros((4, 48)), "daily.obs": np.zeros((5, 6))}
    b = {k: v.copy() for k, v in a.items()}
    b["half.gpp"][0, -1] = 1.0
    b["daily.obs"][1, 0] = 1.0
    d = eco_trace.positions(a, a, a, b, 0.5)
    assert d["half.gpp"] == d["daily.obs"] == [2, 2, 1.0, 0.5]
    picked = eco_trace.select(b, np.array([2, 5]))
    assert picked["half.gpp"][0, -1] == 1.0 and len(picked["daily.obs"]) == 5


def test_d7_stock_and_process_budgets_do_not_grant_strict_acceptance():
    a = np.zeros((18250, 10))
    b = a.copy()
    b[4, 2] = 5e-4
    item = dict(absolute=dict.fromkeys(d7.LIMITS, 0.0), max_scaled=0.0)
    other = dict(absolute={k: 0.0 for k, _ in d7.LIMITS.values()}, max_scaled=0.0)
    yearly = {str(y): dict(january=item, state=other) for y in range(1961, 2011)}

    def check():
        pair = dict(annual=yearly, daily=d7.pairs.check.ten(a, b))
        assert not pair["daily"]["passed"]
        return d7.budget(a, b, pair)

    assert check()["biomass"] and check()["processes"]
    b[:101, 1] = 5e-4
    assert check()["biomass"] and not check()["processes"]
    b[0, 0] = 1e-12
    assert not check()["biomass"]
    with pytest.raises(ValueError, match="full period"):
        d7.budget(a[:-1], b[:-1], {})


def test_entry_and_independent_half_hour_directions(monkeypatch):
    """A local output may differ from the next measured inlet, even for a scalar recurrence."""
    import jax.numpy as jnp

    from research.compact_physics import eco_round as probes

    def affine(site, met, fast, plant):
        return 2 * fast + plant, 3 * fast

    monkeypatch.setattr(probes, "hop", affine)
    monkeypatch.setattr(probes, "local_view", lambda value: dict(qsurf=value))
    a = jnp.asarray
    args = (None, a([1.0, 2.0, 3.0]), a([2.0, 5.0, 11.0]), a(1.0), a([1.0, 4.0, 10.0]), a(1.0))
    continuous = probes.changes(probes.linear(*args, True))
    separate = probes.changes(probes.linear(*args, False))
    np.testing.assert_array_equal(continuous["qsurf"], [3, 7, 15])
    np.testing.assert_array_equal(separate["qsurf"], [3, 9, 21])
    np.testing.assert_array_equal(continuous["gpp"], [3, 9, 21])
    np.testing.assert_array_equal(separate["gpp"], [3, 12, 30])


def test_parent_scales_pft14_only_in_contract_order():
    from collections import namedtuple

    from research.monthly_coarse_graining.retained_joint_gradient import scaled_parameters

    params = namedtuple("Params", "vcmax25 maint_resp_slope alloc_min residence_time arjv")
    p = params(np.ones(15), np.ones((15, 2)), np.ones(15), np.ones(15), np.ones(15))
    q = np.array([0.6, 1.8, 1.2, 0.9])
    result = scaled_parameters(p, q)
    for i, (a, b) in enumerate(zip(p, result, strict=True)):
        expected = a.copy()
        if i < 4:
            expected[13 if i != 1 else (13, 0)] = q[i]
        np.testing.assert_allclose(b, expected, rtol=1e-7, atol=0)
