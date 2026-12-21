import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_nodes_archive as a


def test_replay_at_both_shapes_and_readout_shifts():
    nodes = np.full((4, 48, 11), 0.062)
    nodes[0, 10:, :4] = 0.057
    nodes[1, :, :] = 0.05698
    dz = np.r_[0.0, 2.0 ** np.arange(10)]
    initial = np.r_[0.0, np.ones(10) * 0.1]
    years = np.array([True, False, False, True])
    out = jax.device_get(jax.jit(a.scan)(nodes, dz, initial, years))
    other = jax.device_get(jax.jit(a.diag.replay)(nodes, dz, initial, years))
    assert a.valid(a.compare(out, other._asdict()))
    assert (out.roots[2, 1:3] == 0).all() and (out.roots[3, 1:] > 0).all()
    shifted = other._asdict()
    shifted["profile"] = np.roll(shifted["profile"], 1, axis=1)
    assert not a.valid(a.compare(out, shifted))


def test_strict_water_switches_even_when_continuous_tolerance_passes():
    zeros = np.zeros(1)
    out = a.diag.Replay(zeros, zeros, np.array([1e-8]), zeros)
    for k, x in (("h", np.nextafter(1e-8, 1.0)), ("growth", 1e-20), ("profile", 1e-20), ("roots", 1e-20)):
        ref = out._asdict()
        ref[k] = np.array([x])
        entry = a.compare(out, ref)
        assert entry[k] < a.cap.ATOL and not a.valid(entry)
    full = a.diag.Replay(np.ones(1), zeros, np.ones(1), zeros)
    ref = full._asdict()
    ref["h"] = np.array([np.nextafter(1.0, 0.0)])
    assert a.valid(a.compare(full, ref))
    ref["profile"] = ref["h"]
    assert not a.valid(a.compare(full, ref))


def test_thresholds_and_strict_source_membership():
    dz = np.r_[0.0, np.ones(10)]
    mc = np.broadcast_to(np.array([0.056, 0.057, 0.057 + 1e-9, 0.0682, 0.071, 0.15])[None, :, None], (1, 6, 11))
    wet = np.broadcast_to(np.array([0.0, 0.0, 1e-9, 0.8, 1.0, 1.0])[None, :, None], mc.shape)
    h = a.histograms(mc, dz, wet)
    for k, n in dict(
        dry=2,
        limited=1,
        sufficient=3,
        clipped=2,
        node_under=1,
        node_equal=1,
        node_near=1,
        layer_near=2,
        layer_near_full=1,
        layer_near_growth=1,
        close_positive=1,
    ).items():
        np.testing.assert_array_equal(h[k], n)


def test_roster_uses_physical_index_and_all_five_arms():
    roster = dict(sites=["009.0-087.0", a.cap.PILOT] + [f"{i:03}.0-111.0" for i in range(30, 86)])
    assert a.roster(roster, True) == [(1, 0, a.cap.PILOT, "base", "pilot")]
    full = a.roster(roster, False)
    assert len(full) == 290
    for group in a.cap.SHARDS:
        assert [(s, k) for i, j, s, k, shard in full if shard == group] == a.cap.cases(group, roster["sites"])
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        a.arrays(None, {"pilot": True}, {})
