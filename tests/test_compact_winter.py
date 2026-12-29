"""Small process contracts only, no site simulation or compilation of a scan."""

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from jax_orchidee.driver.domain import PaperPointForcingCache
from research.compact_physics import activity
from research.compact_physics.winter import column, forcing


def test_baseline_compares_flat_daily_fields_without_renaming_or_losing_bits():
    data = {"carbon.gpp": np.array([0.0]), "obs": np.zeros((1, 6))}
    a = column.baseline_fields(data, terminal={"x": np.array([1.0])})
    b = column.baseline_fields(data, terminal={"x": np.array([1.0])})
    assert set(a) == {"carbon.gpp", "obs", "terminal.x"}
    assert column.control.delta(a, b)["bits_different"] == 0
    b["carbon.gpp"] = -b["carbon.gpp"]
    assert column.control.delta(a, b)["bits_different"] == 1
    with pytest.raises(ValueError):
        column.baseline_fields(a, terminal={"x": np.zeros(1)})


def test_window_coverage():
    for name, (end, a, b) in column.WINDOWS.items():
        spans = list(column.checkpoints((a - 1) // 48, b // 48, end))
        assert [x for lo, hi, _ in spans for x in range(lo, hi)] == list(range(1, end)), name
        assert not any(lo // 365 != (hi - 1) // 365 for lo, hi, _ in spans)
        assert any(lo * 48 < a <= hi * 48 and seen for lo, hi, seen in spans)
        assert any(lo * 48 < b <= hi * 48 and seen for lo, hi, seen in spans)


def test_move_keeps_the_forcing_vector_together_and_rejects_precipitation():
    def example(offset):
        fields = {k: (np.arange(1460.0) + offset + i)[:, None, None] for i, k in enumerate(forcing.source.RAW)}
        fields["Rainf"][:] = fields["Snowf"][:] = 0
        return PaperPointForcingCache(**fields, Areas=None, contfrac=None, Height_Lev1=2, Height_Levuv=10)

    a, b = example(0), example(90)
    r = forcing.transpose(a, b)
    for k in forcing.source.RAW:
        np.testing.assert_array_equal(getattr(r, k)[-24:], getattr(b, k)[60:84])
        np.testing.assert_array_equal(getattr(r, k)[:-24], getattr(a, k)[:-24])
    assert a.Tair[-1].item() == 1459
    b.Snowf[64] = 0.001
    with pytest.raises(ValueError):
        forcing.transpose(a, b)


def test_full_depth_zero_and_shallow_nodes():
    dz = np.r_[0.0, np.full(10, 200.0)]
    g = NS(dz=dz, zz=np.cumsum(dz))
    with jax.disable_jit():
        raw = activity.hy.hydrol_nroot_from_humcste(humcste=[0.8], dz_mm=dz, zz_mm=g.zz)[0, 0]
        site = NS(water=g, initial_roots=raw / raw.sum())

        def roots(z):
            return np.asarray(activity.annual_roots(site, np.asarray(z)))

        np.testing.assert_array_equal(roots(0.0), raw)
        np.testing.assert_array_equal(roots(0.2), 0)
        np.testing.assert_array_equal(roots(0.4), np.eye(11)[1])
        assert np.count_nonzero(roots(np.nextafter(0.4, 1.0))) == 2
        np.testing.assert_array_equal(roots(3.0), site.initial_roots)


def test_altcalc_last_thawed_node_and_each_day_two_reset():
    z = np.arange(1, 33, dtype=float) / 10
    site = NS(heat=NS(znt=z))
    p = np.full((1, 32, 2), 280.0)
    with jax.disable_jit():
        init = activity.initialize(site, p, np.zeros((1, 2)))
        full = activity.update(site, p, init, 1)
        np.testing.assert_array_equal(full.altmax, z[-2])
        p[:, 3] = 273.15
        cold = activity.update(site, p, full, 2)
        np.testing.assert_array_equal(cold.altmax, z[2])
        np.testing.assert_array_equal(cold.altmax_lastyear, z[-2])
        p[:, 0] = 273.15
        second = activity.update(site, p, cold, 2)
        np.testing.assert_array_equal(second.altmax_lastyear, z[2])
        np.testing.assert_array_equal(second.altmax, 0.0)
        jan = activity.initialize(site, p, cold.altmax)
        np.testing.assert_array_equal(jan.altmax, z[2])
        np.testing.assert_array_equal(jan.alt, 0)
        np.testing.assert_array_equal(jan.altmax_ind, 3)
