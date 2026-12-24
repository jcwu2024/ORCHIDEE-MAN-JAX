import numpy as np

from research.monthly_coarse_graining import multisoil_sweep as sweep


def test_linear_and_jump():
    h = 1.0e-5
    base = np.zeros((100, 6))
    tangent = np.ones_like(base)
    plus = base + h * tangent
    center, r = sweep.difference(tangent, base, -plus, plus, h)
    np.testing.assert_array_equal(center, tangent)
    assert r["first_daily_miss"] is None
    assert r["daily_misses"] == 0
    assert r["second_diff_peak"] == 0
    minus = -plus
    minus[20, 0] += 0.05
    _, r = sweep.difference(tangent, base, minus, plus, h)
    assert r["peak_gpp_day"] == r["first_daily_miss"] == 21
    assert r["gpp_at_peak"]["right"] == 1
    assert r["gpp_at_peak"]["left"] < 0
