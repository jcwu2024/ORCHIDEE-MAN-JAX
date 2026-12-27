"""Data-independent checks for the D9 response accounting."""

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_response as resp
from research.monthly_coarse_graining import atlas_switch as sw


def test_signed_change_and_day_number():
    base = np.ones((27, 6))
    jvp = np.ones_like(base) * 2
    h = 1e-6
    plus = base + h * jvp
    minus = base - h * jvp
    minus[23, 0] += 4 * h
    minus[23, 2] += 12 * h
    got = sw.summarize(base, jvp, minus, plus, h, 367)
    assert got["first_over"] == 390 and got["days_over"] == 1
    assert got["checkpoints"]["390"]["central"][0] == pytest.approx(0, abs=1e-9)
    assert got["window"]["central"][0] == pytest.approx(2 - 2 / 27)
    assert got["window"]["central"][2] == pytest.approx(2)
    assert got["checkpoints"]["390"]["minus_change"][0] == pytest.approx(2 * h)


def test_time_layer_and_clock():
    a = np.zeros((27, 48, 11), dtype=bool)
    b = a.copy()
    b[23, 27, 6] = b[23, 32, 6] = True
    q = sw.changes(dict(wet=a), dict(wet=b), 367)
    assert q["wet"] == dict(changes=2, day=390, slot=28, clock=18700, layer=7, original=0, perturbed=1)
    assert sw.changes(dict(wet=a), dict(wet=a), 367)["wet"] == dict(changes=0)
    assert set([389, 390, 391]) <= set(resp.points(1, 730, dict(lo=q)))


def test_bridge_occurs_after_a_dry_day_and_avoids_january():
    h = np.zeros((730, 48))
    h[365] = 1.0
    h[399, :11] = 1.0
    h[637, :12] = 1.0
    assert resp.wet_window(h)[0] == 638
    with pytest.raises(ValueError, match="no internal"):
        resp.wet_window(np.zeros_like(h))


def test_zero_water_carries_roots_until_annual_reset():
    r = np.zeros(11)
    r[1:3] = 0.5
    single = np.zeros_like(r)
    single[1] = 1
    photo = np.zeros((3, 48), dtype=bool)
    wet = np.full((3, 48, 11), -1.0)
    wet[0, 0, 1] = 1.0
    wet[1:, 0, 2] = 1.0
    amount = np.full_like(wet, 0.4)
    logit = np.full((3, 48), -1.0)
    logit[(0, 2), 0] = 1.0
    supply = np.where(logit > 0, 0.5, 0.0)
    x = dict(
        enter_roots=r,
        enter_h=1.0,
        wet=wet,
        amount=amount,
        moist=np.where(wet > 0, amount, 0.0),
        photo=photo,
        photo_count=np.zeros(3),
        root_end=np.stack([single, single, 2 * r - single]),
        growth=supply * 0.8,
        supply=supply,
        logit=logit,
    )
    result, err = sw.replay(x, r, [False, False, True])
    assert result["normalizer"][1, 0] == 0 and result["normalizer"][2, 0] == 0.5
    assert result["inlet_h"][2, 0] == 0 and result["inlet_h"][2, 1] == 0.5
    assert max(err.values()) == 0
    x["supply"] = supply + 0.01
    with pytest.raises(AssertionError):
        sw.replay(x, r, [False, False, True])
