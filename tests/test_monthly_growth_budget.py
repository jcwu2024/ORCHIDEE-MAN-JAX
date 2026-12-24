"""D4 ledger tests use synthetic stocks only."""

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_budget as b


def fake(rate):
    obs = np.zeros((b.N, 6))
    proc = np.zeros((b.N, 16))
    proc[:, 12] = 200
    obs[:, 2:4] = 1
    obs[:, 0] = 1
    obs[:, 4] = 1
    tail = slice(b.LATE, None)
    added = np.arange(1, 15*365 + 1) * rate
    proc[tail, 12] += added
    proc[tail, 13:15] = (.3, .5)
    obs[tail, 0] += .8 + rate
    obs[tail, 1] += .8 + rate
    obs[tail, 2] += added * b.CONVERSION / 2
    obs[tail, 3] += added * b.CONVERSION / 4
    return obs, proc


def test_net_gain_excludes_fruit_and_reserve():
    modified, original = fake(.1), fake(0)
    b.audit(*modified)
    r = b.compare(modified, original)
    assert r["NPP"] == pytest.approx(36.5)
    assert r["fruit_reserve_gain"] == pytest.approx(36.5 / 4)
    assert r["biomass_retained"] == pytest.approx(36.5 * .75)
    assert r["AGB_gain"] == pytest.approx(36.5 * 15 * .01)
    assert r["AGB_1995"] == 0
    assert r["AGB_mae"] == pytest.approx(36.5 * 8 * .01)
    assert r["rm_rate"] == pytest.approx(-r["rm_mass"])


def test_daily_does_not_trust_archived_balance():
    obs, proc = fake(.1)
    proc[b.LATE-1, 12] += .001
    with pytest.raises(ValueError, match="daily carbon ledger"):
        b.audit(obs, proc)
    with pytest.raises(ValueError, match="retained biomass"):
        b.compare((obs, proc), fake(0))


def test_respiration_is_symmetric():
    m, r = np.array([10., 11.]), np.array([.1, .11])
    n, s = np.array([12., 12.]), np.array([.1, .09])
    mass, rate = b.split_rm(m, r*m, n, n*s)
    np.testing.assert_allclose(mass, [-.2, -.1])
    np.testing.assert_allclose(rate, [0., .23], atol=1e-15)
    np.testing.assert_allclose(b.split_rm(n, n*s, m, r*m), [-mass, -rate])
    with pytest.raises(ValueError, match="nonpositive"):
        b.split_rm(np.zeros(1), r*m, n, n*s)
