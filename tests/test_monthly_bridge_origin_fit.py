"""Protect D1 from cutoff leakage, mismatched updates and supervised free-running inputs."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_origin_data as data
from research.monthly_coarse_graining import bridge_origin_fit as fit


def test_training_order_is_matched_and_complete():
    roster = NS(rows=data.SITES)
    early = fit.schedule(roster, "conditional")
    late = fit.schedule(roster, "joint")
    assert len(early) == 160 and len(late) == 80 and early[:80] == late
    assert sum(len(keys) for _, keys in late) == 150
    for i in range(10):
        block = late[8 * i : 8 * i + 8]
        assert sorted(pair for _, keys in block for pair in keys) == sorted(
            (site, arm) for site in data.SITES for arm in data.ARMS
        )
        assert [len(keys) for _, keys in block] == [2] * 7 + [1]


def test_old_1986_cannot_enter_sample():
    clocks = data.CLOCK["warm"] + 48 * np.arange(1, 24 * 365 + 1)
    values = np.ones((len(clocks), 6))
    values[-365:] = np.nan
    old = dict(clock=clocks, obs=values)
    out = data.sliced(old, NS(end_clock=clocks[:-365]))
    assert len(out["obs"]) == 23 * 365 and np.isfinite(out["obs"]).all()
    assert not np.shares_memory(out["obs"], values)
    with pytest.raises(ValueError, match="cutoff"):
        data.sliced(old, NS(end_clock=clocks))


@pytest.mark.parametrize("cold", [False, True])
def test_joint_uses_only_physical_initial_values_and_drivers(cold):
    seed = object() if cold else None
    case = data.Case(object(), object(), object(), seed, object())
    p = object()
    observed = object()
    # Deliberately omit the canopy: autonomous training must not read it.
    s = NS(target=object(), roots=object(), moisture=object())
    xs = data.item(case, p, s, observed, "joint")
    assert xs[:-1] == (case.site, case.column, p, *((seed,) if cold else ()), case.days)
    assert xs[-1].obs is observed and xs[-1].end is s.target
