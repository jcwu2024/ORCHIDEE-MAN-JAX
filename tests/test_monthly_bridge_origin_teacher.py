"""D1 cutoff and physical readout contract without filesystem or physical runs."""

from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_origin_teacher as t


class Weather(NamedTuple):
    end_clock: object
    new_year: object
    value: object


@pytest.mark.parametrize("clock,years", [(0, 25), (35040, 23)])
def test_common_cutoff_and_disjoint_arms(clock, years):
    k = np.arange(365 * (years + 1))
    days = Weather(clock + 48 * (k + 1), k % 365 == 0, k.astype(float))
    days.value[365 * years :] = np.nan
    part = t.prefix(days, clock, years)
    assert int(part.end_clock[-1]) == t.CUTOFF
    assert np.isfinite(part.value).all() and not np.shares_memory(part.value, days.value)
    with pytest.raises(ValueError, match="cutoff"):
        t.prefix(days, clock, years + 1)
    a, b = t.arm_spec("train"), t.arm_spec("response")
    assert len(a[0]) == 5 and len(b[0]) == 2 and not (set(a[0]) & set(b[0]))
    assert a[1] == 25 and b[1] == 6


def test_gpp_zero_and_discrete_gates_are_exact():
    y = dict(obs=np.zeros((8, 6)), clock=np.arange(8))
    x = {k: v.copy() for k, v in y.items()}
    x["obs"][0, 1] = 1e-10
    assert t.compare(x, y)["max_abs"] == 1e-10
    x["obs"][4, 0] = 1e-12
    with pytest.raises(AssertionError):
        t.compare(x, y)
    x["obs"][4, 0] = 0
    x["clock"][1] += 1
    with pytest.raises(AssertionError):
        t.compare(x, y)
