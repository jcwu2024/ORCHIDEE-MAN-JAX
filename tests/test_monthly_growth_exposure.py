import numpy as np
import pytest

from research.monthly_coarse_graining import growth_exposure as g


def example(stock):
    size = 365 * len(stock)
    b = np.zeros((size, 6))
    b[364::365, 2] = stock
    return {**{name: np.ones(size) for name in g.BASIC}, "obs": b}


def test_peak_with_shared_boundary_and_no_founding():
    x = np.zeros(50)
    x[0] = -100
    x[34] = 5
    x[35:39] = 5
    x[39:] = 15
    training = g.profile(example(x[:35]))
    late = g.profile(example(x), late=True)
    assert training["gain5"] == 5 and training["last5"] == 1995
    assert late["gain5"] == 10 and late["last5"] == 2000
    assert g.profile(example(x[:6]))["gain5"] is None
    with pytest.raises(ValueError):
        g.profile(example(x))


def test_same_site_extra_arm_and_global_support_are_distinct():
    base = g.profile(example(np.arange(35.)))
    late = g.profile(example(np.arange(50.) * 3), late=True)
    arms = [dict(base, site=k, arm=a, gain5=v) for k, a, v in [
        ("s", "base", 5), ("s", "extra", 12), ("t", "base", 20)
    ]]
    x = {k: np.array([1.1, 2., .9]) for k in g.BASIC}
    arms[-1]["lai_high"] = 2.
    rows, _ = g.summarize(arms, {"s": (late, x)})
    r = rows[0]
    assert r["above_nominal"] and r["above_site"] and not r["above_all"]
    assert r["train_arm"] == "extra" and r["lai_days_high_all"] == 0 and r["lai_days_high"] == 2
    assert r["lai_days_low"] == 1 and r["temp_growth_days_high_all"] == 2
