from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_drift_report as report


def test_three_way_attribution_preserves_harm_and_divides_the_interaction():
    v = [1 - 0.2 * bool(i & 1) + 0.1 * bool(i & 2) - 0.3 * bool(i & 4) - 0.09 * (i == 7) for i in range(8)]
    np.testing.assert_allclose(report.contribution(v), [0.23, -0.07, 0.33], atol=1e-15)


def test_unequal_lit_counts_and_arm_weights():
    q = report.q
    values = np.zeros((2, len(q.DAILY)))
    for k, v in dict(lit_steps=[1, 4], h_abs=[1, 2], response_abs=[0, 3], store_error=[3, -1]).items():
        values[:, q.DAILY.index(k)] = v
    a = report.measure(values, slice(None), False)
    assert a["level"] == a["response"] == 0.6 and a["storage_mae"] == 2 and a["storage_bias"] == 1
    zero = dict(a, level=0, response=None, zero_response=None)
    result = report.station({k: zero if k == "base" else a for k in q.b.ARMS})
    assert result["level"] == pytest.approx(0.48) and result["response"] == 0.6


def test_complete_stability_both_metrics_and_both_seeds():
    q = report.q
    rows = []
    for seed, window, site, cond in product(q.b.SEEDS, q.e.WINDOWS, range(58), q.CASES):
        v = 1 - 0.05 * q.CASES.index(cond)
        rec = {k: v for k in report.METRICS}
        rec["zero_response"] = 0.6
        if seed == 71 and site < 29 and cond == "day" and window == "late":
            rec["response"] = 1
        rows.append(dict(seed=seed, window=window, site=site, condition=cond, **rec))
    tables = report.tables(rows, range(58))
    gates = {r["condition"]: r for r in tables["gates"]}
    assert gates["dark_off"]["stable_vs_free"] and not gates["dark_off"]["beats_zero"]
    assert gates["known_take"]["beats_zero"] and not gates["day"]["stable_vs_free"]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        report.tables(rows[1:], range(58))
