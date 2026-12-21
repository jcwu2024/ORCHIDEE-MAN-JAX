import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_excess_live_summary as s


def test_pair_reduction_first_averages_matched_seeds_within_each_site():
    sites = [str(i) for i in range(58)]
    rows = []
    for mode in s.MODES:
        for seed in (43, 71):
            for site in sites:
                change = 0 if mode != "coupled" else (-0.1 if seed == 43 else -0.3)
                rows.append(dict(mode=mode, seed=seed, site=site, A=1.0 + change, D=1.0 + change))
    result = s.compare(rows, sites)
    assert s.decision(result)
    r = next(a for a in result if a["metric"] == "A" and a["seed"] == "both" and a["cohort"] == "all58")
    assert r["n"] == r["old_lower"] == 58
    assert r["old_change"] == pytest.approx(-0.2)
    assert not s.decision(s.compare(rows[:-1], sites))
    for r in rows:
        if r["seed"] == 43 and r["mode"] == "coupled" and int(r["site"]) >= 29:
            r["D"] = 1.0
    assert not s.decision(s.compare(rows, sites))


def test_same_site_response_and_arm_weighting():
    base = {"q": np.array([5.0, 0.0])}, {"q": np.array([3.0, -1.0])}
    change = {"q": np.array([7.0, 4.0])}, {"q": np.array([4.0, 3.0])}
    main = s.moments(*base, None)
    result = s.moments(*change, base)
    assert result["q_response_mae"] == 0.5
    assert s.average_arms([main] + [result] * 4)["q_response_mae"] == 0.5
    assert s.average_arms([main] + [result] * 4)["q_mae"] == pytest.approx(1.9)


def test_selected_end_uses_following_inlet_across_day_and_omits_terminal():
    n = 2190
    slots = np.tile([23, 47], (n, 1))
    light = np.zeros((n, 48))
    light[1461:, 0] = 1
    end, keep = s.slot_index(slots, light)
    assert keep.sum() == 729 and not keep[-1].any()
    assert end[0] == 1461 * 48 - 1 and end[-1] == (n - 1) * 48 - 1
    q = np.arange(n * 48).reshape(n, 48)
    np.testing.assert_array_equal(s.sampled(q, q, end), np.full(729, 1000))
