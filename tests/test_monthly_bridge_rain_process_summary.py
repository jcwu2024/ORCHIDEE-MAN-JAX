from itertools import product

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_rain_process_summary as r


def test_nested_and_joint_primary_gates_require_all_58_and_30_improvements():
    sites = [str(i) for i in range(58)]
    scores = {
        (m, s, site): dict(h_mae=2.0, response_supply_error_abs=2.0, response_supply_physical_abs=0.5)
        for m, s, site in product(r.MODES, r.proc.SEEDS, sites)
    }
    for seed in r.proc.SEEDS:
        for i, site in enumerate(sites):
            if i < 30:
                scores["living", seed, site]["h_mae"] = 1.0
            if i < (30 if seed == 43 else 29):
                scores["living", seed, site]["response_supply_error_abs"] = 1.0
    _, pairs, site_rows = r.comparisons(scores, sites, r.PRIMARY)
    gates, stable = r.gates(pairs)
    assert len(gates) == 6 * 2 * 2 and not stable["living_vs_weather"]
    assert any(v["baseline"] == "today" and v["candidate"] == "living" for v in pairs)
    assert (
        len([v for v in site_rows if v["seed"] == "both" and v["baseline"] == "weather" and v["candidate"] == "living"])
        == 116
    )
    del scores["living", 43, sites[-1]]
    _, pairs, _ = r.comparisons(scores, sites, r.PRIMARY)
    rows, _ = r.gates(pairs)
    key = next(
        v
        for v in rows
        if v["baseline"] == "weather" and v["candidate"] == "living" and v["seed"] == 43 and v["metric"] == "h_mae"
    )
    assert key["n"] == 57 and key["lower"] == 30 and not key["passed"]


def test_zero_response_is_physical_contrast_and_uses_the_model_complete_sites():
    sites = ["a", "b"]
    scores = {
        (m, s, site): dict(response_supply_error_abs=0.1, response_supply_physical_abs=0.2 if site == "a" else 0.4)
        for m, s, site in product(r.MODES, r.proc.SEEDS, sites)
        if (m, s, site) != ("living", 71, "b")
    }
    aggregate, site_rows = r.zero_comparisons(scores, sites)
    pooled = next(v for v in aggregate if v["cohort"] == "all58" and v["mode"] == "living" and v["seed"] == "both")
    assert pooled["n"] == 1 and pooled["zero_mean"] == 0.2 and pooled["lower"] == 1
    assert len([x for x in site_rows if x["mode"] == "living" and x["seed"] == 71]) == 1
    scores["living", 43, "a"]["response_supply_physical_abs"] = 0.3
    with pytest.raises(ValueError, match="model-independent"):
        r.zero_comparisons(scores, sites)


def test_memory_tail_distribution_keeps_zero_spread_living_stations():
    slots = list(r.audit.ARMS)
    tails = {a: np.ones(12) for a in slots}
    _, unchanged = r.memory_rows("living", 43, "a", tails)
    assert unchanged["complete"] and not unchanged["any_difference"]
    varied = dict(tails, slow_plus=np.arange(12, dtype=float))
    entries, changed = r.memory_rows("living", 43, "b", varied)
    assert changed["any_difference"] and changed["varying_arms"] == 1 and changed["spread_max"] == 10
    assert next(x for x in entries if x["arm"] == "slow_plus")["different_components"] == 11
    with pytest.raises(ValueError, match="arm dependence"):
        r.memory_rows("weather", 43, "b", varied)
    with pytest.raises(AssertionError):
        r.memory_rows("today", 43, "a", tails)
    sites = ["a", "b"]
    rows = []
    for mode, seed, site in product(r.proc.MODES, r.proc.SEEDS, sites):
        values = {a: np.zeros(12) for a in slots} if mode == "today" else tails
        if (mode, seed, site) == ("living", 43, "b"):
            values = varied
        _, row = r.memory_rows(mode, seed, site, values)
        rows.append(row)
    report = r.distribution(rows, sites)
    living = next(v for v in report if v["mode"] == "living" and v["seed"] == 43 and v["cohort"] == "all58")
    assert living["complete"] == 2 and living["nonzero"] == 1 and living["zero"] == 1 and living["spread_median"] == 5


def test_archived_memory_proof_and_today_zero_are_independently_checked(tmp_path):
    path = tmp_path / "arm.npz"
    fields = {
        "column.memory": np.r_[np.ones(48), np.zeros(12)],
        "column.clock": np.array(140160),
        "column.roots": np.r_[0.0, 1.0, np.zeros(9)],
        "column.humrel": np.array(0.5),
        "column.qsurf": np.array(0.01),
    }
    proof = dict(**r.proc.validate_terminal(fields, 140160, "today"), extra_zero=True, initial="a" * 64)
    receipt = dict(memory=proof, last_clock=140160)
    np.savez(path, **fields)
    np.testing.assert_array_equal(r.load_memory(path, receipt, "today"), 0.0)
    np.savez(path, **dict(fields, **{"column.memory": np.ones(60)}))
    with pytest.raises(AssertionError):
        r.load_memory(path, receipt, "today")
    with pytest.raises(ValueError, match="carried memory"):
        r.load_memory(path, receipt, "living")
