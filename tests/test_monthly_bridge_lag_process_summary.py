import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag_process_summary as r


def test_primary_gate_requires_both_metrics_each_seed_and_all_58():
    sites = [str(i) for i in range(58)]
    scores = {
        (m, seed, site): dict(h_mae=2.0, response_supply_error_abs=2.0, A=1.0)
        for m in r.MODES
        for seed in r.proc.SEEDS
        for site in sites
    }
    for seed in r.proc.SEEDS:
        for i, site in enumerate(sites):
            if i < 30:
                scores["canopy", seed, site]["h_mae"] = 1.0
            if i < (30 if seed == 43 else 29):
                scores["canopy", seed, site]["response_supply_error_abs"] = 1.0
    _, pairs = r.comparisons(scores, sites, (*r.PRIMARY, "A"))
    gates, stable = r.gates(pairs)
    key = {(v["baseline"], v["candidate"], v["seed"], v["metric"]): v["passed"] for v in gates}
    assert key["water", "canopy", 43, "h_mae"]
    assert not key["water", "canopy", 71, "response_supply_error_abs"]
    assert not stable["canopy_vs_water"]
    del scores["canopy", 43, sites[-1]]
    _, pairs = r.comparisons(scores, sites, r.PRIMARY)
    gates, _ = r.gates(pairs)
    row = next(
        v
        for v in gates
        if v["baseline"] == "water" and v["candidate"] == "canopy" and v["seed"] == 43 and v["metric"] == "h_mae"
    )
    assert row["n"] == 57 and row["lower"] == 30 and not row["passed"]


def test_pairs_use_their_common_sites_and_both_seed_pools():
    sites = ["a", "b"]
    scores = {
        (m, seed, site): dict(h_mae=value)
        for m, value in (("joint", 3.0), ("water", 2.0), ("canopy", 1.0))
        for seed in r.proc.SEEDS
        for site in sites
        if (m, seed, site) != ("water", 71, "b")
    }
    _, rows = r.comparisons(scores, sites, ("h_mae",))
    pooled = next(
        v
        for v in rows
        if v["cohort"] == "all58" and v["seed"] == "both" and v["baseline"] == "water" and v["candidate"] == "canopy"
    )
    assert pooled["n"] == 1 and pooled["missing"] == "b" and pooled["delta"] == -1
    joint = next(
        v
        for v in rows
        if v["cohort"] == "all58" and v["seed"] == 71 and v["baseline"] == "joint" and v["candidate"] == "canopy"
    )
    assert joint["n"] == 2 and joint["lower"] == 2


def test_readback_checks_exact_counts_undefined_values_and_metric_reduction():
    row = dict(mode="water", seed=43, site="a", arm="base", steps=33, h_mae=0.25, q_mae=None)
    assert r.check_row(row, row) == 0
    assert r.check_row(dict(row, h_mae=0.25 + 1e-13), row) > 0
    for tampered in (dict(row, steps=34), dict(row, q_mae=0), dict(row, h_mae=0.3), dict(row, mode="canopy")):
        with pytest.raises(ValueError):
            r.check_row(tampered, row)


def test_readback_rejects_truncated_or_changed_feedback_restart(tmp_path):
    path = tmp_path / "arm.npz"
    memory = np.arange(96, dtype=np.float64)
    fields = {
        "column.memory": memory,
        "column.clock": np.array(140160),
        "column.roots": np.r_[0.0, 1.0, np.zeros(9)],
        "column.humrel": np.array(0.5),
        "column.qsurf": np.array(0.01),
    }
    proof = r.proc.validate_terminal(fields, 140160)
    receipt = dict(last_clock=140160, memory=proof)
    np.savez(path, **fields)
    r.check_memory(path, receipt)
    np.savez(path, **dict(fields, **{"column.memory": memory[:-1]}))
    with pytest.raises(ValueError, match="carried memory"):
        r.check_memory(path, receipt)
    np.savez(path, **dict(fields, **{"column.memory": memory + 1}))
    with pytest.raises(ValueError, match="readback carried memory"):
        r.check_memory(path, receipt)
