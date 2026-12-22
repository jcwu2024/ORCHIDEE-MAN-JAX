from itertools import product
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_root_report as r


def test_order_averaged_contributions_restore_total_on_complete_intersection():
    sites = ["a", "b"]
    scores = {
        (m, seed, site): dict(h_mae=x)
        for m, x in (("free", 10.0), ("network", 4.0), ("uptake", 8.0), ("both", 3.0))
        for seed in r.SEEDS
        for site in sites
        if (m, seed, site) != ("uptake", 71, "b")
    }
    rows, stations = r.contributions(scores, sites, ("h_mae",))

    def pick(seed):
        return next(v for v in rows if v["cohort"] == "all58" and v["seed"] == seed)

    assert pick(43)["n"] == 2 and pick(71)["n"] == 1 and pick("both")["missing"] == "b"
    assert pick("both")["network_contribution"] == 5.5 and pick("both")["uptake_contribution"] == 1.5
    assert pick("both")["total_reduction"] == 7 and {s["site"] for s in stations if s["seed"] == "both"} == {"a"}
    # A negative contribution is retained, even if the other path dominates.
    scores["network", 43, "a"]["h_mae"] = 20.0
    _, stations = r.contributions(scores, sites, ("h_mae",))
    a = next(x for x in stations if x["seed"] == 43 and x["site"] == "a")
    assert (
        a["network_contribution"] < 0 and a["network_contribution"] + a["uptake_contribution"] == a["total_reduction"]
    )


def test_separate_metric_gates_and_both_supply_requirements():
    sites = [str(i) for i in range(58)]
    scores = {(m, s, site): dict.fromkeys(r.PRIMARY, 2.0) for m, s, site in product(r.MODES, r.SEEDS, sites)}
    for seed in r.SEEDS:
        for i, site in enumerate(sites):
            v = scores["both", seed, site]
            if i < 30:
                v["h_mae"] = v["A"] = 1.0
            if i < (30 if seed == 43 else 29):
                v["response_supply_error_abs"] = 1.0
            v["D"] = 3.0
    _, pairs, _ = r.comparisons(scores, sites, r.PRIMARY)
    metric, supply, stable = r.gates(pairs)
    assert stable["both"]["h_mae"] and stable["both"]["A"]
    assert not stable["both"]["B"] and not stable["both"]["D"] and not stable["both"]["h_and_response"]
    assert next(x for x in supply if x["candidate"] == "both" and x["seed"] == 43)["passed"]
    del scores["both", 43, sites[-1]]
    _, pairs, _ = r.comparisons(scores, sites, r.PRIMARY)
    metric, _, _ = r.gates(pairs)
    item = next(x for x in metric if x["candidate"] == "both" and x["seed"] == 43 and x["metric"] == "h_mae")
    assert item["n"] == 57 and item["lower"] == 30 and not item["passed"]


def test_zero_response_uses_observed_contrast_and_preserves_comparison_denominator():
    sites = ["a", "b"]
    scores = {
        (m, s, site): dict(response_supply_error_abs=0.1, response_supply_physical_abs=0.2 if site == "a" else 0.4)
        for m, s, site in product(r.MODES, r.SEEDS, sites)
        if (m, s, site) != ("network", 71, "b")
    }
    rows, by_site = r.zero_comparisons(scores, sites)
    row = next(v for v in rows if v["cohort"] == "all58" and v["mode"] == "network" and v["seed"] == "both")
    assert row["n"] == 1 and row["zero_mean"] == 0.2 and row["lower"] == 1
    assert len([v for v in by_site if v["mode"] == "network" and v["seed"] == 71]) == 1
    scores["uptake", 43, "a"][r.ZERO] = 0.3
    with pytest.raises(ValueError, match="model-independent"):
        r.zero_comparisons(scores, sites)


def test_free_check_preserves_original_status_and_statistic_differences():
    common = dict(mode="free", seed=43, site="a", arm="base", cohort="other50", day_count=2190, root_support_miss=0.1)
    old = dict(common, mode="joint")
    count, peak, differences = r.compare_metric_row(common, old)
    assert count == 3 and peak == 0 and not differences  # includes seed, day_count and metric
    changed = dict(common, root_support_miss=0.2, day_count=2189)
    _, _, differences = r.compare_metric_row(changed, old)
    assert {v["field"] for v in differences} == {"day_count", "root_support_miss"}
    current = {name: {} for name in r.parent.TABLES}
    earlier = {name: {} for name in r.parent.TABLES}
    current["supply"]["free", 43, "a", "base"] = changed
    earlier["supply"]["joint", 43, "a", "base"] = old
    earlier["supply"]["joint", 43, "a", "slow_plus"] = dict(old, arm="slow_plus")
    new_arms = {a: dict(status="ok") for a in r.audit.ARMS}
    old_arms = {a: dict(status="ok") for a in r.audit.ARMS}
    new_arms["slow_plus"] = dict(status="failed", reason="synthetic")
    seen = {("free", 43): {("a", a): item["status"] for a, item in new_arms.items()}}
    tickets = {("free", 43): {"a": dict(arms=new_arms)}}
    checks, diffs, statuses = r.compare_free("a", 43, current, earlier, seen, {"a": dict(arms=old_arms)}, tickets)
    supply = next(x for x in checks if x["table"] == "supply")
    assert supply["joint_only"] == 1 and supply["mismatches"] == 2 and not supply["consistent"]
    assert len(diffs) == 2 and next(x for x in statuses if x["arm"] == "slow_plus")["free_reason"] == "synthetic"


def test_same_seed_source_pairing_rejects_changed_checkpoint():
    data = SimpleNamespace(evidence={"source": "same"})
    sites = ["a"]
    old = dict(seed=43, checkpoint={"report": "joint"}, runtime={}, sites=sites, selection=data.evidence)
    probe = dict(old, parent="old_process", receipts={mode: {"a": "receipt"} for mode in r.MODES})
    r.check_pairing(probe, old, "old_process", {}, data, sites, 43)
    with pytest.raises(ValueError, match="same B10"):
        r.check_pairing(dict(probe, checkpoint={"report": "other"}), old, "old_process", {}, data, sites, 43)


def test_inspection_requires_controls_for_every_sealed_success(tmp_path):
    site = "a"
    folder = tmp_path / site
    folder.mkdir()
    control = dict(pass_all=True, max_abs=0.0, mismatch=0, full=False, checked=20)
    arm = dict(
        status="ok",
        control=control,
        last_clock=140160,
        closure={"carbon": 0.0},
        uses=dict(year_openings=6, different_days=1),
    )
    items = {a: dict(arm) for a in r.audit.ARMS}
    items["vc90"] = dict(status="failed", reason="scientific failure")
    path = folder / "site.json"
    r.write(path, dict(site=site, mode="network", arms=items))
    record = dict(sites=[site], receipts={site: r.sha(path)})
    seen, _ = r.inspect_probe(tmp_path, record, "network", 43)
    assert seen[site, "vc90"] == "failed" and seen[site, "slow_plus"] == "ok"
    items["slow_plus"] = dict(arm, control=dict(control, pass_all=False))
    r.write(path, dict(site=site, mode="network", arms=items))
    record["receipts"][site] = r.sha(path)
    with pytest.raises(ValueError, match="archived arm control"):
        r.inspect_probe(tmp_path, record, "network", 43)
