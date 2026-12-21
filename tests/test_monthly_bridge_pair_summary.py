"""B10 comparisons keep two references, failures and two-seed site support."""

from collections import defaultdict

import pytest

from research.monthly_coarse_graining import bridge_pair_summary as summary


def model(objective, seed, value, fail=None):
    tables = defaultdict(list)
    for backend in summary.BACKENDS:
        header = dict(objective=objective, seed=seed, backend=backend)
        for site in summary.paired.DEV:
            physical_failure = site == summary.assess.original.DEV_FAILURE
            model_failure = (backend, site) == fail
            status = "physical_failed" if physical_failure else "model_failed" if model_failure else "ok"
            score = value if status == "ok" else None
            tables["development"].append(
                dict(**header, site=site, status=status, A=score, B=score, D=score, available_base=score)
            )
            for arm in summary.assess.dev.ARMS:
                tables["attempts"].append(
                    dict(
                        **header,
                        site=site,
                        domain="development",
                        arm=arm,
                        status="failed" if model_failure else status,
                        reason="existing failure" if status != "ok" else "",
                        last_clock=140160 if status == "ok" else None,
                    )
                )
                if status == "ok":
                    pick = "mixed_lo" if site == "163.0-101.0" and arm == "base" else arm
                    own_fit = (0.0 if pick == "base" else 4.0) if arm == "base" else -1.0
                    shared_fit = 0.0 if arm == "base" else -1.0
                    tables["choices"].append(
                        dict(
                            **header,
                            site=site,
                            target=arm,
                            physical=arm,
                            own=pick,
                            shared=arm,
                            own_fit_delta=own_fit,
                            own_future_delta=2 * own_fit,
                            shared_fit_delta=shared_fit,
                            shared_future_delta=2 * shared_fit,
                        )
                    )
        for site in summary.paired.LONG:
            failed = site == summary.assess.long.OLD_FAILURE
            status = "physical_failed" if failed else "ok"
            score = None if failed else value
            tables["endpoints"].append(
                dict(**header, site=site, status=status, T=score, AGB_error=None if failed else -score, BGB_error=score)
            )
            tables["attempts"].append(
                dict(
                    **header,
                    site=site,
                    domain="long",
                    arm="base",
                    status=status,
                    reason="existing failure" if failed else "",
                    last_clock=None if failed else 876000,
                )
            )
    return dict(tables)


def test_comparison_grid_two_references_and_primary_only_joint():
    loaded, comparisons = summary.comparison_grid(("joint",))
    assert loaded == ("grouped", "joint")
    assert comparisons == (("grouped", "historical"), ("joint", "historical"), ("joint", "grouped"))
    assert len(summary.comparison_grid(summary.OBJECTIVES)[1]) == 7
    with pytest.raises(ValueError):
        summary.comparison_grid(("joint", "joint"))


def test_model_scores_are_absolute_for_endpoints_and_failures_are_missing():
    tables = model("joint", 43, 0.9, ("strict", "163.0-101.0"))
    values = summary.model_values(tables, "joint", 43)
    assert "163.0-101.0" not in values["strict"]["D"]
    assert values["signed"]["D"]["163.0-101.0"] == 0.9
    assert values["strict"]["AGB"][summary.assess.long.MAIN[0]] == 0.9
    tables["attempts"].pop()
    with pytest.raises(ValueError, match="grid"):
        summary.model_values(tables, "joint", 43)


def test_per_seed_gate_and_two_seed_means_keep_failed_entry():
    tables = {}
    for seed in summary.SEEDS:
        tables["grouped", seed] = model("grouped", seed, 1.0)
        tables["joint", seed] = model("joint", seed, 0.8, ("strict", "163.0-101.0") if seed == 71 else None)
    values = {k: summary.model_values(v, *k) for k, v in tables.items()}
    rows = defaultdict(list)
    summary.add_comparison(rows, tables, values, "joint", "grouped")
    assert (len(rows["pairs"]), len(rows["sites"]), len(rows["choices"]), len(rows["decisions"])) == (36, 270, 96, 64)
    gates = {(r["seed"], r["backend"]): r for r in rows["gates"]}
    assert gates[43, "strict"]["full_eligible"]
    assert not gates[71, "strict"]["dev_complete"]
    assert not gates[71, "strict"]["base_move_eligible"]
    assert gates[71, "signed"]["full_eligible"]
    record = next(
        r
        for r in rows["sites"]
        if (r["aggregation"], r["backend"], r["metric"], r["site"])
        == ("two_seed_site_mean", "strict", "D", "163.0-101.0")
    )
    assert record["status"] == "reference_only" and record["before_seed_count"] == 2 and record["after_seed_count"] == 1
    choice = next(
        r
        for r in rows["choices"]
        if (r["seed"], r["backend"], r["site"], r["target"]) == (71, "strict", "163.0-101.0", "base")
    )
    assert choice["before_own"] == "mixed_lo" and choice["after_own"] is None
    assert choice["before_own_future_delta"] == 8.0 and choice["after_own_future_delta"] is None


def test_joint_requires_both_references_and_both_signed_strict_seeds():
    comparisons = (("joint", "grouped"), ("joint", "historical"))
    gates = [
        dict(objective=o, reference=r, seed=s, backend=b, full_eligible=True)
        for o, r in comparisons
        for s in summary.SEEDS
        for b in summary.BACKENDS
    ]
    _, primary = summary.eligibility(gates, comparisons)
    assert primary[0]["primary_eligible"]
    gates[-1]["full_eligible"] = False
    rows, primary = summary.eligibility(gates, comparisons)
    assert rows[0]["full_eligible"] and not rows[1]["full_eligible"]
    assert not primary[0]["primary_eligible"]


def test_factorial_interaction_needs_four_conditions_and_two_seeds():
    values = {}
    for objective, factor in (("grouped", 4.0), ("base", 3.0), ("response", 2.0), ("joint", 0.0)):
        for seed in summary.SEEDS:
            values[objective, seed] = {
                b: {m: dict.fromkeys(summary.paired.registered(m), factor) for m in summary.METRICS}
                for b in summary.BACKENDS
            }
    site = summary.assess.long.MAIN[0]
    del values["response", 71]["strict"]["T"][site]
    rows = summary.interaction_rows(values)
    result = next(
        r
        for r in rows
        if (r["aggregation"], r["backend"], r["metric"], r["site"]) == ("two_seed_site_mean", "strict", "T", site)
    )
    assert result["n"] == 1 and result["interaction"] is None
    other = next(
        r
        for r in rows
        if (r["aggregation"], r["backend"], r["metric"], r["site"])
        == ("two_seed_site_mean", "strict", "T", summary.assess.long.MAIN[1])
    )
    assert other["n"] == 2 and other["interaction"] == -1
