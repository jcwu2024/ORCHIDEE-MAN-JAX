from itertools import product
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_trial_water as r


def groups_fixture():
    original = sorted(r.audit.LONG)
    additions = [f"new-{i}" for i in range(12)]
    transfers = [f"transfer-{i}" for i in range(4)]
    others = [f"other-{i}" for i in range(34)]
    sites = original + additions + transfers + others
    return sites, r.station_groups(sites, original, additions, transfers)


def test_fixed_b15a_groups_are_disjoint_and_exact():
    sites, groups = groups_fixture()
    assert {k: len(v) for k, v in groups.items()} == r.GROUP_COUNTS
    assert set(groups["other34"]) == set(sites) - set(groups["original8"] + groups["new12"] + groups["transfer4"])
    with pytest.raises(ValueError, match="disjoint"):
        r.station_groups(sites, groups["original8"], groups["new12"], [*groups["transfer4"][:3], groups["new12"][0]])
    with pytest.raises(ValueError, match="distinct registered"):
        r.location("root", "expand", "expand")


def raw_site(mode, seed, site, complete=True, years=None):
    metrics = dict.fromkeys((*r.process.REQUIRED_SCORES, *r.PHYSICAL), "0.2" if complete else "")
    row = dict(mode=mode, seed=str(seed), site=site, cohort=r.audit.cohort(site), complete=str(complete), **metrics)
    if years is not None:
        row["training_years"] = str(years)
    return row


def test_legacy_and_trial_zero_response_schema_and_actual_years():
    site = sorted(r.audit.LONG)[0]
    legacy = r.parse_site(raw_site("extended", 43, site), "historical", "extended", 43, site, 24)
    trial = raw_site("leaf", 43, site, years=24)
    trial.update(h_zero_response_mae="0.2", h_response_minus_zero="0")
    current = r.parse_site(trial, "leaf", "leaf", 43, site, 24)
    assert legacy[r.ZERO] == current[r.ZERO] == 0.2 and legacy[r.ZERO_DELTA] == current[r.ZERO_DELTA] == 0
    assert legacy["source_mode"] == "extended" and legacy["mode"] == "historical"
    with pytest.raises(ValueError, match="training years"):
        r.parse_site(trial, "leaf", "leaf", 43, site, 6)
    corrupted = dict(trial, h_response_minus_zero="0.1")
    with pytest.raises(ValueError, match="relative to zero"):
        r.parse_site(corrupted, "leaf", "leaf", 43, site, 24)


def models_fixture():
    sites, groups = groups_fixture()
    names = "historical", "expand"
    models = {}
    for name, seed in product(names, r.SEEDS):
        years = {
            site: 24 if site in groups["original8"] or (name == "expand" and site in groups["new12"]) else 6
            for site in sites
        }
        rows = {}
        for i, site in enumerate(sites):
            row = raw_site(name, seed, site, years=years[site])
            if name == "expand" and i < 30:
                row["h_mae"] = "0.1"
                if seed == 43 or i < 29:
                    row["response_supply_error_abs"] = "0.1"
            rows[site] = r.parse_site(row, name, name, seed, site, years[site])
        models[name, seed] = dict(sites=rows, years=years, epochs=10, total_years=sum(years.values()) * 50, step=1450)
    return names, sites, groups, models


def test_joint_water_gate_requires_each_seed_and_both_metrics():
    names, _, groups, models = models_fixture()
    _, pairs, _, zero = r.comparisons(models, names, groups)
    gates, stable = r.gates(pairs)
    assert stable == {"h_mae": True, "response_supply_error_abs": False, "simultaneous": False}
    row = next(x for x in gates if x["seed"] == 71 and x["metric"] == "response_supply_error_abs")
    assert row["n"] == 58 and row["lower"] == 29 and row["delta"] < 0 and not row["passed"]
    zero_row = next(x for x in zero if x["group"] == "all58" and x["seed"] == 43 and x["mode"] == "expand")
    assert zero_row["lower"] == 30 and zero_row["zero_response_mae"] == pytest.approx(0.2)


def test_same_station_both_seed_intersection_and_actual_exposure():
    names, sites, groups, models = models_fixture()
    missing = groups["new12"][0]
    model = models["expand", 71]
    model["sites"][missing] = r.parse_site(
        raw_site("expand", 71, missing, complete=False, years=24), "expand", "expand", 71, missing, 24
    )
    _, pairs, site_pairs, _ = r.comparisons(models, names, groups)
    row = next(x for x in pairs if x["group"] == "new12" and x["seed"] == "both" and x["metric"] == "h_mae")
    assert row["n"] == 11 and row["missing"] == missing and row["baseline_complete"] == 12
    _, stable = r.gates(pairs)
    assert not stable["h_mae"]
    kept = next(
        x for x in site_pairs if x["seed"] == "both" and x["site"] == groups["new12"][1] and x["metric"] == "h_mae"
    )
    assert kept["candidate_training_years_43"] == kept["candidate_training_years_71"] == 24
    assert kept["baseline_training_years_43"] == kept["baseline_training_years_71"] == 6
    exposure = next(
        x for x in r.exposures(models, groups) if x["mode"] == "expand" and x["seed"] == 43 and x["group"] == "all58"
    )
    assert exposure["six_year"] == 38 and exposure["twentyfour_year"] == 20
    assert len(r.check_physical(models, sites)) == 58
    models["expand", 43]["sites"][sites[0]]["response_supply_physical_abs"] += 0.01
    with pytest.raises(ValueError, match="common physical response"):
        r.check_physical(models, sites)


def test_original_failure_remains_planned_and_site_completeness_is_verified(monkeypatch):
    sites, _ = groups_fixture()
    data = SimpleNamespace(
        paths={
            (site, 6): (None, None, None, dict(case="case", report="report", arms=dict.fromkeys(r.audit.ARMS, "label")))
            for site in sites
        }
    )
    failed = sites[0]
    rows = {site: raw_site("joint", 43, site, complete=site != failed) for site in sites}
    arms = {
        (site, arm): dict(
            mode="joint",
            seed="43",
            site=site,
            arm=arm,
            cohort=r.audit.cohort(site),
            status="failed" if site == failed and arm == "vc90" else "ok",
            reason="strict numerical failure" if site == failed and arm == "vc90" else "",
        )
        for site, arm in product(sites, r.audit.ARMS)
    }
    tickets = {
        site: dict(
            site=site,
            case="case",
            report="report",
            reference=dict.fromkeys(r.audit.ARMS, "label"),
            arms={a: {k: arms[site, a][k] for k in ("status", "reason")} for a in r.audit.ARMS},
        )
        for site in sites
    }
    monkeypatch.setattr(r, "read_json", lambda path, digest: tickets[path.parent.name])
    record = dict(sites=sites, receipts=dict.fromkeys(sites, "synthetic"))
    from pathlib import Path

    normalized, attempts = r.check_attempts(
        Path("folder"), record, "joint", "joint", 43, data, rows, arms, dict.fromkeys(sites, 6)
    )
    assert len(normalized) == 58 and len(attempts) == 290 and not normalized[failed]["complete"]
    assert sum(a["status"] == "failed" for a in attempts) == 1
    rows[failed] = raw_site("joint", 43, failed)
    with pytest.raises(ValueError, match="complete five-arm"):
        r.check_attempts(Path("folder"), record, "joint", "joint", 43, data, rows, arms, dict.fromkeys(sites, 6))


def test_sealed_tsv_row_count_and_duplicate_key(tmp_path):
    path = tmp_path / "sites.tsv"
    path.write_text("mode\tseed\tsite\ntrial\t43\ta\ntrial\t43\tb\n", encoding="utf8")
    proof = dict(sha=r.sha(path), count=2)
    assert set(r.read_table(path, proof, ("mode", "seed", "site"))) == {("trial", 43, "a"), ("trial", 43, "b")}
    path.write_text("mode\tseed\tsite\ntrial\t43\ta\ntrial\t43\ta\n", encoding="utf8")
    with pytest.raises(ValueError, match="unique keys"):
        r.read_table(path, dict(sha=r.sha(path), count=2), ("mode", "seed", "site"))
