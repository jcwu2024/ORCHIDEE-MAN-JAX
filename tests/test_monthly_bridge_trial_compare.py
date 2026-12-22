"""Synthetic independent transfer pair tables and the registered biomass gates."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_trial_compare as compare


def roster():
    return {
        f"site{i}": dict(
            site=f"site{i}",
            rank=i,
            group="transfer" if i <= 4 else "added",
            teacher_status="admitted",
            physical_verified=True,
            row_sha=f"row{i}",
        )
        for i in range(1, 17)
    }


def family(label, seed, sites, failure=None):
    from research.monthly_coarse_graining import bridge_annual as annual

    actual_years = {s: 6 if label == "joint" or spec["rank"] <= 4 else 24 for s, spec in sites.items()}
    proof = dict(
        roster=sites,
        training_windows=actual_years,
        references={"expand_reference": compare.REFERENCE},
        fit=dict(report=f"{label}-{seed}", weights=f"weights-{label}-{seed}"),
        forecast_report=f"forecast-{label}-{seed}",
    )
    tables = {k: [] for k in compare.TABLES}
    for backend in compare.BACKENDS:
        for site, spec in sites.items():
            physical = np.arange(48 * 6, dtype=np.float64).reshape(48, 6) + spec["rank"]
            delta = 2.0 if label == "joint" else (1.0 if seed == 43 else -0.5)
            ok = (backend, site) != failure
            modeled = physical + delta if ok else None
            prefix = dict(
                kind=label,
                seed=seed,
                backend=backend,
                site=site,
                cohort="transfer4" if spec["rank"] <= 4 else "new12",
                group=spec["group"],
                rank=spec["rank"],
                status="ok" if ok else "failed",
            )
            attempt = dict(
                **prefix,
                teacher_status=spec["teacher_status"],
                physical_verified="True",
                reason="" if ok else "synthetic strict failure",
                training_years=actual_years[site],
                fit=proof["fit"]["report"],
                weights=proof["fit"]["weights"],
                forecast_report=proof["forecast_report"],
                physical_sha=f"physical-{site}",
                **dict.fromkeys(compare.PARAMS, 1.0),
            )
            if ok:
                attempt.update(T=abs(delta), **dict.fromkeys(compare.OBS, abs(delta)))
                for stock in compare.STOCKS:
                    attempt.update({f"{stock}_error": delta, f"{stock}_abs_error": abs(delta)})
            tables["ATTEMPTS"].append(attempt)
            for i, year in enumerate(annual.YEARS):
                row = dict(**prefix, year=year, year_end_clock=int(annual.CLOCKS[(i + 1) * 365 - 1]))
                for j, var in enumerate(compare.OBS):
                    row.update(
                        {
                            f"{var}_physical": physical[i, j],
                            f"{var}_predicted": modeled[i, j] if ok else None,
                            f"{var}_error": delta if ok else None,
                        }
                    )
                tables["TRAJECTORIES"].append(row)
            for window, (lo, hi) in annual.WINDOWS.items():
                errors = annual.period_errors(physical, modeled, window)
                for j, var in enumerate(compare.OBS):
                    tables["SITE_PERIODS"].append(
                        dict(
                            **prefix,
                            window=window,
                            variable=var,
                            unit=annual.UNITS[var],
                            first_year=lo,
                            last_year=hi,
                            years=hi - lo + 1,
                            **{k: v[j] for k, v in errors.items()},
                            abs_bias=abs(delta) if ok else None,
                            abs_end_error=abs(delta) if ok else None,
                        )
                    )
    return tables, proof


def test_long_mae_and_endpoint_gate_with_incomplete_strict_transfer(tmp_path):
    sites = roster()
    raw, proofs = {}, {}
    for label in ("joint", "leaf"):
        for seed in compare.SEEDS:
            fail = ("strict", "site4") if (label, seed) == ("leaf", 71) else None
            raw[label, seed], proofs[label, seed] = family(label, seed, sites, fail)
    outputs, verified_roster = compare.comparison_tables(raw, proofs, "leaf", "joint")
    assert verified_roster == sites
    assert len(outputs["ATTEMPTS"]) == 128 and len(outputs["TRAJECTORIES"]) == 6144
    assert len(outputs["SITE_PERIODS"]) == 3072 and len(outputs["GATES"]) == 8
    decisions = {x["cohort"]: x for x in outputs["DECISIONS"]}
    assert decisions["new12"]["stable_biomass_improvement"]
    assert not decisions["transfer4"]["stable_biomass_improvement"]
    assert decisions["transfer4"]["signed_both_seeds"] and decisions["transfer4"]["status"] == "incomplete"
    new = next(
        r
        for r in outputs["PAIRS"]
        if (r["cohort"], r["backend"], r["aggregation"], r["variable"], r["metric"])
        == ("new12", "strict", "two_seed_site_mean", "BGB", "bias")
    )
    assert new["n_paired"] == 12 and new["baseline"] == 2 and new["candidate"] == 0.25
    assert new["candidate_magnitude"] == 0.75 and new["reduction_pct"] == 62.5 and new["improved"] == 12
    lost = next(
        r
        for r in outputs["PAIR_SITES"]
        if (r["cohort"], r["backend"], r["aggregation"], r["variable"], r["metric"], r["site"])
        == ("transfer4", "strict", "two_seed_site_mean", "AGB", "mae", "site4")
    )
    assert not lost["paired"] and lost["candidate_count"] == 1 and lost["candidate"] is None
    assert lost["baseline_training_years"] == lost["candidate_training_years"] == 6
    loo = next(
        r
        for r in outputs["LOO"]
        if (r["cohort"], r["backend"], r["aggregation"], r["variable"], r["metric"], r["excluded"])
        == ("transfer4", "strict", "two_seed_site_mean", "AGB", "mae", "site4")
    )
    assert not loo["removed_paired"] and loo["n_paired"] == loo["original_n_paired"] == 3
    assert compare.output_path(tmp_path, "leaf", "joint") == tmp_path / compare.BASE / "leaf_vs_joint"
    with pytest.raises(ValueError):
        compare.output_path(tmp_path, "joint", "joint")
    raw["joint", 43]["SITE_PERIODS"][0]["mae"] += 1
    with pytest.raises(ValueError, match="window"):
        compare.validated_tables(raw["joint", 43], proofs["joint", 43], "joint", 43)


def test_biomass_majority_and_each_end_stock_are_independent():
    rows = []
    for cohort in ("new12", "transfer4"):
        expected = 12 if cohort == "new12" else 4
        for backend in compare.BACKENDS:
            for seed in compare.SEEDS:
                for stock in compare.STOCKS:
                    for metric in ("mae", "end_error"):
                        rows.append(
                            dict(
                                cohort=cohort,
                                backend=backend,
                                seed=seed,
                                variable=stock,
                                metric=metric,
                                aggregation="seed",
                                expected=expected,
                                n_paired=expected,
                                magnitude_delta=-0.5,
                                baseline_magnitude=1.0,
                                candidate_magnitude=0.5,
                                improved=expected,
                            )
                        )
    wrong = next(
        r
        for r in rows
        if (r["cohort"], r["backend"], r["seed"], r["variable"], r["metric"]) == ("new12", "strict", 43, "AGB", "mae")
    )
    wrong["improved"] = 6
    end = next(
        r
        for r in rows
        if (r["cohort"], r["backend"], r["seed"], r["variable"], r["metric"])
        == ("transfer4", "signed", 71, "BGB", "end_error")
    )
    end["magnitude_delta"] = 0.1
    gates, decisions = compare.gates(rows, "leaf", "joint")
    assert len(gates) == 8 and not any(r["stable_biomass_improvement"] for r in decisions)
    assert not next(r for r in gates if r["cohort"] == "new12" and r["backend"] == "strict" and r["seed"] == 43)[
        "AGB_mae_majority"
    ]


def test_old_score_join_preserves_failure_and_checks_archive_digest(tmp_path):
    key = ("historical", 43, "strict", "site4")
    common = dict(
        status="failed",
        raw_status="failed",
        readback="verified",
        reason="scientific failure",
        fit="fit",
        weights="weights",
        training_years="6",
        rank="4",
        group="transfer",
        physical_verified="True",
        teacher_status="admitted",
    )
    attempt = {key: dict(**common, attempt_sha="a")}
    scores = {key: dict(**common, attempt="a", run="old")}
    compare.merge_old_scores(attempt, scores)
    assert "T" not in attempt[key] and attempt[key]["forecast_report"] == "old"
    scores[key]["attempt"] = "other"
    with pytest.raises(ValueError, match="identity"):
        compare.merge_old_scores(attempt, scores)
    path = tmp_path / "synthetic.tsv"
    path.write_text("field\nvalue\n", encoding="utf8")
    proof = dict(rows=1, sha=compare.sha(path))
    assert compare.read_table(tmp_path, path.name, proof) == [{"field": "value"}]
    path.write_text("field\nother\n", encoding="utf8")
    with pytest.raises(ValueError):
        compare.read_table(tmp_path, path.name, proof)
