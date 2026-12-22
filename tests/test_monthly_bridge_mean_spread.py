"""Synthetic sealed comparison exports for the B26 spread readback."""

import csv
import json
from itertools import product
from statistics import fmean

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_mean_spread as spread
from research.monthly_coarse_graining.compact_audit import AuditError, sha


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf8")
    return sha(path)


def write_table(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return {"rows": len(rows), "sha": sha(path)}


def predictions(model, candidate, seed, backend, site_index):
    years = np.arange(len(spread.YEARS), dtype=np.float64)
    physical = 100.0 + site_index + years[:, None] + np.arange(len(spread.OBS))
    amplitude = np.where(years < 24, 2.0, 4.0)
    amplitude[-1] = 6.0
    amplitude *= (1 + site_index) * (2 if backend == "signed" else 1)
    # Neighbors straddle zero: taking the magnitude after averaging is wrong.
    displacement = np.where(years % 2 == 0, amplitude, -amplitude)[:, None]
    offset = 100.0 if model == candidate else 30.0
    modeled = physical + offset
    if seed == 71:
        modeled += displacement * (0.5 if model == candidate else 1.0)
    return physical, modeled


def export(root, candidate, main_members):
    """Two independent, synthetic exports following the existing TSV/JSON schemas."""
    baseline = spread.PARENTS[candidate]
    models = (baseline, candidate)
    new = [f"new{i:02}" for i in range(12)]
    short = [f"short{i:02}" for i in range(4)]
    members = [*main_members, *new, *short]
    ranks = {s: i for i, s in enumerate(short + new, 1)}
    roster = {
        s: dict(rank=i, group="transfer" if i <= 4 else "added", teacher_status="ok", physical_verified=True)
        for s, i in ranks.items()
    }
    windows = {s: 24 for s in main_members}
    windows.update({s: 24 if candidate == "mean20" else 6 for s in new})
    windows.update({s: 6 for s in short})
    windows.update({f"other{i:02}": 6 for i in range(34)})
    runtime = {"backend": "cpu", "x64": True}
    base = root / spread.BASE
    main_folder = base / candidate / "decision" / baseline
    extra_folder = base / f"{candidate}_vs_{baseline}"
    original = dict(
        objective=candidate,
        reference=baseline,
        protocols=dict(transfer=spread.TRANSFER),
        runtime=runtime,
        main=list(main_members),
        seeds=spread.SEEDS,
        backends=spread.BACKENDS,
        inputs={},
    )
    extra = dict(
        format=1,
        status="complete",
        candidate=candidate,
        baseline=baseline,
        reference=spread.REFERENCE,
        roster=roster,
        runtime=runtime,
        protocol=spread.TRANSFER,
        main_window="future24",
        inputs={},
    )
    rows = {key: [] for key in (*spread.MAIN_TABLES, *spread.EXTRA_TABLES)}
    mae = {}
    for model, seed in product(models, spread.SEEDS):
        ck = dict(
            report=f"{model}-{seed}-fit",
            weights=f"{model}-{seed}-weights",
            step=232,
            network=dict(seed=seed, width=24, memory=48),
        )
        receipt = dict(
            name=model,
            seed=seed,
            step=232,
            report=ck["report"],
            weights=ck["weights"],
            protocol=spread.PROTOCOL if model == candidate else "parent-protocol",
            transfer=spread.TRANSFER,
            nlong=sum(n == 24 for n in windows.values()),
        )
        key = f"{model}/{seed}"
        long = f"{model}-{seed}-original-long"
        other_long = f"{model}-{seed}-extra-long"
        common = dict(fit=ck, fit_path=str(root / "fit" / model / str(seed)), training_windows=windows)
        original["inputs"][key] = dict(
            **common,
            trial_proof=receipt,
            proof={str(spread.original_path(root, model, seed)): long},
        )
        extra["inputs"][key] = dict(
            **common,
            acceptance=receipt,
            references=dict(expand_reference=spread.REFERENCE),
            roster=roster,
            forecast_report=other_long,
        )
        for backend, (i, site) in product(spread.BACKENDS, enumerate(members)):
            failure = (
                model == candidate
                and seed == 71
                and backend == "strict"
                and site == new[0]
                or model == baseline
                and seed == 43
                and backend == "signed"
                and site == short[0]
            )
            status = "failed" if failure else "ok"
            shared = dict(seed=seed, backend=backend, site=site, status=status)
            main = site in main_members
            if main:
                prefix = dict(objective=model, model=model, **shared)
                ids = dict(report=long, checkpoint=ck["weights"])
                trajectory_key, attempt_key = "annual_trajectories", "annual_attempts"
            else:
                spec = roster[site]
                prefix = dict(
                    kind=model,
                    **shared,
                    rank=spec["rank"],
                    group=spec["group"],
                    cohort="transfer4" if site in short else "new12",
                )
                ids = dict(
                    fit=ck["report"],
                    weights=ck["weights"],
                    forecast_report=other_long,
                    teacher_status=spec["teacher_status"],
                    physical_verified=spec["physical_verified"],
                    physical_sha=f"{site}-physical",
                )
                trajectory_key, attempt_key = "TRAJECTORIES", "ATTEMPTS"
            rows[attempt_key].append(
                dict(
                    **prefix,
                    **ids,
                    training_years=windows[site],
                    reason="synthetic failure" if failure else "",
                    reference_sha=f"{site}-reference",
                    daily_sha=None if failure else key + "-daily",
                    final_sha=None if failure else key + "-final",
                    attempt_sha=key + "-attempt",
                    **{p: j + 1.0 for j, p in enumerate(spread.PARAMS)},
                )
            )
            physical, predicted = predictions(model, candidate, seed, backend, i)
            mae[model, seed, backend, site] = (
                None if failure else float(np.mean(np.abs(predicted[24:, 2] - physical[24:, 2])))
            )
            for j, year in enumerate(spread.YEARS):
                values = {}
                for k, var in enumerate(spread.OBS):
                    values.update(
                        {
                            f"{var}_physical": physical[j, k],
                            f"{var}_predicted": None if failure else predicted[j, k],
                            f"{var}_error": None if failure else predicted[j, k] - physical[j, k],
                        }
                    )
                rows[trajectory_key].append(
                    dict(
                        **prefix,
                        year=year,
                        year_end_clock=35040 + 48 * 365 * (j + 1),
                        **values,
                    )
                )

    def available(model, backend, site):
        return [mae[model, s, backend, site] for s in spread.SEEDS if mae[model, s, backend, site] is not None]

    for (cohort, sites), backend in product(
        [("original8", main_members), ("new12", new), ("transfer4", short)], spread.BACKENDS
    ):
        main = cohort == "original8"
        common = dict(
            aggregation="two_seed_site_mean", window="future24", variable="AGB", metric="mae", backend=backend
        )
        if main:
            common.update(objective=candidate, reference=baseline)
            pair_key, site_key = "annual_pairs", "annual_pair_sites"
        else:
            common.update(candidate_model=candidate, baseline_model=baseline, cohort=cohort)
            pair_key, site_key = "PAIRS", "PAIR_SITES"
        completed = {m: {} for m in models}
        for site in sites:
            a, b = [available(m, backend, site) for m in models]
            for model, values in zip(models, (a, b), strict=True):
                if len(values) == 2:
                    completed[model][site] = fmean(values)
            old, new_value = [completed[m].get(site) for m in models]
            if main:
                fields = dict(before_seed_n=len(a), after_seed_n=len(b), before=old, after=new_value)
            else:
                fields = dict(
                    baseline_count=len(a),
                    candidate_count=len(b),
                    baseline=old,
                    candidate=new_value,
                    paired=old is not None and new_value is not None,
                )
            rows[site_key].append(dict(**common, site=site, **fields))
        paired = [s for s in sites if all(s in completed[m] for m in models)]
        old, new_value = [fmean(completed[m][s] for s in paired) if paired else None for m in models]
        before_n, after_n = [len(completed[m]) for m in models]
        if main:
            fields = dict(
                before_n=before_n,
                after_n=after_n,
                n=len(paired),
                before_mean=old,
                after_mean=new_value,
                missing_before=",".join(s for s in sites if s not in completed[baseline]),
                missing_after=",".join(s for s in sites if s not in completed[candidate]),
            )
        else:
            fields = dict(
                n_baseline=before_n,
                n_candidate=after_n,
                n_paired=len(paired),
                baseline=old,
                candidate=new_value,
                common_sites=",".join(paired),
            )
        rows[pair_key].append(dict(**common, expected=len(sites), **fields))

    main_folder.mkdir(parents=True)
    extra_folder.mkdir(parents=True)
    original_files = {
        f"BRIDGE_TRIAL_DECISION_{k.upper()}": write_table(
            main_folder / f"BRIDGE_TRIAL_DECISION_{k.upper()}.tsv", rows[k]
        )
        for k in spread.MAIN_TABLES
    }
    original["counts"] = {k: len(rows[k]) for k in spread.MAIN_TABLES}
    extra["tables"] = {
        k: write_table(extra_folder / f"BRIDGE_TRIAL_COMPARE_{k}.tsv", rows[k]) for k in spread.EXTRA_TABLES
    }
    # Unused development and decision tables may stay unopened.
    original["counts"]["development"] = 1
    original_files["BRIDGE_TRIAL_DECISION_DEVELOPMENT"] = {"sha": "unused"}
    extra["tables"]["GATES"] = {"rows": 1, "sha": "unused"}
    write_json(
        main_folder / "complete.json",
        {
            "run": write_json(main_folder / "run.json", original),
            **{name: info["sha"] for name, info in original_files.items()},
        },
    )
    write_json(extra_folder / "complete.json", {"run": write_json(extra_folder / "run.json", extra)})
    return runtime, main_folder, extra_folder


@pytest.mark.parametrize("candidate", ["mean8", "mean20"])
def test_collect_spread_from_comparisons(tmp_path, candidate):
    from research.monthly_coarse_graining import window_long

    runtime, original, extra = export(tmp_path, candidate, window_long.MAIN)
    tables, groups, proof, checkpoints = spread.collect(tmp_path, runtime, candidate)
    assert {k: len(v) for k, v in tables.items()} == {
        "SPREAD": 108,
        "SPREAD_SITES": 864,
        "ATTEMPTS": 192,
        "SUPPORT": 6,
    }
    assert len(checkpoints) == 4
    assert proof["original"]["path"] == str(original.resolve())
    assert proof["extra"]["path"] == str(extra.resolve())
    assert {k: len(v) for k, v in groups.items()} == {"original8": 8, "new12": 12, "short4": 4}
    summary = {(r["cohort"], r["backend"], r["window"], r["variable"]): r for r in tables["SPREAD"]}
    for variable in spread.OBS:
        row = summary["original8", "strict", "first24", variable]
        assert row["baseline_spread"] == pytest.approx(9.0)
        assert row["candidate_spread"] == pytest.approx(4.5)
        assert row["reduction_pct"] == pytest.approx(50.0)
        assert row["common_n"] == 8
        row = summary["original8", "strict", "future24", variable]
        assert row["baseline_spread"] == pytest.approx((23 * 4 + 6) / 24 * 4.5)
        row = summary["original8", "strict", "end2010", variable]
        assert row["baseline_spread"] == pytest.approx(27.0)
        assert row["first_year"] == row["last_year"] == 2010
    row = summary["new12", "strict", "first24", "AGB"]
    assert (row["baseline_n"], row["candidate_n"], row["common_n"]) == (12, 11, 11)
    assert row["baseline_spread"] == 30.0  # The failed site's baseline also leaves the mean.
    assert row["candidate_spread"] == 15.0
    assert row["missing_candidate"] == "new00"
    row = summary["new12", "signed", "first24", "AGB"]
    assert row["common_n"] == 12
    assert row["baseline_spread"] == 58.0
    row = summary["short4", "signed", "first24", "AGB"]
    assert (row["baseline_n"], row["candidate_n"], row["common_n"]) == (3, 4, 3)
    assert row["missing_baseline"] == "short00"
    failed = [r for r in tables["ATTEMPTS"] if r["status"] == "failed"]
    assert len(failed) == 2 and all(r["reason"] == "synthetic failure" and not r["common_site"] for r in failed)
    excluded = [r for r in tables["SPREAD_SITES"] if r["site"] == "new00" and r["backend"] == "strict"]
    assert len(excluded) == 18
    assert all(r["baseline_spread"] is None and r["candidate_spread"] is None for r in excluded)
    assert all(r["baseline_seed_n"] == 2 and r["candidate_seed_n"] == 1 for r in excluded)


def test_seals_and_pair_support_reject_inconsistent_exports(tmp_path):
    from research.monthly_coarse_graining import window_long

    runtime, original_folder, extra_folder = export(tmp_path, "mean8", window_long.MAIN)
    original, original_tables, _ = spread.sealed_tables(original_folder, True)
    extra, extra_tables, _ = spread.sealed_tables(extra_folder, False)
    groups = spread.bind_inputs(original, extra, "mean8", runtime, window_long.MAIN)
    data = spread.trajectories(tmp_path, original, original_tables, "mean8", groups["original8"], True)
    original_tables["annual_pairs"][0]["before_n"] = "7"
    with pytest.raises(ValueError, match="original eight exported comparison support"):
        spread.check_pair_support(original_tables, data, "mean8", {"original8": groups["original8"]}, True)
    extra_tables["TRAJECTORIES"][0]["year_end_clock"] = "0"
    with pytest.raises(ValueError, match="annual attempt availability and year-end clock"):
        spread.trajectories(tmp_path, extra, extra_tables, "mean8", groups["new12"] + groups["short4"], False)
    extra["inputs"]["mean8/71"]["fit"]["weights"] = "other"
    with pytest.raises(ValueError, match="same B26 mean/parent checkpoint"):
        spread.bind_inputs(original, extra, "mean8", runtime, window_long.MAIN)
    target = extra_folder / "BRIDGE_TRIAL_COMPARE_TRAJECTORIES.tsv"
    with target.open("a", encoding="utf8") as stream:
        stream.write("tampered\n")
    with pytest.raises(AuditError, match="SHA-256 mismatch"):
        spread.sealed_tables(extra_folder, False)
