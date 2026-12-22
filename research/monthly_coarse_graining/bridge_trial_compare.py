"""Paired same-site annual transfer readback across two registered M48 trials."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--name", required=True)
    parser.add_argument("--baseline", required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import bridge_trial_transfer as transfer
from .compact_audit import OBS, PARAMS, check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE, SEEDS, BACKENDS = transfer.BASE, transfer.SEEDS, transfer.BACKENDS
PLAN = Path(__file__).with_name("BRIDGE_TRANSFER_PROTOCOL.md")
PROTOCOL = "2f5f8a0b7e6932118287543329db14c6bd68ba2bfab09c6649edaa07cc832b54"
REFERENCE = "aa14b7678f5e009dfadcc4c819e2c3375d21f5965dc2442ad47b4dc1b9d15a1d"
ANNUAL_SHA = "0036e9f40182df3dd7b52918ff2a5ea54a21e630ff648e3fbed8bf7fa58c140b"
OLD = ("historical", "expand")
TABLES = ("ATTEMPTS", "TRAJECTORIES", "SITE_PERIODS")
STOCKS = ("AGB", "BGB")
MAIN_WINDOW = "future24"
METRICS = (
    tuple((name, m) for name in OBS for m in ("mae", "bias"))
    + tuple((name, "end_error") for name in STOCKS)
    + (("T", "score"),)
)


def output_path(root, name, baseline):
    verify(name != baseline, "distinct transfer comparison models")
    for label in (name, baseline):
        transfer.output_path(root, label, SEEDS[0])
    return Path(root) / BASE / f"{name}_vs_{baseline}"


def source_ids():
    return transfer.source_ids() | scripts(("bridge_trial_compare",))


def read_table(folder, filename, proof):
    with check_file(folder / filename, proof["sha"]).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    verify(len(rows) == proof["rows"], "sealed transfer table count")
    return rows


def index(rows, key, expected):
    result = {key(r): r for r in rows}
    verify(len(rows) == len(result) == len(expected) and set(result) == expected, "transfer planned table grid")
    return result


def merge_old_scores(attempts, scores):
    """The older annual archive has no T column; its sealed time report supplies it."""
    for k, row in attempts.items():
        score = scores[k]
        verify(
            all(
                row[field] == score[field]
                for field in (
                    "status",
                    "raw_status",
                    "readback",
                    "reason",
                    "fit",
                    "weights",
                    "training_years",
                    "rank",
                    "group",
                    "physical_verified",
                    "teacher_status",
                )
            )
            and (not score["attempt"] or row["attempt_sha"] == score["attempt"]),
            "B15b old annual and time score attempt identity",
        )
        if row["status"] == "ok":
            verify(
                row["daily_sha"] == score["daily"] and row["final_sha"] == score["final"],
                "B15b prediction digest identity",
            )
            row.update(
                {
                    f: score[f]
                    for f in (
                        "T",
                        *OBS,
                        "AGB_error",
                        "AGB_abs_error",
                        "BGB_error",
                        "BGB_abs_error",
                        "AGB_physical_end",
                        "AGB_predicted_end",
                        "BGB_physical_end",
                        "BGB_predicted_end",
                    )
                }
            )
        row.update(
            {
                f: score.get(f, "")
                for f in (
                    "closure_live_gC",
                    "closure_npp_gC",
                    "last_clock",
                    "negative_days",
                    "comparison",
                    "first_negative_clock",
                    "first_negative_gpp",
                )
            }
        )
        row["forecast_report"] = score["run"]


def old_tables(root, ident):
    """The immutable B15b annual snapshot and its original future-window T report."""
    base = Path(root) / BASE.parent / "expand"
    folder, time_folder = base / "annual", base / "times" / "report"
    record = read_json(folder / "run.json", ANNUAL_SHA)
    time = read_json(time_folder / "run.json", record["report"])
    verify(
        read_json(folder / "complete.json") == dict(run=ANNUAL_SHA)
        and read_json(time_folder / "complete.json") == dict(run=record["report"])
        and record["status"] == time["status"] == "complete"
        and record["runtime"] == time["runtime"] == ident
        and record["references"] == time["references"]
        and record["references"]["expand_reference"] == REFERENCE
        and record["roster"] == time["roster"]
        and record["main_window"] == MAIN_WINDOW
        and tuple(record["seeds"]) == SEEDS
        and tuple(record["backends"]) == BACKENDS,
        "frozen B15b annual and time-readback releases",
    )
    tables = {}
    for name, proof in record["tables"].items():
        filename = f"BRIDGE_EXPAND_ANNUAL_{name}.tsv"
        if name in TABLES:
            tables[name] = read_table(folder, filename, proof)
        else:
            check_file(folder / filename, proof["sha"])
    verify(set(tables) == set(TABLES), "B15b required annual tables")
    roster = record["roster"]
    expected = set(product(OLD, SEEDS, BACKENDS, roster))

    def key(row):
        return row["kind"], int(row["seed"]), row["backend"], row["site"]

    scores = index(read_table(time_folder, "BRIDGE_EXPAND_TIMES_SITES.tsv", time["tables"]["sites"]), key, expected)
    attempts = index(tables["ATTEMPTS"], key, expected)
    merge_old_scores(attempts, scores)
    predictions = {(r["kind"], r["seed"]): r for r in record["predictions"]}
    runs = {(r["kind"], r["seed"]): r for r in time["runs"]}
    verify(
        set(predictions) == set(runs) == set(product(OLD, SEEDS))
        and len(predictions) == len(record["predictions"]) == len(time["runs"]),
        "B15b prediction receipt grid",
    )
    for k, p in predictions.items():
        r = runs[k]
        verify(
            p["report"] == r["report"]
            and p["checkpoint"]["report"] == r["fit"]
            and p["checkpoint"]["weights"] == r["weights"]
            and p["controls_passed"] == r["controls_passed"]
            and all(
                x["forecast_report"] == p["report"] and x["fit"] == r["fit"] and x["weights"] == r["weights"]
                for key, x in attempts.items()
                if key[:2] == k
            ),
            "B15b frozen prediction/score provenance",
        )
    return folder, record, time_folder, time, tables, predictions


def old_summary(root, name, seed, ident, frozen):
    from . import bridge_trials

    folder, record, time_folder, time, tables, predictions = frozen
    p = predictions[name, seed]
    fit, meta, _, ck, accepted = bridge_trials.accepted(root, name, seed, ident)
    path = BASE.parent / "expand" / "times" / name / str(seed)
    forecast = Path(root) / path
    verify(
        Path(p["path"]).resolve() == forecast.resolve()
        and Path(p["fit"]).resolve() == fit.resolve()
        and p["checkpoint"] == ck
        and sha(forecast / "run.json") == p["report"]
        and read_json(forecast / "complete.json") == dict(run=p["report"]),
        "B15b exact accepted checkpoint and sealed long prediction",
    )
    chosen = {k: [r for r in rows if r["kind"] == name and int(r["seed"]) == seed] for k, rows in tables.items()}
    return chosen, dict(
        path=str(folder.resolve()),
        report=ANNUAL_SHA,
        receipt=sha(folder / "complete.json"),
        forecast=str(forecast.resolve()),
        forecast_report=p["report"],
        fit=ck,
        fit_path=str(fit.resolve()),
        acceptance=accepted,
        references=record["references"],
        roster=record["roster"],
        training_windows=meta["contract"]["years"],
        tables=record["tables"],
        time_report=str(time_folder.resolve()),
        time_sha=record["report"],
        time_sites=time["tables"]["sites"],
    )


def load_model(root, name, seed, ident, frozen):
    if name in OLD:
        return old_summary(root, name, seed, ident, frozen)
    return transfer.load_summary(root, name, seed, ident, REFERENCE)


def number(value):
    if value in ("", None):
        return None
    result = float(value)
    verify(np.isfinite(result), "finite transfer metric")
    return result


def same(a, b):
    if a is None or b is None:
        return a is b
    return bool(np.isclose(a, b, rtol=1e-12, atol=1e-12))


def series(rows, suffix):
    values = [[number(row[f"{var}_{suffix}"]) for var in OBS] for row in rows]
    if all(value is None for row in values for value in row):
        return None
    verify(all(value is not None for row in values for value in row), "partial annual carbon series")
    return np.asarray(values, dtype=np.float64)


def validated_tables(tables, proof, name, seed):
    """Check annual sources and independently reproduce all recorded period summaries."""
    from . import bridge_annual as annual

    roster, windows = proof["roster"], proof["training_windows"]
    expected = set(product(BACKENDS, roster))
    verify(set(tables) == set(TABLES) and proof["references"]["expand_reference"] == REFERENCE, "transfer table scope")
    attempts = index(tables["ATTEMPTS"], lambda r: (r["backend"], r["site"]), expected)
    trajectory = index(
        tables["TRAJECTORIES"],
        lambda r: (r["backend"], r["site"], int(r["year"])),
        set(product(BACKENDS, roster, annual.YEARS)),
    )
    periods = index(
        tables["SITE_PERIODS"],
        lambda r: (r["backend"], r["site"], r["window"], r["variable"]),
        set(product(BACKENDS, roster, annual.WINDOWS, OBS)),
    )
    sites = {}
    for (backend, site), attempt in attempts.items():
        spec = roster[site]
        cohort = "transfer4" if spec["rank"] <= 4 else "new12"
        verify(
            attempt["teacher_status"] == spec["teacher_status"]
            and attempt["physical_verified"] == str(spec["physical_verified"])
            and int(attempt["training_years"]) == windows[site]
            and attempt["fit"] == proof["fit"]["report"]
            and attempt["weights"] == proof["fit"]["weights"]
            and attempt["forecast_report"] == proof["forecast_report"]
            and (attempt["status"] == "ok" or bool(attempt["reason"])),
            "transfer attempt and training exposure identity",
        )
        detail = [trajectory[backend, site, y] for y in annual.YEARS]
        period_rows = [periods[backend, site, w, var] for w in annual.WINDOWS for var in OBS]
        verify(
            all(
                r["kind"] == name
                and int(r["seed"]) == seed
                and int(r["rank"]) == spec["rank"]
                and r["group"] == spec["group"]
                and r["cohort"] == cohort
                and r["status"] == attempt["status"]
                for r in (attempt, *detail, *period_rows)
            )
            and all(int(r["year_end_clock"]) == int(annual.CLOCKS[(i + 1) * 365 - 1]) for i, r in enumerate(detail)),
            "transfer annual identities and clocks",
        )
        ref, pred, error = (series(detail, suffix) for suffix in ("physical", "predicted", "error"))
        ok = attempt["status"] == "ok"
        params = tuple(number(attempt[p]) for p in PARAMS)
        verify(
            ok == (pred is not None) == (error is not None) and (not ok or ref is not None), "annual forecast status"
        )
        if ref is not None:
            verify(all(v is not None for v in params) and bool(attempt["physical_sha"]), "annual physical identity")
        if ok:
            np.testing.assert_allclose(pred - ref, error, atol=1e-12, rtol=1e-12)
        scores = {}
        for window, (lo, hi) in annual.WINDOWS.items():
            values = (
                annual.period_errors(ref, pred, window)
                if ref is not None
                else {m: [None] * len(OBS) for m in annual.METRICS}
            )
            for j, variable in enumerate(OBS):
                p = periods[backend, site, window, variable]
                verify(
                    p["unit"] == annual.UNITS[variable]
                    and int(p["first_year"]) == lo
                    and int(p["last_year"]) == hi
                    and int(p["years"]) == hi - lo + 1
                    and all(same(number(p[k]), v[j]) for k, v in values.items())
                    and same(number(p["abs_bias"]), None if not ok else abs(values["bias"][j]))
                    and same(number(p["abs_end_error"]), None if not ok else abs(values["end_error"][j])),
                    "recomputed annual window scores",
                )
                if window == MAIN_WINDOW:
                    scores.update(
                        {(variable, m): number(p[m]) for m in ("mae", "bias", "end_error") if (variable, m) in METRICS}
                    )
        if ok:
            components = [number(attempt[var]) for var in OBS]
            t = number(attempt["T"])
            verify(
                t is not None and all(v is not None and v >= 0 for v in components) and same(t, fmean(components)),
                "original six-carbon T",
            )
            for stock in STOCKS:
                signed = scores[stock, "end_error"]
                verify(
                    same(number(attempt[f"{stock}_error"]), signed)
                    and same(number(attempt[f"{stock}_abs_error"]), abs(signed)),
                    "original terminal stock score",
                )
        else:
            t = None
        scores["T", "score"] = t
        sites[backend, site] = dict(
            attempt=attempt,
            scores=scores,
            physical=ref,
            modeled=pred,
            params=params,
            training_years=int(attempt["training_years"]),
        )
    return sites


def groups(roster):
    result = {
        "new12": [s for s, spec in roster.items() if spec["rank"] > 4],
        "transfer4": [s for s, spec in roster.items() if spec["rank"] <= 4],
    }
    verify(
        len(result["new12"]) == 12
        and len(result["transfer4"]) == 4
        and sorted(spec["rank"] for spec in roster.values()) == list(range(1, 17)),
        "frozen twelve and four site groups",
    )
    return result


def matched_inputs(data, proofs, models):
    """Match the immutable physical target and actual exposure across all four runs."""
    verify(set(data) == set(proofs) == set(product(models, SEEDS)), "four paired trial inputs")
    root = proofs[models[0], SEEDS[0]]
    roster = root["roster"]
    member_groups = groups(roster)
    canonical = {}
    for (label, seed), sites in data.items():
        proof = proofs[label, seed]
        verify(
            proof["roster"] == roster
            and proof["references"] == root["references"]
            and set(sites) == set(product(BACKENDS, roster)),
            "paired model roster and physical reference release",
        )
        for (backend, site), item in sites.items():
            years = item["training_years"]
            verify(
                years == proofs[label, SEEDS[0]]["training_windows"][site] == proof["training_windows"][site]
                and (years == 6 if site in member_groups["transfer4"] else years in (6, 24)),
                "unchanged per-model station training exposure",
            )
            if item["physical"] is not None:
                signature = (item["attempt"]["physical_sha"], item["params"])
                if site in canonical:
                    ref, identity = canonical[site]
                    verify(
                        identity == signature and np.array_equal(ref, item["physical"]),
                        "paired original parameters, physical digest or annual truth changed",
                    )
                else:
                    canonical[site] = item["physical"], signature
    return roster


def mean(values):
    return fmean(values) if values else None


def seed_groups():
    return [("seed", (seed,)) for seed in SEEDS] + [("two_seed_site_mean", SEEDS)]


def site_metric(data, label, seeds, backend, site, metric):
    items = [data[label, s][backend, site] for s in seeds]
    available = [item["scores"][metric] for item in items if item["scores"][metric] is not None]
    complete = len(available) == len(seeds)
    return dict(
        value=mean(available) if complete else None,
        magnitude=mean([abs(v) for v in available]) if complete else None,
        count=len(available),
        status=",".join(item["attempt"]["status"] for item in items),
        training_years=items[0]["training_years"],
    )


def summarize(rows):
    paired = [r for r in rows if r["paired"]]
    before = mean([r["baseline_magnitude"] for r in paired])
    after = mean([r["candidate_magnitude"] for r in paired])
    return dict(
        n_paired=len(paired),
        baseline=mean([r["baseline"] for r in paired]),
        candidate=mean([r["candidate"] for r in paired]),
        delta=mean([r["delta"] for r in paired]),
        baseline_magnitude=before,
        candidate_magnitude=after,
        magnitude_delta=mean([r["magnitude_delta"] for r in paired]),
        reduction_pct=None if not before else 100 * (before - after) / before,
        **{k: sum(r["result"] == k for r in paired) for k in ("improved", "worse", "tied")},
    )


def paired_rows(data, roster, candidate, baseline):
    pairs, stations, loo = [], [], []
    for (cohort, members), backend, (aggregation, seeds), metric in product(
        groups(roster).items(), BACKENDS, seed_groups(), METRICS
    ):
        variable, measure = metric
        common = dict(
            candidate_model=candidate,
            baseline_model=baseline,
            cohort=cohort,
            backend=backend,
            aggregation=aggregation,
            seed=seeds[0] if len(seeds) == 1 else None,
            window=MAIN_WINDOW,
            variable=variable,
            metric=measure,
            unit="dimensionless"
            if variable == "T"
            else ("Mg dry matter ha-1" if variable in STOCKS else "g C m-2 yr-1"),
        )
        rows = []
        for site in members:
            old, new = (site_metric(data, name, seeds, backend, site, metric) for name in (baseline, candidate))
            paired = old["value"] is not None and new["value"] is not None
            change = new["magnitude"] - old["magnitude"] if paired else None
            rows.append(
                dict(
                    **common,
                    site=site,
                    rank=roster[site]["rank"],
                    group=roster[site]["group"],
                    paired=paired,
                    **{
                        f"{prefix}_{k}": item[k]
                        for prefix, item in (("baseline", old), ("candidate", new))
                        for k in ("count", "status", "training_years")
                    },
                    baseline=old["value"],
                    candidate=new["value"],
                    baseline_magnitude=old["magnitude"],
                    candidate_magnitude=new["magnitude"],
                    delta=new["value"] - old["value"] if paired else None,
                    magnitude_delta=change,
                    result=None if not paired else "improved" if change < 0 else "worse" if change > 0 else "tied",
                )
            )
        original = summarize(rows)
        available = {label: [r for r in rows if r[label] is not None] for label in ("baseline", "candidate")}
        pairs.append(
            dict(
                **common,
                expected=len(members),
                n_baseline=len(available["baseline"]),
                n_candidate=len(available["candidate"]),
                common_sites=",".join(r["site"] for r in rows if r["paired"]),
                missing_baseline=",".join(r["site"] for r in rows if r["baseline"] is None),
                missing_candidate=",".join(r["site"] for r in rows if r["candidate"] is None),
                **{f"{label}_available_mean": mean([r[label] for r in values]) for label, values in available.items()},
                **{
                    f"{label}_available_magnitude": mean([r[f"{label}_magnitude"] for r in values])
                    for label, values in available.items()
                },
                **original,
            )
        )
        stations.extend(rows)
        for excluded in rows:
            left = summarize([r for r in rows if r["site"] != excluded["site"]])
            old, new = original["magnitude_delta"], left["magnitude_delta"]
            loo.append(
                dict(
                    **common,
                    excluded=excluded["site"],
                    expected=len(members),
                    removed_paired=excluded["paired"],
                    original_n_paired=original["n_paired"],
                    original_magnitude_delta=old,
                    **left,
                    change_from_original=None if old is None or new is None else new - old,
                    sign_change=None if old is None or new is None else bool(np.sign(old) != np.sign(new)),
                )
            )
    return pairs, stations, loo


def gates(pairs, candidate, baseline):
    """The registered complete-site biomass criterion, separately by seed and entry."""
    lookup = {
        (r["cohort"], r["backend"], r["seed"], r["variable"], r["metric"]): r
        for r in pairs
        if r["aggregation"] == "seed"
    }
    rows, decisions = [], []
    for cohort, backend, seed in product(("new12", "transfer4"), BACKENDS, SEEDS):
        expected, needed = (12, 7) if cohort == "new12" else (4, 3)
        fields, complete, passed = {}, [], []
        for stock in STOCKS:
            mae, end = (lookup[cohort, backend, seed, stock, m] for m in ("mae", "end_error"))
            verify(
                mae["expected"] == end["expected"] == expected and mae["n_paired"] == end["n_paired"],
                "biomass gate denominator",
            )
            complete.append(mae["n_paired"] == expected)
            lower = mae["magnitude_delta"] is not None and mae["magnitude_delta"] < 0
            majority = mae["improved"] >= needed
            terminal = end["magnitude_delta"] is not None and end["magnitude_delta"] <= 0
            passed.extend((lower, majority, terminal))
            fields.update(
                {
                    f"{stock}_n_paired": mae["n_paired"],
                    f"{stock}_mae_before": mae["baseline_magnitude"],
                    f"{stock}_mae_after": mae["candidate_magnitude"],
                    f"{stock}_mae_improved": mae["improved"],
                    f"{stock}_mae_lower": lower,
                    f"{stock}_mae_majority": majority,
                    f"{stock}_end_abs_before": end["baseline_magnitude"],
                    f"{stock}_end_abs_after": end["candidate_magnitude"],
                    f"{stock}_end_abs_nonincrease": terminal,
                }
            )
        full = all(complete)
        eligible = full and all(passed)
        rows.append(
            dict(
                candidate_model=candidate,
                baseline_model=baseline,
                cohort=cohort,
                backend=backend,
                seed=seed,
                expected=expected,
                required_improved=needed,
                complete=full,
                **fields,
                passed=eligible,
            )
        )
    for cohort in ("new12", "transfer4"):
        data = [r for r in rows if r["cohort"] == cohort]
        strict, signed = (all(r["passed"] for r in data if r["backend"] == b) for b in BACKENDS)
        complete = all(r["complete"] for r in data)
        decisions.append(
            dict(
                candidate_model=candidate,
                baseline_model=baseline,
                cohort=cohort,
                strict_complete_both_seeds=all(r["complete"] for r in data if r["backend"] == "strict"),
                signed_complete_both_seeds=all(r["complete"] for r in data if r["backend"] == "signed"),
                strict_both_seeds=strict,
                signed_both_seeds=signed,
                stable_biomass_improvement=strict and signed,
                status="incomplete" if not complete else "stable_improvement" if strict and signed else "unfavorable",
            )
        )
    return rows, decisions


def annual_curves(data, roster, candidate, baseline):
    from . import bridge_annual as annual

    rows = []
    for (cohort, members), backend, (aggregation, seeds) in product(groups(roster).items(), BACKENDS, seed_groups()):
        matched = [
            s
            for s in members
            if all(
                data[m, seed][backend, s]["modeled"] is not None for m, seed in product((baseline, candidate), seeds)
            )
        ]
        for i, year in enumerate(annual.YEARS):
            values = {}
            for j, variable in enumerate(OBS):
                ref = mean([float(data[baseline, seeds[0]][backend, s]["physical"][i, j]) for s in matched])
                values[f"{variable}_physical"] = ref
                for label, model in (("baseline", baseline), ("candidate", candidate)):
                    pred = mean(
                        [
                            fmean(float(data[model, seed][backend, s]["modeled"][i, j]) for seed in seeds)
                            for s in matched
                        ]
                    )
                    values[f"{variable}_{label}"] = pred
                    values[f"{variable}_{label}_error"] = None if pred is None else pred - ref
            rows.append(
                dict(
                    candidate_model=candidate,
                    baseline_model=baseline,
                    cohort=cohort,
                    backend=backend,
                    aggregation=aggregation,
                    seed=seeds[0] if len(seeds) == 1 else None,
                    year=year,
                    expected=len(members),
                    n_paired=len(matched),
                    common_sites=",".join(matched),
                    missing=",".join(s for s in members if s not in matched),
                    **values,
                )
            )
    return rows


def comparison_tables(raw, proofs, candidate, baseline):
    models = (baseline, candidate)
    data = {key: validated_tables(table, proofs[key], *key) for key, table in raw.items()}
    roster = matched_inputs(data, proofs, models)
    pairs, sites, loo = paired_rows(data, roster, candidate, baseline)
    gate_rows, decisions = gates(pairs, candidate, baseline)
    outputs = {k: [r for table in raw.values() for r in table[k]] for k in TABLES}
    outputs.update(
        PAIRS=pairs,
        PAIR_SITES=sites,
        LOO=loo,
        GATES=gate_rows,
        DECISIONS=decisions,
        ANNUAL_MEANS=annual_curves(data, roster, candidate, baseline),
    )
    return outputs, roster


def collect(root, name, baseline, ident):
    models = (baseline, name)
    frozen = old_tables(root, ident) if set(models) & set(OLD) else None
    tables, proofs = {}, {}
    for model, seed in product(models, SEEDS):
        tables[model, seed], proofs[model, seed] = load_model(root, model, seed, ident, frozen)
    return tables, proofs


def check_evidence(proofs):
    for item in proofs.values():
        folder = Path(item["path"])
        verify(
            sha(folder / "run.json") == item["report"] and sha(folder / "complete.json") == item["receipt"],
            "changed source readback receipt",
        )
        verify(
            sha(Path(item["forecast"]) / "run.json") == item["forecast_report"]
            and sha(Path(item["fit_path"]) / "run.json") == item["fit"]["report"],
            "changed forecast or fit receipt",
        )
        if "time_report" in item:
            verify(sha(Path(item["time_report"]) / "run.json") == item["time_sha"], "changed B15b time report")


def run(args):
    from . import bridge_expand_time_report as review
    from . import bridge_expand_times as trial
    from . import bridge_trials
    from .confirm_inputs import worktree_identity

    wall, cpu = perf_counter(), process_time()
    verify(
        args.root.resolve() == trial.ROOT.resolve()
        and args.output.resolve() == output_path(args.root, args.name, args.baseline).resolve()
        and not args.output.exists()
        and sha(PLAN) == bridge_trials.TRANSFER_SHA == PROTOCOL
        and bridge_trials.EXPANSION == REFERENCE
        and bridge_trials.BASE == BASE,
        "registered transfer contrast output",
    )
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in trial.ENV.items()), "one CPU")
    source = source_ids()
    raw, proofs = collect(args.root, args.name, args.baseline, ident)
    rows, roster = comparison_tables(raw, proofs, args.name, args.baseline)
    check_evidence(proofs)
    verify(source == source_ids() and sha(PLAN) == PROTOCOL, "changed transfer comparison source")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: review.table(args.output / f"BRIDGE_TRIAL_COMPARE_{k}.tsv", v) for k, v in rows.items()}
    memory = proc.memory_info()
    record = dict(
        **identity(args),
        format=1,
        status="complete",
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=PROTOCOL,
        candidate=args.name,
        baseline=args.baseline,
        main_window=MAIN_WINDOW,
        reference=REFERENCE,
        roster=roster,
        inputs={f"{name}/{seed}": p for (name, seed), p in proofs.items()},
        decisions=rows["DECISIONS"],
        tables=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(record["decisions"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
