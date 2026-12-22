"""Annual readback of the B15b sixteen planned extra training-region sites."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--reference-sha")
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

from . import bridge_annual as annual
from . import bridge_expand_time_report as review
from . import bridge_expand_times as trial
from .compact_audit import check_file, read_json, sha
from .compact_run import PARAMS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .expand_teacher import load_sealed
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close
from .weak_directions import complete_report

STUDY = trial.study
BASE = STUDY.STUDY / "annual"
KINDS, SEEDS, BACKENDS = trial.KINDS, trial.SEEDS, annual.BACKENDS
OBS, YEARS, WINDOWS, METRICS = annual.OBS, annual.YEARS, annual.WINDOWS, annual.METRICS


def source_ids():
    return review.source_ids() | scripts(("bridge_annual", "bridge_expand_annual"))


def nominal_cohort(spec):
    return "transfer4" if spec["rank"] <= 4 else "new12"


def cohorts(roster):
    groups = {
        name: [site for site, spec in roster.items() if nominal_cohort(spec) == name] for name in ("transfer4", "new12")
    }
    verify(len(groups["transfer4"]) == 4 and len(groups["new12"]) == 12, "B15b original extra-site slots")
    for name in ("added", "other_control", "unavailable"):
        sites = [site for site in groups["new12"] if roster[site]["group"] == name]
        if sites and sites != groups["new12"]:
            groups[name] = sites
    return groups


def releases(root, report):
    """Bind only the existing selection and terminal reference manifests."""
    old = root / trial.original.BRIDGE / "reference"
    new = root / STUDY.OUTPUT
    previous, previous_sha = load_sealed(old, "selection")
    transfer, transfer_sha = load_sealed(old, "reference")
    plan, selection_sha = load_sealed(new, "selection")
    additions, additions_sha = load_sealed(new, "expand-reference")
    seals = dict(
        b1_selection=previous_sha,
        b1_reference=transfer_sha,
        expand_selection=selection_sha,
        expand_reference=additions_sha,
    )
    verify(
        seals == report["references"]
        and previous_sha == STUDY.REFERENCE
        and transfer["selection"] == previous_sha
        and additions["selection"] == selection_sha
        and plan["protocol"] == STUDY.PROTOCOL
        and plan["reference"] == previous_sha
        and plan["transfer"] == previous["order"]
        and transfer["denominator"] == 4
        and additions["denominator"] == 12,
        "B15b frozen B1 and expansion releases",
    )
    roster = trial.cohort(plan, transfer["rows"], additions["rows"])
    verify(roster == report["roster"], "B15b exact planned and admitted cohorts")
    return roster, {r["site"]: (old, r) for r in transfer["rows"]} | {r["site"]: (new, r) for r in additions["rows"]}


def report_index(folder, report, roster):
    """Keep sealed independent status authoritative, including failed raw forecasts."""
    meta = report["tables"]["sites"]
    path = check_file(folder / "BRIDGE_EXPAND_TIMES_SITES.tsv", meta["sha"])
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    index = {(r["kind"], int(r["seed"]), r["backend"], r["site"]): r for r in rows}
    verify(
        len(rows) == len(index) == meta["rows"] and set(index) == set(product(KINDS, SEEDS, BACKENDS, roster)),
        "B15b complete sealed extra-site attempt grid",
    )
    runs = {(r["kind"], r["seed"]): r for r in report["runs"]}
    verify(len(report["runs"]) == len(runs) == 4 and set(runs) == set(product(KINDS, SEEDS)), "B15b run grid")
    for (kind, seed, backend, site), row in index.items():
        spec, run = roster[site], runs[kind, seed]
        verify(
            all(row[k] == str(spec[k]) for k in ("rank", "group", "teacher_status", "physical_verified", "row_sha"))
            and row["run"] == run["report"]
            and row["fit"] == run["fit"]
            and row["weights"] == run["weights"],
            "B15b sealed status and site identity",
        )
    for (kind, seed), run in runs.items():
        for backend in BACKENDS:
            verify(
                sum(index[kind, seed, backend, s]["status"] == "ok" for s in roster)
                == run[f"{backend}_ok_after_readback"],
                "B15b sealed independent readback count",
            )
    return index, runs


def physical_reference(site, spec, release):
    """One original control archive per physically verified site, no weather or training labels."""
    folder, row = release
    transfer = spec["group"] == "transfer"
    if not spec["physical_verified"]:
        physical = (
            dict(
                receipt=row["receipt_sha256"],
                status=row["status"],
                report={k: v for k, v in row.items() if k != "receipt_sha256"},
            )
            if transfer
            else dict(status=row["status"], reason=row.get("reason"), row_sha=spec["row_sha"])
        )
        return None, None, physical, None
    relative = row["input"] if transfer else row["physical_attempt"]
    path = trial.attempt_path(folder, site, {"physical_attempt": relative})
    checks, physical_sha = load_sealed(path, "physical")
    verify(checks == row["checks"], "B15b physical release changed")
    control, case = checks["control"], checks["case"]
    if transfer:
        physical = dict(receipt=row["receipt_sha256"], status=row["status"], input=str(path), checks=checks)
    else:
        verify(
            physical_sha == row["physical_receipt"]
            and case["case"] == row["physical_case"]
            and control == row["control"],
            "B15a separately sealed physical control",
        )
        physical = dict(
            status=row["status"],
            physical=True,
            row_sha=spec["row_sha"],
            attempt=str(path),
            physical_receipt=physical_sha,
            case=case["case"],
            control=control,
        )
    meta = read_json(path / "cases" / site / "case.json", case["case"])
    source = read_json(path / "control" / site / "run.json", control["receipt"])
    params = meta["bundle"]["start"]["parameter_readback"]
    verify(
        case["pass_all"]
        and control["pass_all"]
        and meta["bundle"]["physics"] == trial.long.long_panel.PHYSICS
        and meta["bundle"]["start"]["initial_clock"] == trial.long.CLOCK
        and len(params) == 4
        and np.isfinite(params).all()
        and source["origin"]["case"] == case["case"]
        and source["contract"]["case"] == case["case"]
        and source["origin"]["mode"] == source["contract"]["mode"] == "control"
        and source["contract"]["parameters"] == dict(zip(PARAMS, params, strict=True))
        and source["multipliers"] == [1.0] * 4
        and source["days"] == trial.long.DAYS
        and source["initial_clock"] == trial.long.CLOCK
        and source["last_clock"] == control["last_clock"] == trial.long.END_CLOCK
        and source["daily"] == control["daily"],
        "B15b unchanged original parameter truth",
    )
    fields = annual.selected_npz(path / "control" / site / "daily.npz", control["daily"], annual.DAILY)
    return annual.checked_observations(fields), params, physical, control["daily"]


def model_receipt(root, kind, seed, ident, report, roster, run, historical):
    folder = trial.forecast_path(root, kind, seed)
    record, digest = complete_report(folder)
    ck = record["fit"]
    fit = (
        annual.original.historical_path(root, "fit", seed)
        if kind == "historical"
        else root / STUDY.STUDY / "fit" / str(seed)
    )
    meta = annual.fit_receipt(fit, ck)
    trial.validate_windows(meta, kind, seed, roster)
    verify(
        digest == run["report"]
        and ck["report"] == run["fit"]
        and ck["weights"] == run["weights"]
        and read_json(folder / "complete.json") == dict(run=digest)
        and record["status"] == "complete"
        and record["format"] == 1
        and record["kind"] == kind
        and record["seed"] == seed
        and record["physics"] == trial.long.long_panel.PHYSICS
        and record["precision"] == "float64"
        and record["backend"] == "cpu"
        and record["environment"] == trial.ENV
        and record["runtime"] == meta["runtime"] == ident
        and record["source"] == trial.source_ids(kind)
        and record["protocol"] == STUDY.PROTOCOL
        and record["references"] == report["references"]
        and record["roster"] == roster
        and tuple(record["sites"]) == tuple(roster)
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and record["training_windows"] == meta["contract"]["years"]
        and record["controls_passed"] == run["control_recorded"],
        "B15b exact time-report prediction and weight proof",
    )
    if kind == "historical":
        fixed = annual.original.CONTROL[seed]
        verify(ck["report"] == fixed["fit"] and ck["weights"] == fixed["weights"], "frozen B15b historical M48")
    else:
        verify(
            run["controls_passed"] is None
            and record["zero_control"] is None
            and meta["contract"]["expansion"] == report["references"]["expand_reference"]
            and all(meta[k] == historical[k] for k in ("roster", "starting", "initial", "rate", "batch", "epochs")),
            "B15b expanded model matched historical initialization",
        )
    return (
        folder,
        record,
        meta,
        dict(
            kind=kind,
            seed=seed,
            path=str(folder.resolve()),
            report=digest,
            fit=str(fit.resolve()),
            checkpoint=ck,
            controls_passed=run["controls_passed"],
        ),
    )


def check_score(row, saved, periods, predicted):
    future = periods["future24"]
    values = dict(T=future["T"], **future["components"])
    for stock in ("AGB", "BGB"):
        error = future["stock_end_error"][stock]
        values.update(
            {
                f"{stock}_error": error,
                f"{stock}_abs_error": abs(error),
                f"{stock}_physical_end": future["physical"][stock],
                f"{stock}_predicted_end": future["predicted"][stock],
            }
        )
    verify(
        row["daily"] == saved["daily"]
        and row["final"] == saved["final"]
        and row["attempt"] == saved["attempt_receipt"]
        and int(row["last_clock"]) == trial.long.END_CLOCK
        and int(row["negative_days"]) == int(np.sum(predicted[:, 0] < 0))
        and all(close(float(row[k]), v) for k, v in values.items()),
        "B15b original independent score and archive digest",
    )


def site_readback(folder, entry, rows, ref, params, physical, source_sha):
    if "physical" in entry:
        verify(close(entry["physical"], physical), "B15b forecast reference metadata")
    checked = any(
        r["status"] == "ok" or (r["status"] == "failed" and r["readback"] == "verified") for r in rows.values()
    )
    if checked:
        verify(
            ref is not None and entry["parameters"] == params and entry["status"] in ("ok", "model_failed"),
            "B15b verified site",
        )
        data = annual.selected_npz(folder / "reference.npz", entry["reference"], annual.DAILY)
        verify(
            np.array_equal(annual.checked_observations(data), ref), "B15b forecast reference equals original control"
        )
    out = {}
    for backend, row in rows.items():
        saved = entry.get("backends", {}).get(backend, {})
        verify(row["raw_status"] == saved.get("status", entry["status"]), "B15b original raw failure status")
        predicted = periods = None
        if row["status"] == "ok" or (row["status"] == "failed" and row["readback"] == "verified"):
            predicted, periods = annual.prediction(folder / backend, saved, backend, ref)
            verify(
                saved["status"] == row["status"] and (predicted is not None) == (row["status"] == "ok"),
                "B15b independently admitted prediction",
            )
            verify(
                row["attempt"] == saved["attempt_receipt"] and row["reason"] == saved.get("reason", ""),
                "B15b attempt status and reason",
            )
            if predicted is not None:
                check_score(row, saved, periods, predicted)
        else:
            verify(row["status"] != "ok" and row["reason"], "B15b sealed forecast failure")
        out[backend] = dict(
            status=row["status"],
            raw_status=row["raw_status"],
            readback=row["readback"],
            reason=row["reason"],
            physical=annual.annual_values(ref) if ref is not None else None,
            modeled=annual.annual_values(predicted) if predicted is not None else None,
            physical_sha=source_sha,
            reference_sha=entry.get("reference"),
            daily_sha=saved.get("daily"),
            final_sha=saved.get("final"),
            attempt_sha=saved.get("attempt_receipt"),
            fit=row["fit"],
            weights=row["weights"],
            training_years=int(row["training_years"]),
            parameters=params,
        )
    return out


def collect(root, ident, report, roster, releases_by_site, rows, runs):
    refs = {s: physical_reference(s, spec, releases_by_site[s]) for s, spec in roster.items()}
    results, proofs = {}, []
    for seed in SEEDS:
        historical = None
        for kind in KINDS:
            folder, record, meta, proof = model_receipt(
                root, kind, seed, ident, report, roster, runs[kind, seed], historical
            )
            if kind == "historical":
                historical = meta
            proofs.append(proof)
            for site in roster:
                selected = {b: rows[kind, seed, b, site] for b in BACKENDS}
                verify(
                    all(int(r["training_years"]) == record["training_windows"][site] for r in selected.values()),
                    "B15b time-report training windows changed",
                )
                for backend, item in site_readback(folder / site, record["sites"][site], selected, *refs[site]).items():
                    results[kind, seed, backend, site] = item
            print(kind, seed, "annual", flush=True)
    return results, proofs


def site_tables(results, roster):
    years, periods, attempts = [], {}, []
    for key, item in results.items():
        kind, seed, backend, site = key
        spec = roster[site]
        physical, modeled = item["physical"], item["modeled"]
        verify(
            (item["status"] == "ok") == (modeled is not None) and (modeled is None or physical is not None),
            "B15b annual availability",
        )
        common = dict(
            kind=kind,
            seed=seed,
            backend=backend,
            site=site,
            cohort=nominal_cohort(spec),
            group=spec["group"],
            rank=spec["rank"],
            status=item["status"],
        )
        attempts.append(
            dict(
                **common,
                teacher_status=spec["teacher_status"],
                physical_verified=spec["physical_verified"],
                **{k: v for k, v in item.items() if k not in ("status", "physical", "modeled", "parameters")},
                **dict(zip(PARAMS, item["parameters"] if item["parameters"] is not None else [None] * 4, strict=True)),
            )
        )
        for i, year in enumerate(YEARS):
            values = {}
            for j, variable in enumerate(OBS):
                ref = None if physical is None else float(physical[i, j])
                pred = None if modeled is None else float(modeled[i, j])
                values.update(
                    {
                        f"{variable}_physical": ref,
                        f"{variable}_predicted": pred,
                        f"{variable}_error": None if pred is None else pred - ref,
                    }
                )
            years.append(dict(**common, year=year, year_end_clock=int(annual.CLOCKS[(i + 1) * 365 - 1]), **values))
        for window, (lo, hi) in WINDOWS.items():
            stats = (
                annual.period_errors(physical, modeled, window)
                if physical is not None
                else {k: [None] * len(OBS) for k in METRICS}
            )
            for j, variable in enumerate(OBS):
                values = {k: None if v[j] is None else float(v[j]) for k, v in stats.items()}
                periods[*key, window, variable] = dict(
                    **common,
                    window=window,
                    first_year=lo,
                    last_year=hi,
                    years=hi - lo + 1,
                    variable=variable,
                    unit=annual.UNITS[variable],
                    **values,
                    abs_bias=None if values["bias"] is None else abs(values["bias"]),
                    abs_end_error=None if values["end_error"] is None else abs(values["end_error"]),
                )
    return years, periods, attempts


def per_site_mean(intervals, kind, seeds, backend, site, window, variable, metric):
    data = [intervals[kind, seed, backend, site, window, variable][metric] for seed in seeds]
    valid = [v for v in data if v is not None]
    if len(valid) != len(seeds):
        return None, None, len(valid)
    return annual.mean(valid), annual.mean([abs(v) for v in valid]), len(valid)


def seed_groups():
    return [("seed", (seed,)) for seed in SEEDS] + [("two_seed_site_mean", SEEDS)]


def compare(intervals, groups):
    """Only compare a site if all required seeds exist for that pair."""
    pairs, pair_sites, model_means = [], [], []
    for (cohort, members), backend, (aggregation, seeds), window, variable, metric in product(
        groups.items(), BACKENDS, seed_groups(), WINDOWS, OBS, METRICS
    ):
        common = dict(
            cohort=cohort,
            backend=backend,
            aggregation=aggregation,
            seed=seeds[0] if len(seeds) == 1 else None,
            window=window,
            variable=variable,
            unit=annual.UNITS[variable],
            metric=metric,
        )
        values = {
            m: {s: per_site_mean(intervals, m, seeds, backend, s, window, variable, metric) for s in members}
            for m in KINDS
        }
        available = {m: {s for s, (value, _, _) in data.items() if value is not None} for m, data in values.items()}
        paired = [s for s in members if s in available["historical"] and s in available["expand"]]
        for kind in KINDS:
            eligible = [values[kind][s] for s in members if s in available[kind]]
            model_means.append(
                dict(
                    **common,
                    kind=kind,
                    expected=len(members),
                    n=len(eligible),
                    missing=",".join(s for s in members if s not in available[kind]),
                    mean=annual.mean([v[0] for v in eligible]),
                    mean_magnitude=annual.mean([v[1] for v in eligible]),
                )
            )
        rows = []
        for site in members:
            a, abs_a, count_a = values["historical"][site]
            b, abs_b, count_b = values["expand"][site]
            both = site in paired
            delta = abs_b - abs_a if both else None
            item = dict(
                **common,
                site=site,
                historical_seeds=count_a,
                expand_seeds=count_b,
                paired=both,
                historical=a,
                expand=b,
                historical_magnitude=abs_a,
                expand_magnitude=abs_b,
                delta=b - a if both else None,
                magnitude_delta=delta,
                result=None if not both else "improved" if delta < 0 else "worse" if delta > 0 else "tied",
            )
            pair_sites.append(item)
            if both:
                rows.append(item)
        before, after = (annual.mean([r[f"{kind}_magnitude"] for r in rows]) for kind in KINDS)
        pairs.append(
            dict(
                **common,
                expected=len(members),
                n_historical=len(available["historical"]),
                n_expand=len(available["expand"]),
                n_paired=len(paired),
                common_sites=",".join(paired),
                missing_historical=",".join(s for s in members if s not in available["historical"]),
                missing_expand=",".join(s for s in members if s not in available["expand"]),
                historical=annual.mean([r["historical"] for r in rows]),
                expand=annual.mean([r["expand"] for r in rows]),
                delta=annual.mean([r["delta"] for r in rows]),
                historical_magnitude=before,
                expand_magnitude=after,
                magnitude_delta=annual.mean([r["magnitude_delta"] for r in rows]),
                reduction_pct=None if not before else 100 * (before - after) / before,
                **{k: sum(r["result"] == k for r in rows) for k in ("improved", "worse", "tied")},
            )
        )
    return model_means, pairs, pair_sites


def curves(results, groups):
    """Annual cohort means on the same completed sites and required seed set for both models."""
    rows = []
    for (cohort, members), backend, (aggregation, seeds) in product(groups.items(), BACKENDS, seed_groups()):
        matched = [
            site
            for site in members
            if all(results[kind, seed, backend, site]["modeled"] is not None for kind, seed in product(KINDS, seeds))
        ]
        for i, year in enumerate(YEARS):
            quantities = {}
            for j, variable in enumerate(OBS):
                ref = annual.mean(
                    [float(results["historical", seeds[0], backend, s]["physical"][i, j]) for s in matched]
                )
                quantities[f"{variable}_physical"] = ref
                for kind in KINDS:
                    pred = annual.mean(
                        [
                            annual.mean([float(results[kind, seed, backend, s]["modeled"][i, j]) for seed in seeds])
                            for s in matched
                        ]
                    )
                    quantities[f"{variable}_{kind}"] = pred
                    quantities[f"{variable}_{kind}_error"] = None if pred is None else pred - ref
            rows.append(
                dict(
                    cohort=cohort,
                    backend=backend,
                    aggregation=aggregation,
                    seed=seeds[0] if len(seeds) == 1 else None,
                    year=year,
                    expected=len(members),
                    n_paired=len(matched),
                    common_sites=",".join(matched),
                    missing=",".join(s for s in members if s not in matched),
                    **quantities,
                )
            )
    return rows


def tables(results, roster):
    verify(set(results) == set(product(KINDS, SEEDS, BACKENDS, roster)), "B15b complete extra annual grid")
    groups = cohorts(roster)
    years, intervals, attempts = site_tables(results, roster)
    means, pairs, pair_sites = compare(intervals, groups)
    return dict(
        TRAJECTORIES=years,
        SITE_PERIODS=list(intervals.values()),
        PERIOD_MEANS=means,
        PAIRS=pairs,
        PAIR_SITES=pair_sites,
        ANNUAL_MEANS=curves(results, groups),
        ATTEMPTS=attempts,
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == trial.ROOT.resolve()
        and args.output.resolve() == (args.root / BASE).resolve()
        and not args.output.exists()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in trial.ENV.items()),
        "B15b extra annual output scope",
    )
    folder = args.root / trial.TIMES / "report"
    report, digest = complete_report(folder)
    verify(
        read_json(folder / "complete.json") == dict(run=digest)
        and report["format"] == 1
        and report["status"] == "complete"
        and report["runtime"] == ident
        and report["source"] == review.source_ids()
        and report["protocol"] == sha(STUDY.PLAN) == STUDY.PROTOCOL
        and (args.reference_sha is None or args.reference_sha == report["references"]["expand_reference"]),
        "completed independent B15b report and reference release",
    )
    source = source_ids()
    roster, releases_by_site = releases(args.root, report)
    rows, runs = report_index(folder, report, roster)
    results, proofs = collect(args.root, ident, report, roster, releases_by_site, rows, runs)
    outputs = tables(results, roster)
    verify(sha(folder / "run.json") == digest and source == source_ids(), "changed B15b report or annual source")
    for item in proofs:
        verify(
            sha(Path(item["path"]) / "run.json") == item["report"]
            and sha(Path(item["fit"]) / "run.json") == item["checkpoint"]["report"],
            "changed B15b prediction or fit",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: review.table(args.output / f"BRIDGE_EXPAND_ANNUAL_{name}.tsv", data) for name, data in outputs.items()
    }
    memory = proc.memory_info()
    record = dict(
        **identity(args),
        format=1,
        status="complete",
        worktree=worktree,
        runtime=ident,
        source=source,
        report=digest,
        references=report["references"],
        roster=roster,
        seeds=SEEDS,
        backends=BACKENDS,
        years=YEARS,
        windows=WINDOWS,
        main_window="future24",
        units=annual.UNITS,
        predictions=proofs,
        tables=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print({k: v["rows"] for k, v in files.items()}, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
