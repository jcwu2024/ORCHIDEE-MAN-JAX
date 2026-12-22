"""B15b independent long-forecast readback and cohort-wise paired statistics."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--reference-sha")
    cli = parser.parse_args()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_eval as original
from . import bridge_eval_summary as scoring
from . import bridge_expand as study
from . import bridge_expand_times as trial
from . import window_long as long
from .compact_audit import sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close
from .weak_directions import complete_report

BACKENDS = long.BACKENDS
METRICS = ("T", *long.OBS, "AGB_error", "AGB_abs_error", "BGB_error", "BGB_abs_error")
GATE = ("T", "AGB_abs_error", "BGB_abs_error")
PRIMARY = ("added", "transfer")


def source_ids():
    return (
        trial.source_ids("historical")
        | trial.source_ids("expand")
        | scripts(("bridge_eval_summary", "bridge_expand_time_report", "batch_growth"))
    )


def saved_rows(root, ident, refs, kind, seed):
    """Validate a sealed fit and independent forecast attempt ledger before scoring."""
    wall, cpu = perf_counter(), process_time()
    folder = trial.forecast_path(root, kind, seed)
    record, digest = complete_report(folder)
    path, meta, ck = trial.model(root, kind, seed, ident, refs)
    source = trial.source_ids(kind)
    previous = trial.previous_b1(root, seed, ck, ident, refs) if kind == "historical" else None
    verify(
        record["format"] == 1
        and record["status"] == "complete"
        and record["physics"] == long.long_panel.PHYSICS
        and record["precision"] == "float64"
        and record["backend"] == "cpu"
        and record["environment"] == trial.ENV
        and record["kind"] == kind
        and record["seed"] == seed
        and record["source"] == source
        and record["runtime"] == ident
        and record["protocol"] == study.PROTOCOL
        and record["references"] == refs["seals"]
        and record["roster"] == refs["sites"]
        and tuple(record["sites"]) == tuple(refs["sites"])
        and Path(record["fit_path"]).resolve() == path.resolve()
        and record["fit"] == ck
        and record["training_windows"] == meta["contract"]["years"]
        and record["zero_control"] == (previous[2] if previous is not None else None),
        "B15b forecast receipt provenance",
    )
    rows = []
    controls = {}
    for site, spec in refs["sites"].items():
        entry = record["sites"][site]
        values, control = review_site(root, ident, refs, site, entry, folder / site, previous)
        if control is not None:
            controls[site] = control
        for backend, outcome in values.items():
            rows.append(
                dict(
                    kind=kind,
                    seed=seed,
                    backend=backend,
                    **spec,
                    training_years=record["training_windows"][site],
                    run=digest,
                    fit=ck["report"],
                    weights=ck["weights"],
                    **outcome,
                )
            )
    if kind == "historical":
        complete = len(controls) == 4 and all(c["passed"] for c in controls.values())
        # Both the run-time and independent numerical control must pass. Keep all raw failures.
        passed = record["controls_passed"] is True and complete
        if not passed:
            for r in rows:
                if r["status"] == "ok":
                    for key in (
                        *METRICS,
                        "AGB_physical_end",
                        "AGB_predicted_end",
                        "BGB_physical_end",
                        "BGB_predicted_end",
                    ):
                        r.pop(key, None)
                    r.update(status="control_failed", reason="historical B1 zero-change verification failed")
    else:
        verify(record["controls_passed"] is None, "expanded forecast is not a zero-change control")
        passed = None
    trial.check_unchanged(root, kind, path, meta, ck, refs, source)
    entries = [p for p in folder.rglob("*") if p.is_file()]
    attempts = {b: [e["backends"][b] for e in record["sites"].values() if b in e.get("backends", {})] for b in BACKENDS}
    run = dict(
        kind=kind,
        seed=seed,
        report=digest,
        fit=ck["report"],
        weights=ck["weights"],
        controls_passed=passed,
        control_recorded=record["controls_passed"],
        readback_controls=controls,
        forecast_cpu_s=record["cpu_s"],
        forecast_wall_s=record["wall_s"],
        forecast_peak_mib=record["peak_mib"],
        forecast_entries=len(entries),
        forecast_bytes=sum(p.stat().st_size for p in entries),
        builds=record["builds"],
        **{
            f"{b}_{stat}": value
            for b, a in attempts.items()
            for stat, value in (
                ("attempted", len(a)),
                ("attempt_cpu_s", sum(v["cpu_s"] for v in a)),
                ("ok_after_readback", sum(v["backend"] == b and v["status"] == "ok" for v in rows)),
            )
        },
        readback_cpu_s=process_time() - cpu,
        readback_wall_s=perf_counter() - wall,
    )
    return rows, run


def failure_rows(entry, status, reason, review_status):
    return {
        backend: dict(
            status=status,
            raw_status=entry.get("backends", {}).get(backend, {}).get("status", entry["status"]),
            reason=reason,
            readback=review_status,
            attempt=entry.get("backends", {}).get(backend, {}).get("attempt_receipt", ""),
        )
        for backend in BACKENDS
    }


def review_site(root, ident, refs, site, entry, folder, previous):
    """Reopen the native target and complete prediction ledger, retaining any readback failure."""
    transfer_control = previous if refs["sites"][site]["group"] == "transfer" else None
    status = entry["status"]
    control = None
    if status in ("control_blocked", "evaluation_failed", "input_verification_failed"):
        verify(entry.get("reason"), "unmarked B15b attempt failure")
        rows = failure_rows(entry, status, entry["reason"], "not_scored")
        if transfer_control is not None:
            control = dict(passed=False, reason=entry["reason"])
        return rows, control
    try:
        case, target, physical = trial.load_input(root, refs, site, ident)
        verify(close(physical, entry["physical"]), "saved forecast and sealed physical case differ")
        if status == "physical_unavailable":
            verify(case is None and not refs["sites"][site]["physical_verified"], "unexpected physical failure")
            reason = str(physical.get("reason") or physical.get("status") or "unavailable physical truth")
            rows = failure_rows(entry, status, reason, "verified_absence")
            if transfer_control is not None:
                control = dict(passed=False, reason=reason)
            return rows, control
        verify(
            case is not None and status in ("ok", "model_failed", "verification_failed"),
            "unexpected B15b forecast state",
        )
        outcomes = original.readback_site(case, target, trial.prior_to_verification(entry), folder)
        if transfer_control is not None:
            control = trial.repeat_b1(transfer_control, site, case, target, physical, outcomes)
            verify(close(control, entry["control"]) and control["passed"], "independent historical B1 replay")
        if status == "verification_failed":
            verify(entry.get("verification_reason"), "missing original verification failure")
            return failure_rows(entry, status, entry["verification_reason"], "original_failure_retained"), control
        rows = {}
        for backend, (daily, final, saved) in outcomes.items():
            row = dict(
                status=saved["status"],
                raw_status=saved["status"],
                reason=saved.get("reason", ""),
                readback="verified",
                attempt=saved["attempt_receipt"],
                comparison=entry["comparison"]["status"],
            )
            if daily is not None:
                metrics = scoring.score(target["obs"], daily["obs"], saved["periods"])
                row.update({k: metrics[k] for k in METRICS})
                for stock in ("AGB", "BGB"):
                    for key in ("physical_end", "predicted_end"):
                        row[f"{stock}_{key}"] = metrics[f"{stock}_{key}"]
                row.update(
                    daily=saved["daily"],
                    final=saved["final"],
                    last_clock=int(final["column.clock"]),
                    negative_days=len(saved["negative"]),
                    closure_live_gC=saved["closure"]["live_gC"],
                    closure_npp_gC=saved["closure"]["npp_gC"],
                )
                if saved["negative"]:
                    row.update(
                        first_negative_clock=saved["negative"][0]["clock"],
                        first_negative_gpp=saved["negative"][0]["gpp"],
                    )
            elif backend == "strict":
                event = entry["comparison"].get("strict_negative_event")
                if event:
                    row.update(first_negative_clock=event["clock"], first_negative_gpp=event["gpp"])
            rows[backend] = row
        return rows, control
    except trial.ERRORS as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if transfer_control is not None:
            control = dict(passed=False, reason=reason)
        # A changed receipt, failed parity or failed raw numerical gate never earns a score.
        return failure_rows(entry, "readback_failed", reason, "failed"), control


def means(rows):
    if not rows:
        return {}
    result = {}
    for metric in METRICS:
        for kind in trial.KINDS:
            result[f"{kind}_{metric}"] = fmean(r[f"{kind}_{metric}"] for r in rows)
        result[f"delta_{metric}"] = result[f"expand_{metric}"] - result[f"historical_{metric}"]
    return result


def threshold(group, planned):
    if group == "transfer":
        verify(planned == 4, "fixed B1 denominator")
        return 3
    if group == "added":
        return planned // 2 + 1
    return None


def seed_result(rows, group, planned):
    matched = [r for r in rows if r["paired"]]
    complete = bool(planned) and len(matched) == planned
    needed = threshold(group, planned)
    eligible = group in PRIMARY and (group != "added" or planned >= 4)
    metrics = means(matched)
    better = sum(r["delta_T"] < 0 for r in matched)
    passed = None
    if group in PRIMARY:
        passed = (
            eligible
            and complete
            and metrics["delta_T"] < 0
            and better >= needed
            and all(metrics["delta_" + k] <= 0 for k in GATE[1:])
        )
    if group not in PRIMARY:
        status = "diagnostic_only" if matched else "unavailable"
    elif not eligible:
        status = "insufficient_coverage"
    elif not complete:
        status = "incomplete"
    else:
        status = "favorable" if passed else "unfavorable"
    return dict(
        n_planned=planned,
        n_historical=sum(r["historical_status"] == "ok" for r in rows),
        n_expand=sum(r["expand_status"] == "ok" for r in rows),
        n_paired=len(matched),
        complete=complete,
        n_better_T=better,
        required_better_T=needed,
        passed=passed,
        status=status,
        **metrics,
    )


def leave_one(rows, group, seed, backend):
    matched = {r["site"]: r for r in rows if r["paired"]}
    full = len(matched) == len(rows) and bool(rows)
    all_values = means(list(matched.values()))
    result = []
    for r in rows:
        excluded = r["site"]
        left = [v for s, v in matched.items() if s != excluded]
        row = dict(
            backend=backend,
            group=group,
            seed=seed,
            excluded=excluded,
            full_original=full,
            removed_paired=excluded in matched,
            n_paired=len(left),
        )
        if excluded in matched and left:
            data = means(left)
            row.update(
                n_better_T=sum(v["delta_T"] < 0 for v in left),
                **data,
                **{
                    f"sign_change_{k}": (data[f"delta_{k}"] > 0) - (data[f"delta_{k}"] < 0)
                    != (all_values[f"delta_{k}"] > 0) - (all_values[f"delta_{k}"] < 0)
                    for k in GATE
                },
            )
        result.append(row)
    return result


def aggregate(sites, rows):
    """Keep fixed per-seed groups, paired intersections and separate diagnostic entries."""
    keys = ("backend", "seed", "kind", "site")
    index = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        verify(key not in index and row["group"] == sites[row["site"]]["group"], "duplicate or changed cohort row")
        index[key] = row
    verify(
        set(index) == set(product(BACKENDS, trial.SEEDS, trial.KINDS, sites)),
        "B15b incomplete planned site/model/backend grid",
    )
    pairs, seed_rows, groups, loo = [], [], [], []
    for backend, group in product(BACKENDS, trial.GROUPS):
        members = [s for s, r in sites.items() if r["group"] == group]
        by_seed = {}
        for seed in trial.SEEDS:
            selected = []
            for site in members:
                historical, expanded = [index[backend, seed, kind, site] for kind in trial.KINDS]
                paired = historical["status"] == expanded["status"] == "ok"
                row = dict(
                    backend=backend,
                    group=group,
                    seed=seed,
                    site=site,
                    rank=sites[site]["rank"],
                    paired=paired,
                    historical_status=historical["status"],
                    expand_status=expanded["status"],
                    historical_reason=historical["reason"],
                    expand_reason=expanded["reason"],
                    historical_years=historical["training_years"],
                    expand_years=expanded["training_years"],
                )
                if paired:
                    for metric in METRICS:
                        a, b = historical[metric], expanded[metric]
                        row.update({f"historical_{metric}": a, f"expand_{metric}": b, f"delta_{metric}": b - a})
                selected.append(row)
            by_seed[seed] = selected
            pairs.extend(selected)
            seed_rows.append(
                dict(backend=backend, group=group, seed=seed, **seed_result(selected, group, len(members)))
            )
            loo.extend(leave_one(selected, group, seed, backend))
        seed_summary = [r for r in seed_rows if (r["backend"], r["group"]) == (backend, group)]
        common = {
            site
            for site in members
            if all(any(r["site"] == site and r["paired"] for r in by_seed[s]) for s in trial.SEEDS)
        }
        both = [r for s in trial.SEEDS for r in by_seed[s] if r["site"] in common]
        passed = all(r["passed"] is True for r in seed_summary) if group in PRIMARY else None
        status = (
            "diagnostic_only"
            if group not in PRIMARY and common
            else "unavailable"
            if group not in PRIMARY
            else "insufficient_coverage"
            if group == "added" and len(members) < 4
            else "incomplete"
            if not all(r["complete"] for r in seed_summary)
            else "favorable"
            if passed
            else "unfavorable"
        )
        groups.append(
            dict(
                backend=backend,
                group=group,
                n_planned=len(members),
                n_common_sites=len(common),
                seeds_complete=sum(r["complete"] for r in seed_summary),
                seeds_passed=sum(r["passed"] is True for r in seed_summary),
                passed=passed,
                status=status,
                **means(both),
            )
        )
    eligibility = {
        group: {
            **{
                backend: next(r for r in groups if (r["backend"], r["group"]) == (backend, group))["passed"]
                for backend in BACKENDS
            }
        }
        for group in PRIMARY
    }
    for group in PRIMARY:
        eligibility[group]["strict_with_signed_support"] = all(eligibility[group][b] is True for b in BACKENDS)
    return dict(sites=rows, pairs=pairs, seeds=seed_rows, groups=groups, loo=loo), eligibility


def table(path, rows):
    if not rows:
        return None
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(rows=len(rows), sha=sha(path))


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == trial.ROOT.resolve()
        and args.output.resolve() == (args.root / trial.TIMES / "report").resolve()
        and sha(study.PLAN) == study.PROTOCOL
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in trial.ENV.items())
        and not args.output.exists(),
        "B15b independent review scope",
    )
    source = source_ids()
    refs = trial.references(args.root, rehash=False)
    verify(
        args.reference_sha is None or args.reference_sha == refs["seals"]["expand_reference"], "unexpected B15a release"
    )
    rows, runs = [], []
    for kind, seed in product(trial.KINDS, trial.SEEDS):
        values, receipt = saved_rows(args.root, ident, refs, kind, seed)
        rows.extend(values)
        runs.append(receipt)
    data, eligibility = aggregate(refs["sites"], rows)
    current = trial.references(args.root, rehash=False)
    verify(
        current["sites"] == refs["sites"] and current["seals"] == refs["seals"] and source == source_ids(),
        "changed B15b review input or source",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    # Keep full per-site control proof in the JSON receipt, compact timings in the TSV.
    data["runs"] = [{k: v for k, v in r.items() if k not in ("readback_controls", "builds")} for r in runs]
    tables = {
        name: table(args.output / f"BRIDGE_EXPAND_TIMES_{name.upper()}.tsv", values) for name, values in data.items()
    }
    record = dict(
        **identity(args),
        format=1,
        status="complete",
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=study.PROTOCOL,
        references=refs["seals"],
        roster=refs["sites"],
        groups=data["groups"],
        eligibility=eligibility,
        runs=runs,
        tables=tables,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(eligibility, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
