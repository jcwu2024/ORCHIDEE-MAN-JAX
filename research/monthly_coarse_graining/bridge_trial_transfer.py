"""One registered M48 checkpoint on the sixteen sealed B15b extra sites."""

import argparse
import csv
import os
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", required=True, type=int, choices=(43, 71))
    parser.add_argument("--reference-sha", required=True)
    parser.add_argument("--kind", choices=("forecast", "readback"), default="forecast")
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

from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/trials")
BACKENDS, SEEDS = ("strict", "signed"), (43, 71)
EARLY = ("input_verification_failed", "evaluation_failed")


def output_path(root, name, seed):
    verify(
        name not in ("", ".", "..") and Path(name).parts == (name,) and seed in SEEDS, "trial transfer name and seed"
    )
    return Path(root) / BASE / name / "transfer" / str(seed)


def source_ids():
    """Registry growth is checked through the model-specific accepted proof."""
    from . import bridge_expand_times as trial

    return trial.source_ids("historical") | scripts(
        ("bridge_trial_transfer", "bridge_annual", "bridge_expand_annual", "bridge_expand_time_report", "seed_assess")
    )


def model_scope(meta, active, ck, seed, refs):
    """Only the ordinary M48 network on the fixed training roster can enter this forecast."""
    from . import bridge_expand_times as trial
    from . import seed_assess

    active = set(active)
    roster = meta["roster"]
    years = meta["contract"]["years"]
    sites = refs["sites"]
    main = set(trial.long.MAIN)
    added = {s for s, r in sites.items() if r["group"] == "added"}
    extended = {s for s, n in years.items() if n == 24}
    verify(
        seed in SEEDS
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["contract"]["seed"] == seed
        and meta["parameters"] == seed_assess.COUNTS["m48"]
        and meta["network"] == ck["network"] == seed_assess.network("m48", seed)
        and meta["completed"] == ck["step"]
        and meta["physics"] == trial.long.long_panel.PHYSICS
        and meta["control"] is False
        and roster["group"] == "train"
        and len(roster["rows"]) == len(active) == 58
        and active == {r["site"] for r in roster["rows"] if r["status"] == "admitted"} == set(years)
        and set(sites) | main <= active
        and extended in (main, main | added)
        and all(n in (6, 24) for n in years.values())
        and len(sites) == 16
        and len([s for s in sites.values() if s["group"] == "transfer"]) == 4,
        "ordinary M48 and registered transfer training windows",
    )
    if "expansion" in meta["contract"]:
        verify(meta["contract"]["expansion"] == refs["seals"]["expand_reference"], "same B15a teacher release")


def accepted_model(root, name, seed, ident, refs):
    from . import bridge_trials
    from . import window_long as long

    verify(bridge_trials.BASE == BASE and tuple(bridge_trials.SEEDS) == SEEDS, "registered trial scope")
    fit, meta, active, ck, proof = bridge_trials.accepted(root, name, seed, ident)
    model_scope(meta, active, ck, seed, refs)
    verify(meta["runtime"] == ident and isinstance(proof, dict), "accepted trial proof and runtime")
    if sum(n == 24 for n in meta["contract"]["years"].values()) > len(long.MAIN):
        verify(
            proof.get("expansion") == refs["seals"]["expand_reference"],
            "accepted expanded model uses same B15a release",
        )
    return Path(fit), meta, active, ck, proof


def unchanged(args, ident, refs, accepted, source):
    from . import bridge_expand_times as trial

    current = trial.references(args.root, rehash=False)
    model = accepted_model(args.root, args.name, args.seed, ident, current)
    fit, meta, active, ck, proof = accepted
    now_fit, now_meta, now_active, now_ck, now_proof = model
    verify(
        current["seals"] == refs["seals"]
        and current["sites"] == refs["sites"]
        and now_fit.resolve() == fit.resolve()
        and now_ck == ck
        and now_proof == proof
        and now_meta["contract"]["years"] == meta["contract"]["years"]
        and set(now_active) == set(active)
        and source == source_ids()
        and sha(trial.study.PLAN) == trial.study.PROTOCOL,
        "changed transfer model, references or evaluator source",
    )


def forecast_record(args, ident, ids, refs, accepted, source):
    from . import bridge_expand_times as trial
    from . import seed_assess

    fit, meta, _, ck, proof = accepted
    return dict(
        **ids,
        format=1,
        status="running",
        name=args.name,
        seed=args.seed,
        source=source,
        protocol=trial.study.PROTOCOL,
        references=refs["seals"],
        roster=refs["sites"],
        runtime=ident,
        environment=dict(trial.ENV),
        fit_path=str(fit.resolve()),
        fit=ck,
        acceptance=proof,
        training_windows=meta["contract"]["years"],
        **seed_assess.fingerprints(ck, meta["physics"]),
        sites={},
        builds={},
    )


def forecast(args, proc, ident, worktree, refs, accepted, source):
    from . import bridge_expand_times as trial
    from . import seed_assess

    wall, cpu = perf_counter(), process_time()
    verify(not args.output.exists(), "fresh trial transfer forecast")
    fit, meta, _, ck, _ = accepted
    record = forecast_record(args, ident, dict(**identity(args), worktree=worktree), refs, accepted, source)
    predictors = seed_assess.predictors(fit, meta, ck, record["builds"])
    verify(set(predictors) == set(BACKENDS), "both original transfer forecast entry points")
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        memory = proc.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        verify(proc.cpu_affinity() == [args.cpu], "single forecast CPU")

    persist()
    for site in refs["sites"]:
        entry = trial.evaluate_site(args.root, refs, site, ident, predictors, args.output / site)
        record["sites"][site] = entry
        persist()
        print(args.name, args.seed, site, entry["status"], flush=True)
    unchanged(args, ident, refs, accepted, source)
    record["status"] = "complete"
    persist()
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    return record


def verify_receipt(record, digest, seal, name, seed, ident, refs, accepted, source):
    from . import bridge_expand_times as trial
    from . import seed_assess

    fit, meta, _, ck, proof = accepted
    verify(
        record["format"] == 1
        and record["status"] == "complete"
        and record["name"] == name
        and record["seed"] == seed
        and record["source"] == source
        and record["protocol"] == trial.study.PROTOCOL
        and record["runtime"] == ident
        and record["environment"] == trial.ENV
        and record["physics"] == meta["physics"]
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["references"] == refs["seals"]
        and record["roster"] == refs["sites"]
        and tuple(record["sites"]) == tuple(refs["sites"])
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and record["fit"] == ck
        and record["acceptance"] == proof
        and record["training_windows"] == meta["contract"]["years"]
        and all(record[k] == v for k, v in seed_assess.fingerprints(ck, meta["physics"]).items())
        and seal == dict(run=digest),
        "sealed trial transfer checkpoint, reference, proof and forecast",
    )


def physical_digest(physical):
    return physical.get("control", physical.get("checks", {}).get("control", {})).get("daily")


def common_site_fields(ref, params, native, entry, saved):
    from . import bridge_annual as annual

    return dict(
        physical=annual.annual_values(ref) if ref is not None else None,
        modeled=None,
        parameters=params,
        physical_sha=physical_digest(native),
        reference_sha=entry.get("reference"),
        daily_sha=saved.get("daily"),
        final_sha=saved.get("final"),
        attempt_sha=saved.get("attempt_receipt"),
        forecast_cpu_s=saved.get("cpu_s"),
        forecast_wall_s=saved.get("wall_s"),
    )


def failure_results(entry, status, reason, readback_status, ref=None, params=None, native=None):
    from . import bridge_expand_time_report as review

    rows = review.failure_rows(entry, status, reason, readback_status)
    for backend, item in rows.items():
        saved = entry.get("backends", {}).get(backend, {})
        item.update(common_site_fields(ref, params, native or {}, entry, saved))
    return rows


def successful_results(entry, outcomes, ref, params, native):
    """Original readback outcomes already have exact checked period scores."""
    from . import bridge_annual as annual

    verify(set(outcomes) == set(BACKENDS), "complete transfer backend results")
    rows = {}
    for backend, (daily, final, saved) in outcomes.items():
        deferred = common_site_fields(ref, params, native, entry, saved)
        row = dict(
            status=saved["status"],
            raw_status=saved["status"],
            reason=saved.get("reason", ""),
            readback="verified",
            comparison=entry["comparison"]["status"],
            **deferred,
        )
        if daily is not None:
            future = saved["periods"]["future24"]
            row.update(
                modeled=annual.annual_values(daily["obs"]),
                T=future["T"],
                **future["components"],
                closure_live_gC=saved["closure"]["live_gC"],
                closure_npp_gC=saved["closure"]["npp_gC"],
                last_clock=int(final["column.clock"]),
                negative_days=len(saved["negative"]),
                zero_days=saved["zero_days"],
            )
            for stock in ("AGB", "BGB"):
                error = future["stock_end_error"][stock]
                row.update(
                    {
                        f"{stock}_physical_end": future["physical"][stock],
                        f"{stock}_predicted_end": future["predicted"][stock],
                        f"{stock}_error": error,
                        f"{stock}_abs_error": abs(error),
                    }
                )
            if saved["negative"]:
                row.update(
                    first_negative_clock=saved["negative"][0]["clock"], first_negative_gpp=saved["negative"][0]["gpp"]
                )
        else:
            verify(saved["status"] == "failed" and saved["reason"], "recorded transfer entry failure")
            if backend == "strict":
                event = entry["comparison"].get("strict_negative_event")
                if event:
                    row.update(first_negative_clock=event["clock"], first_negative_gpp=event["gpp"])
        rows[backend] = row
    return rows


def readback_site(root, refs, site, ident, entry, folder):
    """Reopen the physical case once and independently check the original forecast attempts."""
    from . import bridge_expand_times as trial
    from .spatial_evidence import close

    status = entry["status"]
    ref = params = native = None
    try:
        case, target, native = trial.load_input(root, refs, site, ident)
        if "physical" in entry:
            verify(close(native, entry["physical"]), "trial forecast reference changed")
        if case is not None:
            ref, params = target["obs"], case.params.tolist()
        if status in EARLY:
            verify(entry.get("reason"), "unmarked forecast failure")
            return failure_results(entry, status, entry["reason"], "not_scored", ref, params, native)
        if status == "physical_unavailable":
            verify(case is None and not refs["sites"][site]["physical_verified"], "unexpected physical absence")
            reason = str(native.get("reason") or native.get("status") or "unavailable physical truth")
            return failure_results(entry, status, reason, "verified_absence", ref, params, native)
        verify(
            case is not None and status in ("ok", "model_failed", "verification_failed"),
            "unexpected transfer forecast status",
        )
        outcomes = trial.original.readback_site(case, target, trial.prior_to_verification(entry), folder)
        if status == "verification_failed":
            return failure_results(
                entry, status, entry["verification_reason"], "original_failure_retained", ref, params, native
            )
        return successful_results(entry, outcomes, ref, params, native)
    except trial.ERRORS as exc:
        reason = f"{type(exc).__name__}: {exc}"
        original_reason = entry.get("verification_reason") if status == "verification_failed" else entry.get("reason")
        if status in (*EARLY, "verification_failed") and original_reason:
            rows = failure_results(entry, status, original_reason, "failed", ref, params, native)
            for row in rows.values():
                row["readback_reason"] = reason
            return rows
        return failure_results(entry, "readback_failed", reason, "failed", ref, params, native)


def site_tables(name, seed, roster, results):
    from . import bridge_expand_annual as yearly

    verify(set(results) == {(b, s) for b in BACKENDS for s in roster}, "complete 32 trial transfer attempts")
    annual_rows, periods, attempts = yearly.site_tables(
        {(name, seed, backend, site): item for (backend, site), item in results.items()}, roster
    )
    return dict(TRAJECTORIES=annual_rows, SITE_PERIODS=list(periods.values()), ATTEMPTS=attempts)


def check_tables(tables, name, seed, roster, counts):
    """Check the three published tables without reopening any prediction archives."""
    from . import bridge_annual as annual

    verify(set(tables) == {"ATTEMPTS", "TRAJECTORIES", "SITE_PERIODS"}, "trial transfer table set")
    attempts = tables["ATTEMPTS"]
    status = {(r["backend"], r["site"]): r["status"] for r in attempts}
    expected = set(product(BACKENDS, roster))
    verify(len(attempts) == len(status) == len(expected) and set(status) == expected, "trial transfer attempt grid")
    for table in tables.values():
        verify(
            all(
                r["kind"] == name
                and int(r["seed"]) == seed
                and r["status"] == status[r["backend"], r["site"]]
                and r["group"] == roster[r["site"]]["group"]
                and int(r["rank"]) == roster[r["site"]]["rank"]
                for r in table
            ),
            "trial transfer table identity",
        )
    actual = {b: dict(Counter(s for (backend, _), s in status.items() if backend == b)) for b in BACKENDS}
    verify(actual == counts, "trial transfer independent statuses")
    yearly_rows, period_rows = tables["TRAJECTORIES"], tables["SITE_PERIODS"]
    verify(
        len(yearly_rows) == len(expected) * len(annual.YEARS)
        and {(r["backend"], r["site"], int(r["year"])) for r in yearly_rows}
        == set(product(BACKENDS, roster, annual.YEARS))
        and len(period_rows) == len(expected) * len(annual.WINDOWS) * len(annual.OBS)
        and {(r["backend"], r["site"], r["window"], r["variable"]) for r in period_rows}
        == set(product(BACKENDS, roster, annual.WINDOWS, annual.OBS)),
        "trial transfer annual and period denominator",
    )


def load_tables(folder, sealed, name, seed, roster):
    tables = {}
    for key, proof in sealed["tables"].items():
        path = check_file(folder / f"BRIDGE_TRIAL_TRANSFER_{key}.tsv", proof["sha"])
        with path.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        verify(len(rows) == proof["rows"], "trial transfer table count")
        tables[key] = rows
    check_tables(tables, name, seed, roster, sealed["counts"])
    return tables


def readback(args, proc, ident, worktree, refs, accepted, source):
    from . import bridge_expand_time_report as review
    from . import bridge_expand_times as trial
    from .weak_directions import complete_report

    wall, cpu = perf_counter(), process_time()
    output = args.output / "readback"
    verify(not output.exists(), "fresh independent trial transfer readback")
    record, digest = complete_report(args.output)
    verify_receipt(
        record, digest, read_json(args.output / "complete.json"), args.name, args.seed, ident, refs, accepted, source
    )
    rows = {}
    for site in refs["sites"]:
        entry = record["sites"][site]
        results = readback_site(args.root, refs, site, ident, entry, args.output / site)
        for backend, item in results.items():
            rows[backend, site] = dict(
                **item,
                fit=record["fit"]["report"],
                weights=record["fit"]["weights"],
                training_years=record["training_windows"][site],
                forecast_report=digest,
            )
        print(args.name, args.seed, "readback", site, {b: x["status"] for b, x in results.items()}, flush=True)
    data = site_tables(args.name, args.seed, refs["sites"], rows)
    counts = {backend: dict(Counter(x["status"] for (b, _), x in rows.items() if b == backend)) for backend in BACKENDS}
    check_tables(data, args.name, args.seed, refs["sites"], counts)
    unchanged(args, ident, refs, accepted, source)
    verify(
        sha(args.output / "run.json") == digest and proc.cpu_affinity() == [args.cpu], "changed trial forecast or CPU"
    )
    output.mkdir(parents=True, exist_ok=False)
    files = {k: review.table(output / f"BRIDGE_TRIAL_TRANSFER_{k}.tsv", v) for k, v in data.items()}
    memory = proc.memory_info()
    summary = dict(
        **identity(args),
        format=1,
        status="complete",
        name=args.name,
        seed=args.seed,
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=trial.study.PROTOCOL,
        references=refs["seals"],
        roster=refs["sites"],
        acceptance=record["acceptance"],
        fit_path=record["fit_path"],
        fit=record["fit"],
        training_windows=record["training_windows"],
        forecast_report=digest,
        counts=counts,
        tables=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(output / "run.json", summary)
    write(output / "complete.json", dict(run=sha(output / "run.json")))
    return summary


def load_summary(root, name, seed, ident, reference_sha):
    """Review sealed tables for aggregate comparisons, without reopening forecast arrays."""
    from . import bridge_expand_times as trial
    from .weak_directions import complete_report

    root = Path(root)
    verify(root.resolve() == trial.ROOT.resolve(), "fixed transfer summary root")
    folder = output_path(root, name, seed)
    refs = trial.references(root, rehash=False)
    verify(reference_sha == refs["seals"]["expand_reference"], "specified frozen B15a release")
    accepted = accepted_model(root, name, seed, ident, refs)
    source = source_ids()
    record, digest = complete_report(folder)
    verify_receipt(record, digest, read_json(folder / "complete.json"), name, seed, ident, refs, accepted, source)
    read = folder / "readback"
    summary, receipt = complete_report(read)
    verify(
        summary["format"] == 1
        and summary["status"] == "complete"
        and summary["name"] == name
        and summary["seed"] == seed
        and summary["runtime"] == ident
        and summary["source"] == source
        and summary["protocol"] == trial.study.PROTOCOL
        and summary["forecast_report"] == digest
        and all(
            summary[k] == record[k]
            for k in ("acceptance", "references", "roster", "fit", "fit_path", "training_windows")
        )
        and set(summary["tables"]) == {"ATTEMPTS", "TRAJECTORIES", "SITE_PERIODS"}
        and read_json(read / "complete.json") == dict(run=receipt),
        "sealed independent trial transfer summary",
    )
    tables = load_tables(read, summary, name, seed, refs["sites"])
    return tables, dict(
        path=str(read.resolve()),
        report=receipt,
        receipt=sha(read / "complete.json"),
        forecast=str(folder.resolve()),
        forecast_report=digest,
        fit=summary["fit"],
        fit_path=summary["fit_path"],
        acceptance=summary["acceptance"],
        references=summary["references"],
        roster=summary["roster"],
        training_windows=summary["training_windows"],
        counts=summary["counts"],
        tables=summary["tables"],
    )


def run(args):
    from . import bridge_expand_times as trial
    from .confirm_inputs import worktree_identity

    verify(
        args.root.resolve() == trial.ROOT.resolve()
        and args.output.resolve() == output_path(args.root, args.name, args.seed).resolve(),
        "registered trial transfer output",
    )
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in trial.ENV.items())
        and sha(trial.study.PLAN) == trial.study.PROTOCOL,
        "trial transfer runtime",
    )
    refs = trial.references(args.root, rehash=False)
    verify(args.reference_sha == refs["seals"]["expand_reference"], "specified frozen B15a release")
    model = accepted_model(args.root, args.name, args.seed, ident, refs)
    source = source_ids()
    if args.kind == "forecast":
        return forecast(args, proc, ident, worktree, refs, model, source)
    return readback(args, proc, ident, worktree, refs, model, source)


if __name__ == "__main__":
    run(cli)
