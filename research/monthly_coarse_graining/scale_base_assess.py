"""Assess frozen scale-training checkpoints using the registered window diagnostics."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

# Establish the same single-CPU environment before numerical imports.
ENV = {
    "PJRT_NPROC": "1",
    "JAX_ENABLE_X64": "1",
    "JAX_PLATFORMS": "cpu",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fit", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", choices=("validation", "long"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import (
    rooted_assess,
    shared_assess,
    shared_data,
    shared_score,
    signed_audit,
    spatial_evidence,
    weak_directions,
    window_assess,
    window_long,
)
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("SCALE_BASE_PROTOCOL.md")
TASKS = ("10A", "10B", "expanded", "matched", "different_blocks", "dense_A", "dense_B")
BACKENDS = window_assess.BACKENDS
SOURCES = tuple(dict.fromkeys(window_assess.SOURCES + window_long.SOURCES + ("scale_base_fit", "scale_base_assess")))
VERIFICATION_ERRORS = (ValueError, AssertionError, OSError, KeyError, MemoryError)


def training_sites(meta, kind):
    """Use the actual verified roster and completed step; never coerce it to core29."""
    task, mode, roster = meta["task"], meta["mode"], meta["roster"]
    verify(
        task in TASKS
        and (mode == "short" or (task == "expanded" and mode == "extended"))
        and meta["completed"] > 0
        and roster["group"] == "train"
        and meta["physics"] == window_long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS),
        "eligible final scale checkpoint",
    )
    rows = roster["rows"]
    admitted = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(len({r["site"] for r in rows}) == len(rows) and bool(admitted), "distinct training roster")
    expected = {s: 24 if mode == "extended" and s in window_long.MAIN else 6 for s in admitted}
    verify(meta["contract"]["years"] == expected, "registered training windows")
    if kind == "long":
        verify(task in ("expanded", "matched") and len(admitted) == 58, "long comparison requires the 58-site fit")
    return admitted


def development_roster(panel, training):
    roster = shared_data.roster(panel, "validation")
    verify(
        roster["prefix"] is None
        and len(roster["rows"]) == 8
        and sum(r["status"] == "admitted" for r in roster["rows"]) == 7
        and training.isdisjoint(r["site"] for r in roster["rows"]),
        "unchanged development validation and disjoint training",
    )
    return roster


def reference_roster(root, training):
    original = shared_data.roster(root / window_long.PANEL, "train")
    prior = {r["site"] for r in original["rows"] if r["status"] == "admitted"}
    verify(len(prior) == 29 and len(training) == 58 and prior <= training, "old 29 must be in actual 58-site fit")
    return original


def failure(status, reason):
    return dict(status=status, reason=reason)


def technical_failure(exc):
    return failure("verification_failed", f"{type(exc).__name__}: {exc}")


def validation_site(panel, row, ident, physics, predictors, dest):
    """Same three-arm forecasts and scores, with technical failures retained separately."""
    if row["status"] != "admitted":
        result = failure("physical_" + row["status"], row["reason"])
        return dict(**result, **{b: result.copy() for b in BACKENDS})
    receipts = comparisons = labels = case = None
    try:
        case = shared_data.load_case(panel, ident, physics, row)
        receipts, predictions, comparisons = window_assess.forecasts(case, row, predictors, dest, {})
        actual, labels = window_assess.reference(panel, row, case, physics)
        return dict(
            status="physically_admitted",
            origin=case.origin,
            reference=labels,
            comparison=comparisons,
            **{b: window_assess.score_entry(actual, predictions[b], receipts[b]) for b in BACKENDS},
        )
    except VERIFICATION_ERRORS as exc:
        result = technical_failure(exc)
        entry = dict(**result, **{b: result.copy() for b in BACKENDS})
        if case is not None:
            entry["origin"] = case.origin
        if receipts is not None:
            for backend in BACKENDS:
                entry[backend]["arms"] = receipts[backend]
            entry["comparison"] = comparisons
        if labels is not None:
            entry["reference"] = labels
        return entry


def long_site(root, site, old, new, manifests, ident, predictors, dest):
    """Use the sealed physical base and the continuous 48-year evaluator."""
    role = (
        "main"
        if site in window_long.MAIN
        else "additional"
        if site == window_long.EXTRA
        else "original_physical_failure"
    )
    if site == window_long.OLD_FAILURE:
        return dict(status="physical_failed", physical=old[site], role=role)
    physical = None
    try:
        if site in old:
            case, target, physical = window_long.old_input(root, site, old[site], ident)
        else:
            row, receipt = new[site]
            case, target, physical = window_long.new_input(root, row, receipt, manifests["extension_selection"], ident)
        entry = window_long.evaluate(case, target, predictors, dest)
        entry["physical"] = physical
    except VERIFICATION_ERRORS as exc:
        entry = technical_failure(exc)
        if physical is not None:
            entry["physical"] = physical
    entry["role"] = role
    return entry


def run(args):
    from .scale_base_fit import verify_fit

    start_wall, start_cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "fixed physical data root")
    meta = verify_fit(args.root, args.fit)
    training = training_sites(meta, args.kind)
    ck = shared_assess.provenance(args.fit, meta["completed"], meta["roster"])
    source, protocol = scripts(SOURCES), sha(PLAN.read_bytes())
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        worktree=worktree,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=protocol,
        fit_path=str(args.fit.resolve()),
        fit=ck,
        candidate=shared_assess.fingerprint("rooted", ck, meta["physics"], scripts(rooted_assess.Rooted.sources)),
        signed_candidate=shared_assess.fingerprint("signed_rooted", ck, meta["physics"], scripts(signed_audit.SOURCES)),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "same accepted physical tree")
    panel = args.root / window_long.PANEL
    if args.kind == "validation":
        roster = development_roster(panel, training)
        record.update(roster=roster, plan=protocol, arms=list(window_assess.ARMS), historical={})
    else:
        original = reference_roster(args.root, training)
        old, new, manifests = window_long.frozen_references(args.root, original)
        record.update(
            roster=meta["roster"],
            reference_roster=original,
            physical=manifests,
            windows=window_long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    strict = rooted_assess.Rooted(args.fit, ck)
    predictors = dict(strict=strict, signed=weak_directions.Signed(strict, record["builds"]))
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - start_cpu,
            wall_s=perf_counter() - start_wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", record)

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = validation_site(panel, row, ident, record["physics"], predictors, args.output / site)
            record["sites"][site] = entry
            persist()
            print(site, entry["status"], *(f"{b}={entry[b]['status']}" for b in BACKENDS), flush=True)
        verify(development_roster(panel, training) == roster, "development roster changed")
        summary = window_assess.summarize(record["sites"])
    else:
        for site in window_long.SITES:
            entry = long_site(args.root, site, old, new, manifests, ident, predictors, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                site,
                entry["role"],
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(
            reference_roster(args.root, training) == original
            and spatial_evidence.digest(args.root / window_long.OLD_LONG / "manifest.json") == manifests["original"]
            and spatial_evidence.digest(args.root / window_long.NEW_LONG / "long-ext.json") == manifests["extension"]
            and spatial_evidence.digest(args.root / window_long.NEW_LONG / "selection.json")
            == manifests["extension_selection"],
            "long reference receipts changed",
        )
        summary = window_long.summarize(record["sites"])
    verify(
        source == scripts(SOURCES)
        and sha(PLAN.read_bytes()) == protocol
        and shared_assess.provenance(args.fit, meta["completed"], meta["roster"]) == ck
        and spatial_evidence.digest(args.fit / meta["checkpoints"][str(meta["completed"])]["file"]) == ck["weights"],
        "fit, protocol or evaluator source changed",
    )
    record.update(status="complete", summary=summary)
    persist()
    completion = dict(run=sha((args.output / "run.json").read_bytes()), group=record["group"])
    if args.kind == "long":
        completion["mode"] = meta["mode"]
    write(args.output / "complete.json", completion)
    return record


if __name__ == "__main__":
    run(cli)
