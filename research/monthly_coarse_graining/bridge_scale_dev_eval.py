"""C1 autonomous 48-year predictions on the seven established development sites."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

ENV = dict(
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    PJRT_NPROC="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
NAMES = ("m48x20", "m96x20", "m48x36", "m96x36")
SEEDS = (43, 71)
SITES = (
    "163.0-101.0",
    "259.0-097.0",
    "339.0-097.0",
    "261.0-095.0",
    "321.0-075.0",
    "237.0-069.0",
    "003.0-077.0",
    "229.0-117.0",
)
OLD_FAILURE = SITES[-1]
PREFIX = 6 * 365
PLAN = Path(__file__).with_name("BRIDGE_SCALE_DEV_PROTOCOL.md")
PLAN_SHA = "af81b247d77f1734637a5c4d96069beb75e379e3e82ba61ab504c507eb09502c"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--name", choices=NAMES, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_scale_eval as scale
from . import bridge_scale_readback as readback
from . import signed_audit, window_review
from .compact_audit import read_json, sha
from .compact_run import interval
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

BASE = scale.BASE / "dev48"
LONG = scale.long
ERRORS = readback.times.ERRORS


def protocol_digest():
    verify(sha(PLAN) == PLAN_SHA, "registered C1 development long protocol")
    return PLAN_SHA


def location(root, name, seed):
    verify(name in NAMES and seed in SEEDS, "C1 development long evaluation")
    return Path(root) / BASE / "eval" / name / str(seed)


def source_ids(name):
    return scale.source_ids(name, "validation") | scripts(("bridge_scale_dev_teacher", "bridge_scale_dev_eval"))


def teacher_specs(summary):
    rows = summary["rows"]
    verify(tuple(r["site"] for r in rows) == SITES, "fixed seven development sites and retained 229")
    result = {}
    for row in rows:
        site, status, physical = row["site"], row["status"], row["physical_verified"]
        verify(
            status in ("admitted", "physical_failed", "technical_failed")
            and type(physical) is bool
            and physical == (status == "admitted")
            and (physical or row["reason"])
            and (site != OLD_FAILURE or status == "physical_failed")
            and len(row["receipt_sha256"]) == 64
            and all(c in "0123456789abcdef" for c in row["receipt_sha256"]),
            "C1 development physical admission",
        )
        result[site] = {k: row[k] for k in ("site", "rank", "status", "reason", "physical_verified", "receipt_sha256")}
    return result


def context(root, model):
    from . import bridge_scale_dev_teacher as teacher

    _, _, active, _ = model
    roster = scale.original.development_roster(root / LONG.PANEL, active)
    verify(
        {r["site"] for r in roster["rows"] if r["status"] == "admitted"} == set(SITES[:-1])
        and {r["site"] for r in roster["rows"] if r["status"] != "admitted"} == {OLD_FAILURE}
        and active.isdisjoint(SITES),
        "C1 disjoint original development roster",
    )
    summary, digest = teacher.accepted(root, rehash=False)
    folder = (root / teacher.OUTPUT).resolve()
    seal = folder / "reference-complete.json"
    verify(
        sha(folder / "reference.json") == digest and read_json(seal)["sha256"] == digest,
        "C1 sealed development physical report",
    )
    references = dict(teacher=dict(path=str(folder), report=digest, seal=sha(seal)))
    return dict(
        roster=roster,
        teacher_roster=teacher_specs(summary),
        references=references,
        windows=LONG.WINDOWS,
        score_floor=scale.shared_score.FLOOR,
    )


def load_site(root, site, ident, spec):
    from . import bridge_scale_dev_teacher as teacher

    case, target, proof = teacher.load_input(root, site, ident)
    verify(
        proof["site"] == site
        and proof["status"] == spec["status"]
        and proof["physical_verified"] == spec["physical_verified"]
        and proof["receipt"] == spec["receipt_sha256"]
        and (case is not None) == (target is not None) == spec["physical_verified"],
        "C1 development same teacher outcome",
    )
    return case, target, proof


def outcome_status(spec):
    if spec["site"] == OLD_FAILURE:
        return "physical_failed"
    return "physical_unavailable" if spec["status"] == "physical_failed" else "input_verification_failed"


def evaluate_site(root, site, ident, spec, predictors, folder):
    role = dict(role="development", teacher_status=spec["status"])
    try:
        case, target, physical = load_site(root, site, ident, spec)
    except ERRORS as exc:
        return dict(role, status="input_verification_failed", reason=f"{type(exc).__name__}: {exc}")
    if case is None:
        return dict(role, status=outcome_status(spec), physical=physical, reason=physical["reason"])
    role["physical"] = physical
    try:
        entry = LONG.evaluate(case, target, predictors, folder)
    except ERRORS as exc:
        return dict(role, status="evaluation_failed", reason=f"{type(exc).__name__}: {exc}")
    return dict(entry, **role)


def summarize(entries):
    verify(tuple(entries) == SITES, "C1 all eight development slots")
    return scale.group_summary(entries, SITES)


def run(args):
    started = process_time(), perf_counter()
    verify(
        args.root.resolve() == scale.ROOT.resolve()
        and args.output.resolve() == location(args.root, args.name, args.seed).resolve()
        and not args.output.exists(),
        "C1 fresh development long assessment",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    model = scale.load_model(args.root, args.name, args.seed, ident)
    fit, meta, _, ck = model
    fields = context(args.root, model)
    source = source_ids(args.name)
    evaluation = SimpleNamespace(name=args.name, seed=args.seed, kind="validation")
    record = scale.assessment_record(
        evaluation,
        ident,
        dict(**identity(args), worktree=scale.worktree_identity()),
        model,
        fields,
        source,
    )
    record.update(scope="dev48", dev48_protocol=protocol_digest())
    verify(record["physics"] == meta["physics"], "same physical tree")
    predictors = scale.evaluator.predictors(fit, meta, ck, record["builds"])
    verify(set(predictors) == set(LONG.BACKENDS), "original two-entry forecast")
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        mem = proc.memory_info()
        record.update(
            cpu_s=process_time() - started[0],
            wall_s=perf_counter() - started[1],
            peak_mib=mem.peak_wset / 2**20,
            peak_private_mib=mem.peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        verify(proc.cpu_affinity() == [args.cpu], "single development long forecast CPU")

    persist()
    for site, spec in fields["teacher_roster"].items():
        record["sites"][site] = evaluate_site(args.root, site, ident, spec, predictors, args.output / site)
        persist()
        print(args.name, args.seed, site, record["sites"][site]["status"], flush=True)
    verify(context(args.root, model) == fields and source == source_ids(args.name), "unchanged C1 input release")
    scale.check_model_unchanged(
        args.root, args.name, args.seed, ident, model, scale.source_ids(args.name, "validation"), "validation"
    )
    verify(protocol_digest() == record["dev48_protocol"], "unchanged C1 development long protocol")
    record.update(status="complete", summary=summarize(record["sites"]))
    persist()
    write(args.output / "complete.json", scale.seal(record, sha(args.output / "run.json")))
    return record


def sealed(root, name, seed, ident):
    folder = location(root, name, seed)
    record, digest = scale.weak_directions.complete_report(folder)
    model = scale.load_model(root, name, seed, ident)
    fit, meta, _, ck = model
    fields = context(root, model)
    seal = read_json(folder / "complete.json")
    verify(
        record["name"] == record["objective"] == name
        and record["kind"] == "validation"
        and record["scope"] == "dev48"
        and record["seed"] == seed
        and record["fit_kind"] == "scale"
        and record["fit_objective"] == meta["objective"]
        and record["training_protocol"] == meta["contract"]["protocol"]
        and record["starting"] == meta["starting"]
        and record["scale_protocol"] == scale.protocol_digest()
        and record["dev48_protocol"] == protocol_digest()
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and all(close(record[k], v) for k, v in fields.items())
        and close(record["summary"], summarize(record["sites"])),
        "C1 complete development long receipt",
    )
    scale.evaluator.verify_receipt(
        record, digest, seal, meta, ck, ident, source_ids(name), scale.batch.protocol_digest()
    )
    return folder, record, digest


def prefix_fields(previous, current):
    """Use all common daily fields on the unreset 1963–1968 prefix."""
    names = sorted(set(previous) & set(current))
    verify({"clock", "obs", "carbon.valid"} <= set(names), "C1 prefix common observable fields")
    verify(len(previous["clock"]) == PREFIX and len(current["clock"]) == LONG.DAYS, "C1 prefix days")
    a, b = {k: previous[k] for k in names}, {k: current[k][:PREFIX] for k in names}
    np.testing.assert_array_equal(a["clock"], b["clock"])
    np.testing.assert_array_equal(np.sign(a["obs"][:, 0]), np.sign(b["obs"][:, 0]))
    errors = signed_audit.compare_fields(a, b)
    maximum = max(errors.values())
    verify(maximum <= signed_audit.ATOL, ("C1 six-year model prefix", max(errors, key=errors.get), maximum))
    return dict(
        status="verified",
        max_abs=maximum,
        fields=len(names),
        only_short=sorted(set(previous) - set(current)),
        only_long=sorted(set(current) - set(previous)),
    )


def prefix_review(case, backend, current, old_entry, old_folder):
    verify(old_entry["status"] == "physically_admitted", "C1 unresolved original development case")
    old = old_entry[backend]["arms"]["base"]
    np.testing.assert_array_equal(old["parameters"], case.params)
    verify(not technical_attempt(old), ("C1 original six-year technical failure", old.get("reason")))
    short = case._replace(days=interval(case.days, int(case.state.clock), 0, PREFIX))
    previous, _, _ = window_review.prediction(old_folder / backend, "base", old, short, backend)
    if previous is None or current is None:
        return dict(
            status="both_model_failed"
            if previous is None and current is None
            else "short_model_failed"
            if previous is None
            else "long_model_failed",
            short_status=old["status"],
            short_reason=old.get("reason"),
        )
    return dict(
        prefix_fields(previous, current), short_status=old["status"], short_daily=old["daily"], short_final=old["final"]
    )


def technical_attempt(row):
    """Keep execution/verification exceptions distinct from a rejected model transition."""
    return row["status"] == "failed" and row["reason"].split(":", 1)[0] in (
        "MemoryError",
        "OSError",
        "KeyError",
        "AssertionError",
        "ValueError",
    )


def reviewed_site(root, site, ident, entry, spec, folder, previous, old_folder, rehash):
    if not rehash:
        return readback.retain(entry, "receipt_only")
    status = entry["status"]
    if status in readback.EARLY:
        verify(entry["reason"], "C1 recorded technical failure")
        result = readback.suppress(entry, status, entry["reason"], "not_scored")
        if "physical" in entry:
            try:
                _, target, proof = load_site(root, site, ident, spec)
                verify(close(entry["physical"], proof), "C1 retained teacher receipt")
                if target is not None:
                    result["physical_annual"] = readback.annual.annual_values(target["obs"]).tolist()
            except ERRORS as exc:
                return readback.suppress(entry, "readback_failed", f"{type(exc).__name__}: {exc}", "failed")
        return result
    physical_years = None
    try:
        case, target, physical = load_site(root, site, ident, spec)
        verify(close(entry["physical"], physical), "C1 same development physical reference")
        if case is None:
            verify(status == outcome_status(spec), "C1 recorded physical absence")
            return readback.retain(entry, "verified_absence")
        physical_years = readback.annual.annual_values(target["obs"]).tolist()
        verify(status in ("ok", "model_failed", "overlap_failed"), "C1 original model outcome")
        outcomes = readback.original.readback_site(case, target, entry, folder)
        result = readback.retain(entry, "verified")
    except ERRORS as exc:
        result = readback.suppress(entry, "readback_failed", f"{type(exc).__name__}: {exc}", "failed")
    else:
        for backend, (daily, _, _) in outcomes.items():
            row = result["backends"][backend]
            if technical_attempt(row):
                row.update(status="evaluation_failed", readback="verified_failure")
                if result["status"] != "readback_failed":
                    result.update(status="evaluation_failed", reason=row["reason"], readback="verified_failure")
                continue
            try:
                row["prefix"] = prefix_review(case, backend, daily, previous, old_folder)
            except ERRORS as exc:
                reason = f"{type(exc).__name__}: {exc}"
                result["backends"][backend] = dict(
                    {k: v for k, v in row.items() if k != "periods"},
                    status="readback_failed",
                    readback="failed",
                    reason=reason,
                    raw_reason=row.get("reason"),
                    prefix=dict(status="readback_failed", reason=reason),
                )
                result.update(
                    status="readback_failed", reason="C1 six-year prefix verification failed", readback="failed"
                )
    if physical_years is not None:
        result["physical_annual"] = physical_years
    return result


def long_entries(root, name, seed, ident, rehash=True):
    """Return C1-style entries and provenance for all eight development slots."""
    started = process_time(), perf_counter()
    root = Path(root)
    verify(root.resolve() == scale.ROOT.resolve(), "C1 fixed development data root")
    folder, record, digest = sealed(root, name, seed, ident)
    previous, evidence = readback.validation(root, name, seed, ident, rehash=False)
    verify(
        previous["fit"] == record["fit"]
        and previous["training_windows"] == record["training_windows"]
        and previous["roster"] == record["roster"],
        "C1 same model original six-year development",
    )
    old_folder = Path(evidence["forecasts"]["validation"]["path"])
    entries = {
        site: reviewed_site(
            root,
            site,
            ident,
            entry,
            record["teacher_roster"][site],
            folder / site,
            previous["sites"][site],
            old_folder / site,
            rehash,
        )
        for site, entry in record["sites"].items()
    }
    forecasts = dict(dev48=readback.forecast_proof(folder, digest, record), **evidence["forecasts"])
    result = readback.evidence(name, seed, "dev48", rehash, record, forecasts, evidence["independent"], started)
    result.update(
        references=record["references"],
        review_source=result["review_source"] | scripts(("bridge_scale_dev_eval", "bridge_scale_dev_teacher")),
        counts={
            backend: sum(e.get("backends", {}).get(backend, {}).get("status") == "ok" for e in entries.values())
            for backend in LONG.BACKENDS
        },
    )
    readback.check_proofs(result)
    teacher = result["references"]["teacher"]
    path = Path(teacher["path"])
    verify(
        sha(path / "reference.json") == teacher["report"] and sha(path / "reference-complete.json") == teacher["seal"],
        "C1 unchanged development teacher proof",
    )
    verify(
        record["source"] == source_ids(name) and record["dev48_protocol"] == protocol_digest(),
        "C1 unchanged development evaluation source",
    )
    return entries, result


if __name__ == "__main__":
    run(cli)
