"""B15a supervisor for the 12 registered long-control and five-arm sites."""

# ruff: noqa: E402
import argparse
import os
import re
import subprocess
from pathlib import Path

import psutil

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
if __name__ == "__main__":
    os.environ.update(ENV)

from . import bridge_expand as roster
from . import bridge_expand_labels as labels
from . import bridge_reference as base
from . import scale2_long as long
from . import scale2_teacher as teacher
from .compact_audit import check_file, read_json, sha
from .confirm_inputs import supervisor_lock, worktree_identity
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish, verify_files
from .fit_water import scripts

ROOT = base.ROOT
DATA_ROOT = base.DATA_ROOT
STAGES = (*base.STAGES, "labels")
TERMINAL = teacher.TERMINAL
MAX_ATTEMPTS = teacher.MAX_ATTEMPTS
SOURCES = tuple(dict.fromkeys((*base.SOURCES, "bridge_expand", "bridge_expand_reference", "bridge_expand_labels")))
plan_contract = roster.plan_contract
attempt_path = base.attempt_path


def registration(args, selection):
    verify(
        args.selection == selection
        and re.fullmatch(r"[0-9a-f]{40}", args.registration)
        and sha(roster.PLAN) == roster.PROTOCOL,
        "B15 preregistration",
    )
    identity = worktree_identity()
    paths = [p.relative_to(ROOT).as_posix() for p in (Path(roster.__file__), roster.TABLE, roster.PLAN)]
    verify(
        subprocess.run(["git", "merge-base", "--is-ancestor", args.registration, "HEAD"], cwd=ROOT).returncode == 0
        and not subprocess.check_output(["git", "diff", args.registration, "--", *paths], cwd=ROOT)
        and not subprocess.check_output(["git", "status", "--porcelain", "--", *paths, "jax_orchidee"], cwd=ROOT),
        "registered climate roster, protocol and physical source",
    )
    return dict(registration=args.registration, selection=selection, source=scripts(SOURCES), identity=identity)


def validate_physical(attempt, row, checks, rehash=True):
    """Independently bind the original gates to the exact archived 48-year run."""
    site = row["site"]
    verify(set(checks) == set(base.STAGES) and all(checks[s]["pass_all"] for s in base.STAGES), "physical gates")
    weather, case, control = (checks[s] for s in base.STAGES)
    verify(
        weather["days"] == teacher.DAYS
        and weather["last_clock"] == control["last_clock"] == 876000
        and weather["old_weather"] == row["weather"]
        and weather["old_atmosphere"] == row["atmosphere"]
        and case["old_case"] == row["case"]
        and case["old_initial"] == row["initial"]
        and case["bundle"] == row["bundle"]
        and case["weather"] == weather["receipt"]
        and control["old_label"]["daily"] == row["arms"]["base"]
        and control["old_label"]["report"] == row["label_run"],
        "original physical gate lineage",
    )
    w, c, b = (attempt / name / site for name in ("weather", "cases", "control"))
    met = read_json(w / "run.json", weather["receipt"])
    meta = read_json(c / "case.json", case["case"])
    run = read_json(b / "run.json", control["receipt"])
    bundle = meta["bundle"]
    verify(
        met["forcing"] == weather["atmosphere"]
        and met["counts"] == [365] * 48
        and [year["year"] for year in met["years"]] == list(teacher.YEARS)
        and meta["weather"] == weather["receipt"]
        and meta["initial"] == case["initial"]
        and meta["native_manifest"] == row["bundle"]
        and bundle["physics"] == teacher.PHYSICS
        and bundle["start"]["initial_clock"] == teacher.CLOCK
        and run["daily"] == control["daily"]
        and run["final"] == control["final"]
        and run["days"] == teacher.DAYS
        and run["offset"] == 0
        and run["initial_clock"] == teacher.CLOCK
        and run["last_clock"] == 876000
        and run["origin"]["case"] == run["contract"]["case"] == case["case"]
        and run["origin"]["bundle"] == bundle
        and run["origin"]["initial"] == case["initial"]
        and run["origin"]["weather"] == weather["receipt"]
        and run["origin"]["mode"] == run["contract"]["mode"] == "control"
        and run["multipliers"] == [1.0] * 4
        and run["contract"]["parameters"]
        == dict(zip(teacher.compact_run.PARAMS, bundle["start"]["parameter_readback"], strict=True))
        and run["source"] == scripts(long.SOURCE),
        "verified 48-year case and original-parameter control",
    )
    if rehash:
        check_file(w / "atmosphere.npz", weather["atmosphere"])
        check_file(c / "weather" / "atmosphere.npz", weather["atmosphere"])
        check_file(c / "initial.npz", case["initial"])
        check_file(b / "daily.npz", control["daily"])
        check_file(b / "final.npz", control["final"])
    return checks


def label_evidence(attempt, row, physical, rehash=True):
    """Record the terminal worker or its partial journal even if admission failed."""
    path = attempt / "labels" / row["site"] / "run.json"
    try:
        if (attempt / "labels-result-complete.json").exists():
            result, digest = labels.label_result(attempt, row, physical["case"], physical["control"], rehash=rehash)
            return dict(result=result, receipt=digest, arm_status=result["arm_status"])
        state = labels.label_state(attempt, row, physical["case"], physical["control"], rehash=rehash)
        return dict(journal=state, arm_status=state["arm_status"])
    except Exception as exc:
        return dict(
            journal_sha256=sha(path) if path.exists() else None,
            journal_error=f"{type(exc).__name__}: {exc}",
            arm_status={},
        )


def execute(args, row, selection, number, provenance):
    attempt = attempt_path(args.output, row, number)
    attempt.mkdir(parents=True, exist_ok=False)
    provenance = dict(**provenance, cpu=args.cpu)
    publish(attempt, "start", dict(site=row["site"], rank=row["rank"], attempt=number, **provenance))
    measurements, checks = [], {}
    with labels.source_gates(args.root, row, args.cpu), labels.stage_adapter(args):
        _, measured = base.timed_check("source-verification", labels.source_preflight, args, row)
        measurements.append(measured)
        status, reason = measured["status"], measured["reason"]
        for stage in STAGES:
            if status != "admitted":
                break
            try:
                measured = teacher.stage_child(args, row, attempt, stage)
            except Exception as exc:
                measured = dict(
                    stage=stage, status="technical_failed", reason=f"{type(exc).__name__}: {exc}", returncode=-1
                )
            measurements.append(measured)
            status, reason = measured["status"], measured["reason"]
            if stage == "labels":
                physical = {s: checks[s] for s in base.STAGES}
                evidence = label_evidence(attempt, row, physical)
                checks["label_evidence"] = evidence
                if "journal_error" in evidence or (status == "physical_failed" and "result" not in evidence):
                    status = "technical_failed"
                    reason = evidence.get("journal_error", reason)
                if status == "admitted":
                    verify_result = evidence.get("result", {})
                    if verify_result.get("status") != "admitted":
                        status, reason = "technical_failed", evidence.get("journal_error", "missing admitted worker")
                        break
                    detail, measured = base.timed_check(
                        "labels-verification", long.validate_labels, attempt, row, checks["case"], checks["control"]
                    )
                    measurements.append(measured)
                    status, reason = measured["status"], measured["reason"]
                    if status == "admitted":
                        checks["labels"] = detail
                break
            if status != "admitted":
                break
            if stage == "weather":
                fn, extra = teacher.weather_check, ()
            elif stage == "case":
                fn, extra = teacher.case_check, (checks["weather"],)
            else:
                fn, extra = teacher.base_check, (checks["case"],)
            detail, measured = base.timed_check(stage + "-verification", fn, args, row, attempt, *extra)
            measurements.append(measured)
            status, reason = measured["status"], measured["reason"]
            if status == "admitted":
                checks[stage] = detail
            if stage == "control" and status == "admitted":
                _, measured = base.timed_check("physical-verification", validate_physical, attempt, row, checks)
                measurements.append(measured)
                status, reason = measured["status"], measured["reason"]
                if status == "admitted":
                    publish(attempt, "physical", checks)
    verify(scripts(SOURCES) == provenance["source"], "registered running source changed")
    return base.report_attempt(attempt, row, selection, number, measurements, status, reason, checks, provenance)


def unfinished(output, row, selection, number):
    attempt = attempt_path(output, row, number)
    if (attempt / "attempt.json").exists():
        report = read_json(attempt / "attempt.json")
        verify_files(attempt, report["files"])
        publish(attempt, "attempt", report)
        return
    start, _ = load_sealed(attempt, "start")
    provenance = {k: start[k] for k in ("registration", "selection", "source", "identity", "cpu")}
    stages = [
        load_sealed(attempt, stage + "-measurement")[0]
        for stage in STAGES
        if (attempt / (stage + "-measurement-complete.json")).exists()
    ]
    stages.append(dict(stage="interrupted", returncode=-1))
    checks = {}
    if (attempt / "physical-complete.json").exists():
        physical, _ = load_sealed(attempt, "physical")
        validate_physical(attempt, row, physical)
        checks = dict(physical, label_evidence=label_evidence(attempt, row, physical))
    base.report_attempt(
        attempt, row, selection, number, stages, "technical_failed", "interrupted attempt", checks, provenance
    )


def inspect_attempt(output, row, selection, number, rehash=True):
    attempt = attempt_path(output, row, number)
    report, digest = load_sealed(attempt, "attempt")
    start, _ = load_sealed(attempt, "start")
    provenance = report["provenance"]
    status = report["status"]
    checks = report["checks"]
    verify(
        report["site"] == row["site"]
        and report["rank"] == row["rank"]
        and report["attempt"] == number
        and report["selection"] == provenance["selection"] == selection
        and status in TERMINAL
        and start == dict(site=row["site"], rank=row["rank"], attempt=number, **provenance),
        "sealed B15 attempt identity",
    )
    if rehash:
        verify_files(attempt, report["files"])
    physical_ok = (attempt / "physical-complete.json").exists()
    if physical_ok:
        physical, _ = load_sealed(attempt, "physical")
        verify(
            physical == {s: checks[s] for s in base.STAGES}
            and all(provenance["source"][name] == digest for name, digest in scripts(teacher.SOURCES).items()),
            "verified physical attempt and original source",
        )
        validate_physical(attempt, row, physical, rehash=False)
        if "label_evidence" in checks:
            evidence = checks["label_evidence"]
            verify(
                evidence == label_evidence(attempt, row, physical, rehash="journal_error" in evidence),
                "sealed label evidence",
            )
    if status == "admitted":
        verify(
            physical_ok
            and provenance["source"] == scripts(SOURCES)
            and checks["label_evidence"]["result"]["status"] == "admitted",
            "admitted long attempt and source",
        )
        info = long.validate_labels(attempt, row, checks["case"], checks["control"], rehash=False)
        verify(info == checks["labels"], "original long-training receipt")
    else:
        verify("labels" not in checks, "failed attempt must not provide training admission")
    return report, digest


def site_report(output, row, selection, attempts, trials):
    trial = trials[-1]
    evidence = trial["checks"].get("label_evidence", {})
    arm_status = dict.fromkeys(labels.ARMS, "not_attempted")
    arm_status.update(evidence.get("arm_status", {}))
    physical = next(
        (t for t in reversed(trials) if (attempt_path(output, row, t["attempt"]) / "physical-complete.json").exists()),
        None,
    )
    report = dict(
        site=row["site"],
        rank=row["rank"],
        selection=selection,
        status=trial["status"],
        reason=trial["reason"],
        attempts=attempts,
        arm_status=arm_status,
        physical_verified=physical is not None,
        cost_complete=all(a["cost_complete"] for a in attempts),
        cost=dict(
            cpu_s=sum(a["cost"]["cpu_s"] for a in attempts),
            wall_s=sum(a["cost"]["wall_s"] for a in attempts),
            peak_mib=max(a["cost"]["peak_mib"] for a in attempts),
            bytes=sum(a["cost"]["bytes"] for a in attempts),
            entries=sum(a["cost"]["entries"] for a in attempts),
        ),
    )
    if physical is not None:
        directory = attempt_path(output, row, physical["attempt"])
        checks = {s: physical["checks"][s] for s in base.STAGES}
        report.update(
            physical_attempt=directory.relative_to(output).as_posix(),
            physical_case=checks["case"]["case"],
            physical_receipt=load_sealed(directory, "physical")[1],
            control=checks["control"],
            checks=checks,
        )
    if trial["status"] == "admitted":
        directory = attempt_path(output, row, trial["attempt"]).relative_to(output).as_posix()
        training = trial["checks"]["labels"]
        report.update(
            attempt=directory,
            input=directory,
            training=training,
            case=training["case"],
            report=training["report"],
            arms=training["arms"],
        )
    return report


def validate_site(output, row, selection, rehash=True):
    folder = output / "sites" / row["site"]
    report, digest = load_sealed(folder, "site")
    attempts = report["attempts"]
    verify(
        1 <= len(attempts) <= MAX_ATTEMPTS
        and [a["attempt"] for a in attempts] == list(range(1, len(attempts) + 1))
        and all(a["status"] == "technical_failed" for a in attempts[:-1])
        and (attempts[-1]["status"] != "technical_failed" or len(attempts) == MAX_ATTEMPTS),
        "terminal B15 attempt sequence",
    )
    trials = []
    for entry in attempts:
        trial, actual = inspect_attempt(output, row, selection, entry["attempt"], rehash)
        verify(entry == base.attempt_entry(trial, actual), "B15 attempt index")
        trials.append(trial)
    verify(report == site_report(output, row, selection, attempts, trials), "B15 site terminal receipt")
    return report, digest


def run_site(args, row, selection, provenance):
    folder = args.output / "sites" / row["site"]
    folder.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(folder):
        if (folder / "site-complete.json").exists():
            return validate_site(args.output, row, selection)[0]
        attempts, trials = [], []
        for number in range(1, MAX_ATTEMPTS + 1):
            path = attempt_path(args.output, row, number)
            if not path.exists():
                execute(args, row, selection, number, provenance)
            elif not (path / "attempt-complete.json").exists():
                unfinished(args.output, row, selection, number)
            trial, digest = inspect_attempt(args.output, row, selection, number)
            attempts.append(base.attempt_entry(trial, digest))
            trials.append(trial)
            if trial["status"] != "technical_failed":
                break
        report = site_report(args.output, row, selection, attempts, trials)
        receipt = publish(folder, "site", report)
        print(row["site"], report["status"], receipt, report["cost"], flush=True)
        return report


def summary(output, rows, selection, rehash=True):
    entries = []
    for row in rows:
        report, digest = validate_site(output, row, selection, rehash)
        entries.append(dict(**report, receipt_sha256=digest))
    return dict(
        selection=selection,
        denominator=len(rows),
        rows=entries,
        counts={s: sum(r["status"] == s for r in entries) for s in TERMINAL},
        admitted_arms=sum(len(r.get("training", {}).get("arms", {})) for r in entries),
        physical_verified=sum(r["physical_verified"] for r in entries),
        arm_counts={s: sum(v == s for r in entries for v in r["arm_status"].values()) for s in labels.ARM_STATUSES},
        planned_arms=len(rows) * len(labels.ARMS),
        cost_complete=all(r["cost_complete"] for r in entries),
        costs=dict(
            cpu_s=sum(r["cost"]["cpu_s"] for r in entries),
            wall_s=sum(r["cost"]["wall_s"] for r in entries),
            peak_mib=max(r["cost"]["peak_mib"] for r in entries),
            bytes=sum(r["cost"]["bytes"] for r in entries),
            entries=sum(r["cost"]["entries"] for r in entries),
        ),
    )


def supervise(args):
    plan, selection, rows = plan_contract(args.output)
    provenance = registration(args, selection)
    if args.phase == "pilot":
        verify(args.site is None, "pilot site fixed by rank")
        run_site(args, rows[0], selection, provenance)
        report = summary(args.output, rows[:1], selection)
        report["ready"] = report["counts"]["technical_failed"] == 0
        publish(args.output, "pilot", report)
    else:
        pilot, _ = load_sealed(args.output, "pilot")
        verify(
            pilot["ready"] and all(pilot[k] == v for k, v in summary(args.output, rows[:1], selection, False).items()),
            "completed scientific pilot required",
        )
        if args.phase == "continue":
            verify(args.site in plan["order"][1:], "only preregistered remaining site")
            row = next(r for r in rows if r["site"] == args.site)
            report = run_site(args, row, selection, provenance)
        elif args.phase == "finalize":
            verify(args.site is None, "finalize all 12 registered sites")
            report = summary(args.output, rows, selection)
            publish(args.output, "expand-reference", report)
        else:
            verify(args.site is None, "verify all 12 registered sites")
            report, _ = load_sealed(args.output, "expand-reference")
            verify(summary(args.output, rows, selection) == report, "final B15 receipt readback")
    print(args.phase, report.get("counts", report.get("status")), flush=True)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "continue", "finalize", "verify"), required=True)
    parser.add_argument("--site")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--selection", required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = options()
    args.root, args.cache, args.output = (p.resolve() for p in (args.root, args.cache, args.output))
    verify(args.root == DATA_ROOT.resolve() and args.output == (args.root / roster.OUTPUT).resolve(), "B15 data root")
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU and x64")
    supervise(args)
