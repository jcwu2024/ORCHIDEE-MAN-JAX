"""Run and verify only the four preregistered 48-year physical BASE controls."""

# ruff: noqa: E402
import argparse
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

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

from . import bridge_reference_roster as roster
from . import scale2_teacher as teacher
from .compact_audit import read_json
from .confirm_inputs import supervisor_lock, worktree_identity
from .delivery_capture import verify
from .expand_teacher import files, load_sealed, publish, verify_files
from .fit_water import scripts

plan_contract = roster.plan_contract
ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("E:/ORCHIDEE-MAN-JAX")
STAGES = ("weather", "case", "control")
CPUS = (6, 8)
MAX_ATTEMPTS = teacher.MAX_ATTEMPTS
TERMINAL = teacher.TERMINAL
SOURCES = tuple(dict.fromkeys(teacher.SOURCES + ("bridge_reference_roster", "bridge_reference")))


@contextmanager
def existing_gates(source, row, cpu):
    """Bind the unchanged single-panel gates to this site's sealed training folder.

    Each supervisor has its own process, only one active site and no threads
    calling these gates. The original bindings are restored after every use.
    """
    original, original_cpu = teacher.roster, teacher.CPU
    teacher.roster = SimpleNamespace(
        OLD=source,
        DAYS=original.DAYS,
        expand_selection=SimpleNamespace(ORIGINAL_SHA=row["partition"]),
    )
    teacher.CPU = cpu
    try:
        yield
    finally:
        teacher.roster, teacher.CPU = original, original_cpu


def attempt_path(output, row, number):
    return teacher.attempt_path(output, row, number)


def source_path(root, row):
    folder = (root / row["folder"]).resolve()
    verify(folder.is_relative_to((root / roster.BASE).resolve()), "training source outside output tree")
    return folder


def registration(args, selection):
    verify(args.selection == selection and re.fullmatch(r"[0-9a-f]{40}", args.registration), "registered SHA required")
    identity = worktree_identity()
    paths = [str(p.relative_to(ROOT).as_posix()) for p in (Path(roster.__file__), roster.TABLE)]
    verify(
        subprocess.run(["git", "merge-base", "--is-ancestor", args.registration, "HEAD"], cwd=ROOT).returncode == 0
        and not subprocess.check_output(["git", "diff", args.registration, "--", *paths], cwd=ROOT)
        and not subprocess.check_output(["git", "status", "--porcelain", "--", *paths, "jax_orchidee"], cwd=ROOT),
        "registered roster and physical source must be unchanged",
    )
    return dict(registration=args.registration, selection=selection, source=scripts(SOURCES), identity=identity)


def timed_check(stage, fn, *args):
    start, cpu = perf_counter(), process_time()
    try:
        detail = fn(*args)
        status, reason = "admitted", None
    except Exception as exc:
        detail, status, reason = None, "technical_failed", f"{type(exc).__name__}: {exc}"
    measurement = dict(
        stage=stage,
        status=status,
        reason=reason,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=psutil.Process().memory_info().peak_wset / 2**20,
    )
    return detail, measurement


def report_attempt(attempt, row, selection, number, stages, status, reason, checks, provenance):
    inventory = files(attempt)
    report = dict(
        site=row["site"],
        rank=row["rank"],
        selection=selection,
        attempt=number,
        provenance=provenance,
        status=status,
        reason=reason,
        stages=stages,
        checks=checks,
        files=inventory,
        cost=dict(
            cpu_s=sum(r.get("cpu_s", 0.0) for r in stages),
            wall_s=sum(r.get("wall_s", 0.0) for r in stages),
            peak_mib=max((r.get("peak_mib", 0.0) for r in stages), default=0.0),
            bytes=sum(r["bytes"] for r in inventory.values()),
            entries=len(inventory),
        ),
        cost_complete=bool(stages) and all(r.get("returncode", 0) == 0 and r["stage"] != "interrupted" for r in stages),
    )
    publish(attempt, "attempt", report)
    return report


def execute(args, row, selection, number, provenance):
    attempt = attempt_path(args.output, row, number)
    attempt.mkdir(parents=True, exist_ok=False)
    provenance = dict(**provenance, cpu=args.cpu)
    publish(attempt, "start", dict(site=row["site"], rank=row["rank"], attempt=number, **provenance))
    measurements, checks = [], {}
    with existing_gates(source_path(args.root, row), row, args.cpu):
        _, preflight = timed_check("source-verification", teacher.old_case, args, row)
        measurements.append(preflight)
        status, reason = preflight["status"], preflight["reason"]
        for stage in STAGES:
            if status != "admitted":
                break
            try:
                measured = teacher.stage_child(args, row, attempt, stage)
            except Exception as exc:
                measured = dict(stage=stage, status="technical_failed", reason=f"{type(exc).__name__}: {exc}")
            measurements.append(measured)
            status, reason = measured["status"], measured["reason"]
            if status != "admitted":
                break
            if stage == "weather":
                fn, extra = teacher.weather_check, ()
            elif stage == "case":
                fn, extra = teacher.case_check, (checks["weather"],)
            else:
                fn, extra = teacher.base_check, (checks["case"],)
            detail, measured = timed_check(stage + "-verification", fn, args, row, attempt, *extra)
            measurements.append(measured)
            status, reason = measured["status"], measured["reason"]
            if status == "admitted":
                checks[stage] = detail
        if status == "admitted":
            verify(all(checks[s]["pass_all"] for s in STAGES), "all original physical gates")
            publish(attempt, "physical", checks)
    verify(scripts(SOURCES) == provenance["source"], "registered running source changed")
    return report_attempt(attempt, row, selection, number, measurements, status, reason, checks, provenance)


def unfinished(output, row, selection, number):
    attempt = attempt_path(output, row, number)
    if (attempt / "attempt.json").exists():
        report = read_json(attempt / "attempt.json")
        verify_files(attempt, report["files"])
        publish(attempt, "attempt", report)
    else:
        start, _ = load_sealed(attempt, "start")
        provenance = {key: start[key] for key in ("registration", "selection", "source", "identity", "cpu")}
        measured = [
            load_sealed(attempt, stage + "-measurement")[0]
            for stage in STAGES
            if (attempt / (stage + "-measurement-complete.json")).exists()
        ]
        measured.append(dict(stage="interrupted", returncode=-1))
        report_attempt(
            attempt, row, selection, number, measured, "technical_failed", "interrupted attempt", {}, provenance
        )


def inspect_attempt(output, row, selection, number, rehash):
    attempt = attempt_path(output, row, number)
    report, digest = load_sealed(attempt, "attempt")
    start, _ = load_sealed(attempt, "start")
    verify(
        report["site"] == row["site"]
        and report["rank"] == row["rank"]
        and report["attempt"] == number
        and report["selection"] == selection
        and report["status"] in TERMINAL
        and start
        == dict(
            site=row["site"],
            rank=row["rank"],
            selection=selection,
            attempt=number,
            **{k: v for k, v in report["provenance"].items() if k != "selection"},
        ),
        "sealed attempt identity",
    )
    if rehash:
        verify_files(attempt, report["files"])
    if report["status"] == "admitted":
        checks, _ = load_sealed(attempt, "physical")
        verify(
            checks == report["checks"]
            and all(checks[s]["pass_all"] for s in STAGES)
            and checks["control"]["last_clock"] == 876000
            and checks["control"]["old_label"]["daily"] == row["arms"]["base"],
            "48-year gate receipt",
        )
        control = read_json(attempt / "control" / row["site"] / "run.json", checks["control"]["receipt"])
        case = read_json(attempt / "cases" / row["site"] / "case.json", checks["case"]["case"])
        verify(
            control["daily"] == checks["control"]["daily"]
            and control["final"] == checks["control"]["final"]
            and control["days"] == teacher.DAYS
            and control["initial_clock"] == teacher.CLOCK
            and control["last_clock"] == 876000
            and case["weather"] == checks["weather"]["receipt"]
            and case["initial"] == checks["case"]["initial"]
            and control["origin"]["case"] == checks["case"]["case"]
            and report["provenance"]["source"] == scripts(SOURCES),
            "verified base case and daily files",
        )
    return report, digest


def attempt_entry(trial, digest):
    return dict(
        attempt=trial["attempt"],
        sha256=digest,
        status=trial["status"],
        reason=trial["reason"],
        cost=trial["cost"],
        cost_complete=trial["cost_complete"],
    )


def site_report(output, row, selection, attempts, trial):
    report = dict(
        site=row["site"],
        rank=row["rank"],
        selection=selection,
        status=trial["status"],
        reason=trial["reason"],
        attempts=attempts,
        cost_complete=all(a["cost_complete"] for a in attempts),
        cost=dict(
            cpu_s=sum(a["cost"]["cpu_s"] for a in attempts),
            wall_s=sum(a["cost"]["wall_s"] for a in attempts),
            peak_mib=max(a["cost"]["peak_mib"] for a in attempts),
            bytes=sum(a["cost"]["bytes"] for a in attempts),
            entries=sum(a["cost"]["entries"] for a in attempts),
        ),
        checks=trial["checks"],
        physical_verified=trial["status"] == "admitted",
    )
    if report["physical_verified"]:
        report["input"] = attempt_path(output, row, trial["attempt"]).relative_to(output).as_posix()
    return report


def validate_site(output, row, selection, rehash=True):
    """Read a terminal site release. Hash all files by default before reuse."""
    site = output / "sites" / row["site"]
    report, digest = load_sealed(site, "site")
    attempts = report["attempts"]
    verify(
        1 <= len(attempts) <= MAX_ATTEMPTS
        and [a["attempt"] for a in attempts] == list(range(1, len(attempts) + 1))
        and all(a["status"] == "technical_failed" for a in attempts[:-1]),
        "attempt sequence",
    )
    for a in attempts:
        trial, actual = inspect_attempt(output, row, selection, a["attempt"], rehash)
        verify(a == attempt_entry(trial, actual), "attempt index")
    verify(report == site_report(output, row, selection, attempts, trial), "site terminal receipt")
    return report, digest


def run_site(args, row, selection, provenance):
    site = args.output / "sites" / row["site"]
    site.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(site):
        if (site / "site-complete.json").exists():
            return validate_site(args.output, row, selection)[0]
        attempts = []
        for number in range(1, MAX_ATTEMPTS + 1):
            path = attempt_path(args.output, row, number)
            if not path.exists():
                execute(args, row, selection, number, provenance)
            elif not (path / "attempt-complete.json").exists():
                unfinished(args.output, row, selection, number)
            trial, digest = inspect_attempt(args.output, row, selection, number, True)
            attempts.append(attempt_entry(trial, digest))
            if trial["status"] != "technical_failed":
                break
        report = site_report(args.output, row, selection, attempts, trial)
        receipt = publish(site, "site", report)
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
            verify(args.site in plan["order"][1:], "only preselected remaining reference site")
            row = next(r for r in rows if r["site"] == args.site)
            report = run_site(args, row, selection, provenance)
        elif args.phase == "finalize":
            report = summary(args.output, rows, selection)
            publish(args.output, "reference", report)
        else:
            report, _ = load_sealed(args.output, "reference")
            verify(summary(args.output, rows, selection) == report, "final receipt readback")
    print(args.phase, report.get("counts", report.get("status")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "continue", "finalize", "audit"), required=True)
    parser.add_argument("--site")
    parser.add_argument("--cpu", type=int, choices=CPUS, required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--selection", required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    verify(args.root == DATA_ROOT.resolve(), "bridge data root")
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    verify(proc.cpu_affinity() == [args.cpu], "CPU pin")
    args.output = args.root / roster.OUTPUT
    args.cache = ROOT / "tmp/bridge_reference/cache" / str(args.cpu)
    supervise(args)
