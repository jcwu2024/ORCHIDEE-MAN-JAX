"""Run the six frozen new long Teacher sites in CPU6 isolated attempts."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import psutil

# ruff: noqa: E402
CPU = 6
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
    psutil.Process().cpu_affinity([CPU])

import numpy as np

from . import archive_panel, compact_driver, compact_package, compact_run, daily_fit, long_panel
from . import scale2_long as labels
from . import scale2_roster as roster
from .compact_audit import check_file, read_json, sha
from .confirm_inputs import supervisor_lock, worktree_identity
from .delivery_capture import verify
from .expand_teacher import compare_metric, files, load_sealed, publish, verify_files
from .fit_water import scripts

ROOT = Path(__file__).resolve().parents[2]
PHYSICS = long_panel.PHYSICS
START = 1963
CLOCK = 35040
DAYS = 48 * 365
YEARS = tuple(range(1963, 2011))
MAX_ATTEMPTS = 2
TERMINAL = ("admitted", "physical_failed", "technical_failed")
SOURCES = tuple(
    dict.fromkeys(
        (
            *compact_package.SOURCES,
            *archive_panel.WEATHER_SOURCE,
            "compact_run",
            "compact_audit",
            "daily_fit",
            "daily_labels",
            "daily_joint",
            "daily_boundary",
            "panel_labels",
            "long_panel",
            "long_labels",
            "long_fit",
            "shared_data",
            "expand_teacher",
            "confirm_inputs",
            "scale2_roster",
            "scale2_long",
            "scale2_teacher",
        )
    )
)


def plan_contract(args, create):
    if create:
        proposed = roster.design(args.root)
        verify(roster.TABLE.read_text(encoding="utf8") == roster.tsv(proposed), "frozen weather candidate table")
        system = worktree_identity()
        verify(
            not subprocess.check_output(["git", "status", "--porcelain", "--", "jax_orchidee"], cwd=ROOT),
            "physical source local modification",
        )
        proposed.update(identity=system, source=scripts(SOURCES), table=sha(roster.TABLE), cpu=CPU)
        if (args.output / "selection-complete.json").exists():
            plan, digest = load_sealed(args.output, "selection")
            verify(
                all(plan[k] == v for k, v in proposed.items() if k != "identity"), "candidate plan or source changed"
            )
        else:
            verify(not (args.output / "sites").exists(), "unsealed long output")
            digest = publish(args.output, "selection", proposed)
            plan = proposed
    else:
        plan, digest = load_sealed(args.output, "selection")
    verify(
        plan["source"] == scripts(SOURCES)
        and plan["physics"] == PHYSICS
        and plan["cpu"] == CPU
        and plan["table"] == sha(roster.TABLE)
        and len(plan["order"]) == roster.COUNT,
        "long round selection identity",
    )
    verify(
        not set(plan["order"]) & set(roster.EXCLUDED_LONG) and len(set(plan["order"])) == roster.COUNT,
        "no repeated or original long site",
    )
    rows = {r["site"]: r for r in plan["candidates"] if r["rank"]}
    verify([rows[s]["rank"] for s in plan["order"]] == list(range(1, roster.COUNT + 1)), "frozen rank order")
    return plan, digest, [rows[s] for s in plan["order"]]


def attempt_path(output, row, number):
    verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", row["site"]) is not None and 1 <= number <= MAX_ATTEMPTS, "attempt path")
    return output / "sites" / row["site"] / f"attempt-{number:02d}"


def old_case(args, row):
    site = row["site"]
    panel = args.root / roster.OLD
    receipt = read_json(panel / "receipts" / f"{site}.json", row["case_receipt"])
    verify(
        receipt["site"] == site
        and receipt["status"] == "admitted"
        and receipt["group"] == "train"
        and receipt["case_sha256"] == row["case"]
        and receipt["selection_sha256"] == roster.expand_selection.ORIGINAL_SHA,
        "original training admission",
    )
    old = read_json(panel / "cases" / site / "case.json", row["case"])
    bundle = panel / "bundles" / site
    m = read_json(bundle / "manifest.json", row["bundle"])
    verify(
        m == old["bundle"]
        and m["site_code"] == m["start"]["site"] == site
        and m["format"] == 1
        and m["mode"] == m["name"] == "control"
        and "weights" not in m
        and m["physics"] == PHYSICS
        and m["start"]["year"] == START
        and m["start"]["initial_clock"] == CLOCK,
        "native long restart",
    )
    check_file(bundle / "start.pkl", m["start"]["checkpoint_sha256"])
    check_file(bundle / "used_run.def", m["deck"])
    check_file(args.root / "configs/orchidee_man_250919.yaml", m["config"])
    check_file(panel / "cases" / site / "initial.npz", row["initial"])
    old_label = read_json(panel / "label-receipts" / f"{site}.json", row["label_receipt"])
    verify(
        old_label["status"] == "admitted"
        and old_label["run_sha256"] == row["label_run"]
        and old_label["arms"] == row["arms"]
        and old_label["case_receipt_sha256"] == row["case_receipt"],
        "ordinary reference label receipt",
    )
    return bundle, m, old


def weather_check(args, row, attempt):
    site = row["site"]
    _, bundle, old = old_case(args, row)
    source = args.root / roster.OLD / "cases" / site / "weather"
    dest = attempt / "weather" / site
    reference = read_json(source / "run.json", row["weather"])
    new = read_json(dest / "run.json")
    key = {k: bundle[k] for k in ("physics", "deck", "config", "start")}
    verify(
        new["format"] == reference["format"] == 1
        and new["inputs"] == reference["inputs"] == key
        and new["source"] == reference["source"] == scripts(archive_panel.WEATHER_SOURCE)
        and new["checks"] == reference["checks"] == old["checks"],
        "weather identity",
    )
    verify(
        reference["counts"] == [365] * 6
        and new["counts"] == [365] * 48
        and new["years"][:6] == reference["years"]
        and len(new["years"]) == 48,
        "annual weather prefix",
    )
    a = long_panel.read_checked(source / "atmosphere.npz", row["atmosphere"])
    b = long_panel.read_checked(dest / "atmosphere.npz", new["forcing"])
    verify(set(a) == set(b), "weather field set")
    comparison = {}
    for k, values in a.items():
        v = b[k]
        if k not in ("salinity", "tide_height"):
            verify(len(values) == roster.DAYS and len(v) == DAYS, "weather day count")
            v = v[: roster.DAYS]
        comparison[k] = long_panel.field_report(values, v, atol=0.0)
    summary = long_panel.summarize_fields(comparison)
    verify(summary["pass_all"], "weather prefix parity")
    compact_driver.validate(b, [365] * 48, CLOCK)
    archive_panel.verify_first_fields(b, new["years"])
    for i, (year, r) in enumerate(zip(YEARS, new["years"], strict=True)):
        verify(
            r["year"] == year
            and r["days"] == 365
            and r["first"] == CLOCK + 365 * 48 * i + 1
            and r["last"] == CLOCK + 365 * 48 * (i + 1)
            and np.all(b["ccanopy"][365 * i : 365 * (i + 1)] == r["co2"])
            and Path(r["forcing_path"]).resolve() == (args.root / f"data/forcing/cruncep_twodeg_{year}.nc").resolve()
            and re.fullmatch(r"[a-f0-9]{64}", r["forcing_sha256"]) is not None,
            "annual native forcing origin",
        )
    check_file(dest / "used_run.def", bundle["deck"])
    return dict(
        **summary,
        receipt=sha(dest / "run.json"),
        atmosphere=new["forcing"],
        old_weather=row["weather"],
        old_atmosphere=row["atmosphere"],
        days=DAYS,
        last_clock=876000,
        minimum_air_K=float(b["temp_air"].min()),
    )


def case_check(args, row, attempt, weather):
    site = row["site"]
    _, bundle, old = old_case(args, row)
    source = args.root / roster.OLD / "cases" / site
    dest = attempt / "cases" / site
    meta = read_json(dest / "case.json")
    for k in ("format", "bundle", "native_manifest", "checks", "source"):
        verify(meta[k] == old[k], f"exact case metadata {k}")
    verify(
        meta["source"] == scripts(compact_package.SOURCES)
        and meta["bundle"] == bundle
        and meta["native_manifest"] == row["bundle"]
        and meta["weather"] == weather["receipt"],
        "long numeric case lineage",
    )
    check_file(dest / "used_run.def", bundle["deck"])
    check_file(dest / "weather/run.json", weather["receipt"])
    check_file(dest / "weather/atmosphere.npz", weather["atmosphere"])
    a = long_panel.read_checked(source / "initial.npz", row["initial"])
    b = long_panel.read_checked(dest / "initial.npz", meta["initial"])
    verify(set(a) == set(b), "initial packet field set")
    summary = long_panel.summarize_fields({k: long_panel.field_report(a[k], b[k], atol=0.0) for k in a})
    verify(
        summary["pass_all"] and int(b["column.clock"]) == CLOCK and int(b["site.heat.njsc"].item()) == 2,
        "exact initial numeric packet",
    )
    np.testing.assert_array_equal(b["params"], bundle["start"]["parameter_readback"])
    export = read_json(dest / "export.json")
    verify(export["case"] == sha(dest / "case.json") and export["days"] == DAYS, "ordinary package readback")
    return dict(
        **summary,
        case=export["case"],
        initial=meta["initial"],
        weather=meta["weather"],
        bundle=row["bundle"],
        old_case=row["case"],
        old_initial=row["initial"],
    )


def base_check(args, row, attempt, case):
    site = row["site"]
    _, bundle, old = old_case(args, row)
    folder = attempt / "control" / site
    new = read_json(folder / "run.json")
    meta = read_json(attempt / "cases" / site / "case.json", case["case"])
    verify(
        new["format"] == 1
        and new["contract"]["mode"] == new["origin"]["mode"] == "control"
        and new["origin"]["case"] == new["contract"]["case"] == case["case"]
        and new["origin"]["bundle"] == bundle
        and new["origin"]["initial"] == meta["initial"]
        and new["origin"]["weather"] == meta["weather"]
        and new["multipliers"] == [1.0] * 4,
        "48-year baseline origin and parameters",
    )
    verify(
        new["contract"]["parameters"]
        == dict(zip(compact_run.PARAMS, bundle["start"]["parameter_readback"], strict=True))
        and new["offset"] == 0
        and new["days"] == DAYS
        and new["initial_clock"] == CLOCK
        and new["last_clock"] == 876000
        and new["source"] == scripts(labels.SOURCE),
        "48-year original source clock",
    )
    old_labels = args.root / roster.OLD / "labels" / site
    old_run = read_json(old_labels / "run.json", row["label_run"])
    verify(
        old_run["origin"]["case"] == row["case"]
        and old_run["source"] == new["source"]
        and old_run["origin"]["bundle"] == bundle,
        "six-year original base lineage",
    )
    prefix = SimpleNamespace(end_clock=CLOCK + 48 * np.arange(1, roster.DAYS + 1))
    a, proof = daily_fit.labels(old_labels, old_run["origin"], "base", prefix)
    verify(
        proof["daily"] == row["arms"]["base"] and proof["parameters"] == bundle["start"]["parameter_readback"],
        "six-year base archive",
    )
    b = long_panel.read_checked(folder / "daily.npz", new["daily"])
    verify(set(b) <= set(a), "base daily source field set")
    result = long_panel.summarize_fields(
        {k: long_panel.field_report(a[k], v[: roster.DAYS], atol=long_panel.ATOL) for k, v in b.items()}
    )
    zero = long_panel.field_report(a["obs"][:, 0] == 0, b["obs"][: roster.DAYS, 0] == 0, atol=0.0)
    verify(result["pass_all"] and not zero["mismatch"], "six-year base parity")
    del a
    initial = compact_package.rebuild(
        long_panel.read_checked(attempt / "cases" / site / "initial.npz", meta["initial"])
    )["column"]
    final = compact_package.rebuild(long_panel.read_checked(folder / "final.npz", new["final"]))["column"]
    metrics = compact_run.audit(b, initial, final, 0, START)
    compare_metric(metrics, {k: new[k] for k in metrics}, "48-year original audit")
    for current, saved in zip(metrics["annual"], new["annual"], strict=True):
        verify(
            current["endpoint"] == saved["endpoint"] and current["zero_gpp"] == saved["zero_gpp"],
            "annual endpoint and zero-day exact",
        )
    verify(metrics["last_clock"] == 876000 and len(metrics["annual"]) == 48, "full 48-year base")
    return dict(
        pass_all=True,
        prefix=result,
        zero_gpp_gate=zero,
        receipt=sha(folder / "run.json"),
        daily=new["daily"],
        final=new["final"],
        last_clock=876000,
        closure=metrics["closure"],
        minimum_soil_K=metrics["min_soil_K"],
        zero_days=sum(r["zero_gpp"] for r in metrics["annual"]),
        annual=metrics["annual"],
        old_label=proof,
    )


def stage_spec(args, row, attempt, stage):
    site = row["site"]
    bundle = args.root / roster.OLD / "bundles" / site
    w, c, b = (attempt / k / site for k in ("weather", "cases", "control"))
    if stage == "weather":
        return (
            "compact_driver",
            ["--output", str(w), "--bundle", str(bundle), "--days", *(["365"] * 48)],
            w / "run.json",
        )
    if stage == "case":
        return "compact_package", ["--output", str(c), "--bundle", str(bundle), "--weather", str(w)], c / "export.json"
    if stage == "control":
        return (
            "compact_run",
            ["--output", str(b), "--case", str(c), "--days", str(DAYS), "--scale", "1", "1", "1", "1"],
            b / "run.json",
        )
    return (
        "scale2_teacher",
        ["--phase", "label-worker", "--site", site, "--attempt", str(int(attempt.name[-2:]))],
        attempt / "labels-result.json",
    )


def stage_child(args, row, attempt, stage):
    module, flags, marker = stage_spec(args, row, attempt, stage)
    required = ["--root", str(args.root)]
    if stage != "labels":
        required.extend(["--cache", str(args.cache), "--cpu", str(CPU)])
    command = [sys.executable, "-B", "-m", f"research.monthly_coarse_graining.{module}", *required, *flags]
    t = perf_counter()
    free = labels.long_labels.wait_memory() if stage == "labels" else long_panel.free_virtual_kib()
    while stage != "labels" and free <= long_panel.MIN_VIRTUAL_KIB:
        print(row["site"], stage, "waiting for free virtual memory", free, flush=True)
        sleep(20)
        free = long_panel.free_virtual_kib()
    log = attempt / (stage + ".log")
    with log.open("xb") as stream:
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=dict(os.environ, **ENV, PYTHONPATH=str(ROOT)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        proc = psutil.Process(child.pid)
        peak, used = 0.0, 0.0
        stopped = False
        try:
            while child.poll() is None:
                try:
                    peak = max(peak, proc.memory_info().peak_wset / 2**20)
                    times = proc.cpu_times()
                    used = max(used, times.user + times.system)
                    if peak > long_panel.PEAK_CAP / 2**20:
                        stopped = True
                        child.terminate()
                except psutil.NoSuchProcess:
                    pass
                sleep(1)
        except BaseException:
            child.terminate()
            child.wait()
            raise
    result = dict(
        stage=stage,
        command=command,
        returncode=child.returncode,
        peak_mib=peak,
        cpu_s=used,
        wall_s=perf_counter() - t,
        log_sha256=sha(log),
        log=log.name,
        free_virtual_kib=free,
    )
    if child.returncode != 0 or stopped or not marker.exists():
        tail = "\n".join(log.read_text(encoding="utf8", errors="replace").splitlines()[-18:])
        status = (
            "physical_failed" if not stopped and long_panel.failure_kind(tail) == "warm-domain" else "technical_failed"
        )
        result.update(status=status, reason=("4 GiB memory cap; " if stopped else "") + tail)
        if not result["reason"]:
            result["reason"] = f"{stage} exited {child.returncode} without terminal receipt"
    else:
        meta = load_sealed(attempt, "labels-result")[0] if stage == "labels" else read_json(marker)
        result.update(
            artifact=sha(marker),
            peak_mib=max(peak, meta.get("peak_mib", 0.0)),
            cpu_s=max(used, meta.get("cpu_s", 0.0)),
            status="admitted",
            reason=None,
        )
        if stage == "labels":
            result.update(status=meta["status"], reason=meta["reason"])
    publish(attempt, stage + "-measurement", result)
    print(row["site"], stage, result["status"], result["cpu_s"], result["reason"], flush=True)
    return result


def attempt_report(args, row, selection, number, attempt, stages, status, reason, checks):
    inventory = files(attempt)
    arm_status = {name: "not_attempted" for name in labels.ARMS}
    if (attempt / "labels-result-complete.json").exists():
        label_result, _ = load_sealed(attempt, "labels-result")
        arm_status.update(label_result["arm_status"])
    result = dict(
        site=row["site"],
        rank=row["rank"],
        selection=selection,
        attempt=number,
        status=status,
        reason=reason,
        stages=stages,
        checks=checks,
        files=inventory,
        arm_status=arm_status,
        cost=dict(
            cpu_s=sum(s.get("cpu_s", 0.0) for s in stages),
            wall_s=sum(s.get("wall_s", 0.0) for s in stages),
            peak_mib=max((s.get("peak_mib", 0.0) for s in stages), default=0.0),
            bytes=sum(r["bytes"] for r in inventory.values()),
            entries=len(inventory),
        ),
        cost_complete=bool(stages) and all(s.get("returncode", 0) == 0 for s in stages),
    )
    publish(attempt, "attempt", result)
    return result


def execute(args, row, selection, number):
    attempt = attempt_path(args.output, row, number)
    attempt.mkdir(parents=True, exist_ok=False)
    publish(
        attempt,
        "start",
        dict(site=row["site"], rank=row["rank"], selection=selection, attempt=number, source=scripts(SOURCES)),
    )
    stages, checks = [], {}
    status, reason = "admitted", None
    old_case(args, row)
    for stage in ("weather", "case", "control", "labels"):
        measurement = stage_child(args, row, attempt, stage)
        stages.append(measurement)
        status, reason = measurement["status"], measurement["reason"]
        if status != "admitted":
            break
        start, cpu = perf_counter(), process_time()
        try:
            if stage == "weather":
                checks["weather"] = weather_check(args, row, attempt)
            elif stage == "case":
                checks["case"] = case_check(args, row, attempt, checks["weather"])
            elif stage == "control":
                checks["control"] = base_check(args, row, attempt, checks["case"])
                publish(attempt, "physical", checks)
            else:
                checks["labels"] = labels.validate_labels(attempt, row, checks["case"], checks["control"])
        except Exception as exc:
            status, reason = "technical_failed", f"{stage} verification: {type(exc).__name__}: {exc}"
        stages.append(
            dict(
                stage=stage + "-verification",
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - start,
                peak_mib=psutil.Process().memory_info().peak_wset / 2**20,
            )
        )
        if status != "admitted":
            break
    return attempt_report(args, row, selection, number, attempt, stages, status, reason, checks)


def worker(args):
    _, selection, rows = plan_contract(args, False)
    (row,) = [r for r in rows if r["site"] == args.site]
    attempt = attempt_path(args.output, row, args.attempt)
    start, _ = load_sealed(attempt, "start")
    verify(
        start
        == dict(site=row["site"], rank=row["rank"], selection=selection, attempt=args.attempt, source=scripts(SOURCES)),
        "worker attempt identity",
    )
    checks, _ = load_sealed(attempt, "physical")
    verify(checks["case"]["pass_all"] and checks["control"]["pass_all"], "confirmed 48-year base")
    result = labels.label_site(args, row, attempt, checks["case"], checks["control"])
    publish(attempt, "labels-result", result)


def inspect_attempt(output, row, selection, number, rehash):
    folder = attempt_path(output, row, number)
    report, digest = load_sealed(folder, "attempt")
    verify(
        report["site"] == row["site"]
        and report["rank"] == row["rank"]
        and report["attempt"] == number
        and report["selection"] == selection
        and report["status"] in TERMINAL,
        "sealed attempt identity",
    )
    if rehash:
        verify_files(folder, report["files"])
    if report["status"] == "admitted":
        checks, _ = load_sealed(folder, "physical")
        verify(all(checks[k] == report["checks"][k] for k in ("weather", "case", "control")), "physical report changed")
        expected = labels.validate_labels(folder, row, checks["case"], checks["control"], rehash=rehash)
        verify(expected == report["checks"]["labels"], "admitted labels changed")
    return report, digest


def unfinished(args, row, selection, number, attempt):
    if (attempt / "attempt.json").exists():
        report = read_json(attempt / "attempt.json")
        verify_files(attempt, report["files"])
        publish(attempt, "attempt", report)
    else:
        stages = []
        for key in ("weather", "case", "control", "labels"):
            if (attempt / (key + "-measurement-complete.json")).exists():
                stages.append(load_sealed(attempt, key + "-measurement")[0])
        stages.append(dict(stage="interrupted", returncode=-1))
        attempt_report(
            args,
            row,
            selection,
            number,
            attempt,
            stages,
            "technical_failed",
            "interrupted supervisor or worker; preserve all files and retry same input",
            {},
        )


def validate_site(output, row, selection, rehash=True):
    path = output / "sites" / row["site"]
    report, digest = load_sealed(path, "site")
    verify(
        report["site"] == row["site"] and report["rank"] == row["rank"] and report["selection"] == selection,
        "long site identity",
    )
    attempts = report["attempts"]
    verify(
        [r["attempt"] for r in attempts] == list(range(1, len(attempts) + 1))
        and 1 <= len(attempts) <= MAX_ATTEMPTS
        and all(r["status"] == "technical_failed" for r in attempts[:-1]),
        "attempt order",
    )
    for a in attempts:
        trial, actual = inspect_attempt(output, row, selection, a["attempt"], rehash)
        verify(
            a
            == dict(
                attempt=trial["attempt"],
                sha256=actual,
                status=trial["status"],
                reason=trial["reason"],
                cost=trial["cost"],
                cost_complete=trial["cost_complete"],
            ),
            "site attempt index",
        )
    verify(
        report["status"] == trial["status"]
        and report["reason"] == trial["reason"]
        and report["arm_status"] == trial["arm_status"]
        and report["physical_verified"] == ("control" in trial["checks"]),
        "site terminal status",
    )
    if report["status"] == "admitted":
        folder = attempt_path(output, row, trial["attempt"])
        verify(
            report["input"] == folder.relative_to(output).as_posix()
            and report["training"] == trial["checks"]["labels"],
            "portable long training identity",
        )
    return report, digest


def site(args, row, selection):
    path = args.output / "sites" / row["site"]
    if (path / "site-complete.json").exists():
        return validate_site(args.output, row, selection)[0]
    attempts = []
    for number in range(1, MAX_ATTEMPTS + 1):
        attempt = attempt_path(args.output, row, number)
        if not attempt.exists():
            execute(args, row, selection, number)
        elif not (attempt / "attempt-complete.json").exists():
            unfinished(args, row, selection, number, attempt)
        trial, digest = inspect_attempt(args.output, row, selection, number, True)
        attempts.append(
            dict(
                attempt=number,
                sha256=digest,
                status=trial["status"],
                reason=trial["reason"],
                cost=trial["cost"],
                cost_complete=trial["cost_complete"],
            )
        )
        if trial["status"] != "technical_failed":
            break
    report = dict(
        site=row["site"],
        rank=row["rank"],
        selection=selection,
        status=trial["status"],
        reason=trial["reason"],
        attempts=attempts,
        arm_status=trial["arm_status"],
        physical_verified="control" in trial["checks"],
        cost_complete=all(a["cost_complete"] for a in attempts),
        cost=dict(
            cpu_s=sum(a["cost"]["cpu_s"] for a in attempts),
            wall_s=sum(a["cost"]["wall_s"] for a in attempts),
            peak_mib=max(a["cost"]["peak_mib"] for a in attempts),
            bytes=sum(a["cost"]["bytes"] for a in attempts),
            entries=sum(a["cost"]["entries"] for a in attempts),
        ),
    )
    if report["status"] == "admitted":
        report.update(input=attempt.relative_to(args.output).as_posix(), training=trial["checks"]["labels"])
    publish(path, "site", report)
    print(row["site"], "terminal", report["status"], report["cost"], flush=True)
    return report


def summary(output, rows, selection, rehash=False):
    entries = []
    for row in rows:
        item, digest = validate_site(output, row, selection, rehash)
        entries.append(dict(**item, receipt_sha256=digest))
    return dict(
        selection=selection,
        denominator=len(rows),
        rows=entries,
        counts={s: sum(r["status"] == s for r in entries) for s in TERMINAL},
        admitted_arms=sum(len(r.get("training", {}).get("arms", {})) for r in entries),
        physical_verified=sum(r["physical_verified"] for r in entries),
        arm_counts={
            s: sum(v == s for r in entries for v in r["arm_status"].values())
            for s in ("admitted", "physical_failed", "technical_failed", "not_attempted")
        },
        planned_arms=len(rows) * 5,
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
    args.output.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(args.output):
        _, selection, rows = plan_contract(args, True)
        if args.phase == "pilot":
            site(args, rows[0], selection)
            report = summary(args.output, rows[:1], selection, True)
            report["ready"] = report["counts"]["technical_failed"] == 0
            publish(args.output, "pilot", report)
        else:
            pilot, pilot_hash = load_sealed(args.output, "pilot")
            verify(
                pilot["ready"]
                and all(pilot[k] == v for k, v in summary(args.output, rows[:1], selection, True).items()),
                "confirmed pilot required",
            )
            if args.phase == "continue":
                for row in rows[1:]:
                    site(args, row, selection)
                report = summary(args.output, rows, selection)
                report["pilot"] = pilot_hash
                publish(args.output, "long-ext", report)
            else:
                report, _ = load_sealed(args.output, "long-ext")
                verify(
                    all(report[k] == v for k, v in summary(args.output, rows, selection, True).items()),
                    "final readback",
                )
        print("long", args.phase, report["counts"], report["costs"], flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "continue", "audit", "label-worker"), required=True)
    parser.add_argument("--site")
    parser.add_argument("--attempt", type=int)
    args = parser.parse_args()
    args.root = args.root.resolve()
    verify(args.root == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "long dataset root")
    args.output = args.root / roster.OUTPUT
    args.cache = ROOT / "tmp/scale2/teacher"
    args.cpu = CPU
    return args


if __name__ == "__main__":
    args = options()
    if args.phase == "label-worker":
        worker(args)
    else:
        supervise(args)
