"""Extend every signed confirmation input from its 1962 restart to 2010."""

import argparse
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import archive_panel, compact_driver, compact_package, confirm_inputs, long_panel
from .compact_audit import check_file, npz, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

SELECTION = "3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6"
INPUTS = "3fee8dffe27ae9315044a42b0fae5f9a7d1dea7d261e1c8953f237581d9cf9a4"
PHYSICS = confirm_inputs.PHYSICS
WORKTREE = confirm_inputs.WORKTREE
YEARS = tuple(range(1963, 2011))
COUNTS = [365] * len(YEARS)
DAYS = sum(COUNTS)
CLOCK = archive_panel.CLOCK
LAST_CLOCK = CLOCK + 48 * DAYS
PREFIX = sum(archive_panel.COUNTS)
CPUS = (2, 8)
TERMINAL = confirm_inputs.TERMINAL
MIN_VIRTUAL_KIB = 9 * 1024**2
PEAK_CAP = int(4.5 * 2**30)
CO2_FILE = "data/INPUTDIR_ZZ/global_co2_ann_1700_2017.txt"
SOURCES = tuple(
    dict.fromkeys(
        (
            *compact_package.SOURCES,
            "archive_panel",
            "compact_audit",
            "confirm_inputs",
            "confirm_protocol",
            "long_panel",
            "forward_inputs",
        )
    )
)


class Parent(NamedTuple):
    panel: Path
    root: Path
    selection: str
    inputs: str
    rows: list
    report: dict
    startup: dict
    forcing: dict


class Origin(NamedTuple):
    row: dict
    receipt: dict
    manifest: dict | None
    provenance: dict


def signed_parent(panel, selection_sha, inputs_sha):
    """Check both fixed SHA anchors before accessing station inputs."""
    panel = panel.resolve()
    plan = read_json(panel / "selection.json", selection_sha)
    verify(read_json(panel / "selection-complete.json")["run"] == selection_sha, "selection completion receipt")
    report = read_json(panel / "inputs.json", inputs_sha)
    verify(read_json(panel / "inputs-complete.json") == dict(run=inputs_sha), "signed confirmation inputs required")
    rows = confirm_inputs.ordered_rows(plan)
    order = [r["site"] for r in rows]
    verify(
        plan["physics"] == PHYSICS
        and report["selection"] == selection_sha
        and report["complete"] is True
        and list(report["receipts"]) == list(report["bundle_receipts"]) == list(report["records"]) == order,
        "fixed confirmation denominator and parent identity",
    )
    statuses = [report["records"][s]["status"] for s in order]
    verify(
        all(s in TERMINAL for s in statuses) and report["counts"] == {s: statuses.count(s) for s in TERMINAL},
        "parent terminal denominator",
    )
    startup = read_json(panel / "inputs-start.json", report["startup"])
    root = Path(plan["root"]).resolve()
    verify(
        startup["selection"] == selection_sha
        and startup["physics"] == PHYSICS
        and Path(startup["root"]).resolve() == root
        and Path(startup["panel"]).resolve() == panel
        and startup["forcing"] == report["forcing"],
        "parent input startup contract",
    )
    forcing = read_json(panel / "receipts/forcing.json", startup["forcing"])
    return Parent(panel, root, selection_sha, inputs_sha, rows, report, startup, forcing)


def parent_inputs(panel):
    return signed_parent(Path(panel), SELECTION, INPUTS)


def shard_rows(rows, shard, stop_after=None):
    verify(shard in (0, 1), "fixed confirmation shard")
    sites = rows[shard::2]
    verify(len(rows) == 16 and len(sites) == 8, "fixed 16-site denominator")
    verify(stop_after is None or 1 <= stop_after <= len(sites), "invalid shard stop limit")
    return sites[:stop_after]


def check_parent_site(parent, site):
    """Reuse the confirmed six-year admission and verify its signed site hashes."""
    row = next((r for r in parent.rows if r["site"] == site), None)
    verify(row is not None, "site outside frozen second confirmation")
    receipt, digest = confirm_inputs.checked_case(parent.panel, row, parent.selection, parent.startup)
    bundle, bundle_digest = confirm_inputs.checked_bundle(parent.panel, row, parent.selection, parent.startup)
    verify(
        digest == parent.report["receipts"][site] == parent.report["records"][site]["digest"]
        and bundle_digest == parent.report["bundle_receipts"][site]
        and receipt["status"] == parent.report["records"][site]["status"],
        "signed six-year station lineage",
    )
    manifest = None
    if bundle["status"] == "admitted":
        manifest = read_json(parent.panel / "bundles" / site / "manifest.json", bundle["manifest_sha256"])
    provenance = dict(
        site=site,
        selection=parent.selection,
        inputs=parent.inputs,
        parent_receipt=digest,
        bundle_receipt=bundle_digest,
        native_manifest=bundle.get("manifest_sha256"),
        parent_case=receipt.get("case_sha256"),
        physics=PHYSICS,
        years=len(YEARS),
        days=DAYS,
        initial_clock=CLOCK,
        last_clock=LAST_CLOCK,
    )
    return Origin(row, receipt, manifest, provenance)


def source_files(parent):
    """Bind stable source files around each public run; the driver hashes each annual forcing."""
    root = parent.root
    years = {str(y): archive_panel.signature(root / f"data/forcing/cruncep_twodeg_{y}.nc") for y in YEARS}
    config = archive_panel.signature(root / "configs/orchidee_man_250919.yaml")
    check_file(root / "configs/orchidee_man_250919.yaml", parent.startup["config"])
    for year in archive_panel.YEARS:
        actual = years[str(year)]
        verify(
            all(parent.forcing["years"][str(year)][k] == v for k, v in actual.items()),
            "original six-year forcing file changed",
        )
    verify(all(parent.forcing["config"][k] == v for k, v in config.items()), "original configuration changed")
    co2 = archive_panel.stable_file(root / CO2_FILE)
    # Independently read the selected annual entries from the same original text
    # used by driver.domain._read_annual_co2_cached (domain.py 1266–1286).
    values = {}
    for line in (root / CO2_FILE).read_text(encoding="utf8").splitlines():
        parts = line.split()
        if parts and int(parts[0]) in YEARS:
            year = parts[0]
            verify(year not in values, "duplicate annual CO2")
            values[year] = float(parts[1])
    verify(
        set(values) == set(years) and all(np.isfinite(v) and v > 0 for v in values.values()),
        "original annual CO2 interval",
    )
    archive_panel.stable_file(root / CO2_FILE, co2)
    return dict(years=years, config=config, co2=co2, annual_co2=values)


def verify_weather_arrays(reference, candidate, annual, counts):
    """Exact original prefix, full native clock, warm-domain and first-day SHA checks."""
    expected_fields = set(archive_panel.FIRST_FIELDS) | {"istp", "new_year"}
    verify(set(reference) == set(candidate) == expected_fields, "atmosphere field set")
    total = sum(counts)
    prefix = len(reference["new_year"])
    verify(0 < prefix <= total and prefix % 365 == 0, "complete annual prefix")
    # Reuse the driver's admission, including its positivity, finiteness,
    # clock, snow and static auxiliary checks.
    days = compact_driver.validate(candidate, counts, CLOCK)
    comparisons = {}
    for name, old in reference.items():
        new = candidate[name]
        if name not in ("salinity", "tide_height"):
            verify(len(old) == prefix and len(new) == total, f"atmosphere interval: {name}")
            new = new[:prefix]
        comparisons[name] = long_panel.field_report(old, new, atol=0.0)
    comparison = long_panel.summarize_fields(comparisons)
    verify(comparison["pass_all"], "six-year atmospheric prefix differs")
    archive_panel.verify_first_fields(candidate, annual)
    offset = 0
    for count, item in zip(counts, annual, strict=True):
        verify(np.all(candidate["ccanopy"][offset : offset + count] == item["co2"]), "annual CO2 readback")
        offset += count
    verify(int(days.end_clock[-1]) == CLOCK + 48 * total, "complete weather endpoint")
    return dict(
        **comparison,
        prefix_days=prefix,
        days=total,
        first_clock=CLOCK + 1,
        last_clock=int(days.end_clock[-1]),
        minimum_air_K=float(candidate["temp_air"].min()),
    )


def verify_weather(parent, origin, folder, sources):
    site, manifest = origin.row["site"], origin.manifest
    old_folder = parent.panel / "cases" / site / "weather"
    old = read_json(old_folder / "run.json", origin.receipt["weather_sha256"])
    new = read_json(folder / "run.json")
    key = {k: manifest[k] for k in ("physics", "deck", "config", "start")}
    verify(
        new["format"] == old["format"] == 1
        and new["inputs"] == old["inputs"] == key
        and new["source"] == old["source"]
        and new["checks"] == old["checks"]
        and new["physics"] == PHYSICS
        and new["runtime"]["source_sha256"] == manifest["package"]
        and new["runtime"]["backend"] == "cpu"
        and new["runtime"]["x64"],
        "weather physics, inputs or source changed",
    )
    verify(
        old["counts"] == archive_panel.COUNTS
        and new["counts"] == COUNTS
        and new["years"][:6] == old["years"]
        and len(new["years"]) == len(YEARS),
        "48-year schedule and exact six-year annual provenance",
    )
    verify(new["years"][0]["forcing_sha256"] == manifest["start"]["forcing_sha256"], "original first forcing")
    for i, (year, item) in enumerate(zip(YEARS, new["years"], strict=True)):
        verify(
            item["year"] == year
            and item["days"] == 365
            and item["first"] == CLOCK + 365 * 48 * i + 1
            and item["last"] == CLOCK + 365 * 48 * (i + 1)
            and Path(item["forcing_path"]).resolve() == Path(sources["years"][str(year)]["path"]).resolve()
            and re.fullmatch(r"[0-9a-f]{64}", item["forcing_sha256"])
            and item["co2"] == sources["annual_co2"][str(year)],
            "annual source clock, forcing digest or original CO2",
        )
    check_file(folder / "used_run.def", manifest["deck"])
    reference = npz(old_folder / "atmosphere.npz", old["forcing"])
    candidate = npz(folder / "atmosphere.npz", new["forcing"])
    result = verify_weather_arrays(reference, candidate, new["years"], COUNTS)
    verify(
        result["prefix_days"] == PREFIX and result["days"] == DAYS and result["last_clock"] == LAST_CLOCK,
        "fixed complete interval",
    )
    return dict(
        **result,
        old_receipt=origin.receipt["weather_sha256"],
        new_receipt=sha(folder / "run.json"),
        old_forcing=old["forcing"],
        new_forcing=new["forcing"],
        annual=new["years"],
    )


def verify_case(parent, origin, folder, weather, weather_report):
    site, manifest = origin.row["site"], origin.manifest
    old_folder = parent.panel / "cases" / site
    old = read_json(old_folder / "case.json", origin.receipt["case_sha256"])
    new = read_json(folder / "case.json")
    for key in ("format", "bundle", "native_manifest", "checks", "source"):
        verify(old[key] == new[key], f"case metadata changed: {key}")
    verify(
        new["bundle"] == manifest
        and new["native_manifest"] == origin.provenance["native_manifest"]
        and new["physics"] == PHYSICS
        and new["runtime"]["source_sha256"] == manifest["package"]
        and new["runtime"]["backend"] == "cpu"
        and new["runtime"]["x64"],
        "native restart or runtime identity",
    )
    verify(not (folder / "weights.npz").exists(), "physical-only numeric input")
    check_file(folder / "used_run.def", manifest["deck"])
    reference = npz(old_folder / "initial.npz", old["initial"])
    candidate = npz(folder / "initial.npz", new["initial"])
    verify(set(reference) == set(candidate), "initial field set changed")
    comparison = long_panel.summarize_fields(
        {k: long_panel.field_report(reference[k], candidate[k], atol=0.0) for k in reference}
    )
    verify(comparison["pass_all"], "initial numeric tree differs")
    np.testing.assert_array_equal(candidate["params"], manifest["start"]["parameter_readback"])
    verify(
        int(candidate["column.clock"]) == CLOCK and int(candidate["site.heat.njsc"].item()) == 2,
        "initial clock and soil texture",
    )
    np.testing.assert_array_equal(candidate["site.arjv"], new["checks"]["arjv"])
    met = read_json(weather / "run.json", weather_report["new_receipt"])
    verify(
        met["forcing"] == weather_report["new_forcing"] and new["weather"] == weather_report["new_receipt"],
        "embedded weather lineage",
    )
    check_file(folder / "weather/run.json", new["weather"])
    check_file(folder / "weather/atmosphere.npz", met["forcing"])
    export = read_json(folder / "export.json")
    case_sha = sha(folder / "case.json")
    verify(
        export["case"] == case_sha and export["days"] == DAYS and export["fields"] == len(candidate),
        "completed public numeric package readback",
    )
    return dict(
        **comparison,
        case=case_sha,
        old_case=origin.receipt["case_sha256"],
        initial=new["initial"],
        weather=new["weather"],
        atmosphere=met["forcing"],
        deck=manifest["deck"],
        export=sha(folder / "export.json"),
        parameters=manifest["start"]["parameter_readback"],
        arjv=new["checks"]["arjv"],
    )


def utc():
    return datetime.now(timezone.utc).isoformat()


def stage_paths(output, site, stage):
    verify(stage in ("weather", "case"), "unknown input stage")
    folder = output / ("weather" if stage == "weather" else "cases") / site
    return folder, output / "attempts" / f"{site}-{stage}.json", output / "logs" / f"{site}-{stage}.log"


def marker_for(stage):
    return "run.json" if stage == "weather" else "export.json"


def failure_status(text):
    """Only the explicit original warm-domain rejection is a physical exclusion."""
    last = next((s.strip() for s in reversed(text.splitlines()) if s.strip()), "")
    error = last.partition(":")[0]
    native_rejection = error in ("ValueError", "AssertionError") or error.endswith("JaxRuntimeError")
    return (
        "excluded" if native_rejection and any(message in last for message in long_panel.DOMAIN_MESSAGES) else "failed"
    )


class StageFailure(RuntimeError):
    def __init__(self, stage, status, reason):
        super().__init__(reason)
        self.stage, self.status = stage, status


def free_virtual_kib():
    return int(
        subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
    )


def wait_memory(site, stage):
    while True:
        free = free_virtual_kib()
        if free > MIN_VIRTUAL_KIB:
            return free
        print(site, stage, "waiting for available virtual memory", free, "KiB", flush=True)
        time.sleep(20)


def stage_identity(origin, source, stage):
    return dict(**origin.provenance, source=source, stage=stage)


def checked_stage(output, site, stage, identity, digest=None):
    folder, path, log = stage_paths(output, site, stage)
    record = read_json(path, digest)
    verify(all(record[k] == v for k, v in identity.items()), "stage source contract changed")
    verify(Path(record["directory"]).resolve() == folder.resolve(), "stage output path")
    verify(record["status"] in ("running", "complete", "excluded", "failed"), "stage state")
    if record["status"] != "running" and "log_sha256" in record:
        check_file(log, record["log_sha256"])
    if record["status"] == "complete":
        verify(
            record["exit_code"] == 0 and record["peak_mib"] <= PEAK_CAP / 2**20 and "log_sha256" in record,
            "completed stage execution contract",
        )
        meta = read_json(folder / marker_for(stage), record["artifact"])
        verify(meta["peak_mib"] <= PEAK_CAP / 2**20, "public stage memory cap")
        actual = meta if stage == "weather" else read_json(folder / "case.json", meta["case"])
        verify(
            record["cpu"] in CPUS
            and record["cpu"] == actual["cpu"]
            and actual["physics"] == PHYSICS
            and actual["backend"] == "cpu"
            and actual["precision"] == "float64"
            and Path(actual["module"]).resolve() == WORKTREE / "jax_orchidee/__init__.py"
            and Path(actual["python"]).resolve() == Path(record["command"][0]).resolve()
            and actual["command"][1:] == record["command"][5:]
            and all(record["environment"][k] == v for k, v in confirm_inputs.ENV.items()),
            "public child CPU, package, command and environment",
        )
    return record


def run_stage(args, origin, source, stage, sources):
    """Each untouched public command gets a unique log and monitored child."""
    import os

    import psutil

    site = origin.row["site"]
    folder, path, log = stage_paths(args.output, site, stage)
    identity = stage_identity(origin, source, stage)
    if path.exists():
        record = checked_stage(args.output, site, stage, identity)
        if record["status"] == "complete":
            verify(record["source_files"] == sources, "resumed stage original source files changed")
            return record
        if record["status"] == "running":
            # A previous parent may have exited before signing its child result.
            # Preserve the partial target, even when an unreceipted marker exists.
            record.update(status="failed", reason="interrupted prior stage; original output retained", finish_utc=utc())
            if "pid_create_time" in record:
                try:
                    old = psutil.Process(record["pid"])
                    if old.create_time() == record["pid_create_time"] and old.is_running():
                        old.terminate()
                        try:
                            old.wait(timeout=10)
                        except psutil.TimeoutExpired:
                            old.kill()
                            old.wait(timeout=10)
                        record["orphan_terminated"] = True
                except psutil.NoSuchProcess:
                    pass
            if log.exists():
                record["log_sha256"] = sha(log)
            write(path, record)
        raise StageFailure(stage, record["status"], record["reason"])
    if folder.exists() or log.exists():
        record = dict(
            **identity,
            directory=str(folder),
            status="failed",
            reason="unreceipted partial stage output retained",
            finish_utc=utc(),
        )
        if log.exists():
            record["log_sha256"] = sha(log)
        write(path, record)
        raise StageFailure(stage, "failed", record["reason"])
    free = wait_memory(site, stage)
    common = [
        "--root",
        str(args.root),
        "--cache",
        str(args.cache),
        "--bundle",
        str(args.panel / "bundles" / site),
        "--output",
        str(folder),
        "--cpu",
        str(args.cpu),
    ]
    if stage == "weather":
        module, flags = "compact_driver", ["--days", *map(str, COUNTS)]
    else:
        module, flags = "compact_package", ["--weather", str(args.output / "weather" / site)]
    command = [sys.executable, "-B", "-u", "-m", "research.monthly_coarse_graining." + module, *common, *flags]
    env = dict(
        os.environ,
        **confirm_inputs.ENV,
        PYTHONPATH=str(WORKTREE),
        ORCHIDEE_REPO_ROOT=str(args.root),
        ORCHIDEE_DATA_ROOT=str(args.root / "data"),
        ORCHIDEE_REFERENCE_ROOT=str(args.root / "reference"),
    )
    timer = perf_counter()
    record = dict(
        **identity,
        directory=str(folder),
        status="running",
        command=command,
        cpu=args.cpu,
        shard=args.shard,
        start_utc=utc(),
        free_virtual_kib=free,
        source_files=sources,
        environment={
            k: env[k]
            for k in (
                *confirm_inputs.ENV,
                "PYTHONPATH",
                "ORCHIDEE_REPO_ROOT",
                "ORCHIDEE_DATA_ROOT",
                "ORCHIDEE_REFERENCE_ROOT",
            )
        },
        xla_flags=env.get("XLA_FLAGS"),
    )
    write(path, record)
    print(site, stage, "starting", free, "KiB", flush=True)
    peak, cpu, code, stopped = 0, 0.0, None, False
    try:
        with log.open("xb") as stream:
            child = subprocess.Popen(
                command,
                cwd=WORKTREE,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            record.update(pid=child.pid)
            write(path, record)
            try:
                try:
                    proc = psutil.Process(child.pid)
                    record.update(pid_create_time=proc.create_time())
                    write(path, record)
                except psutil.NoSuchProcess:
                    proc = None
                while proc is not None and child.poll() is None:
                    try:
                        memory = proc.memory_info()
                        peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                        times = proc.cpu_times()
                        cpu = max(cpu, times.user + times.system)
                        if peak > PEAK_CAP:
                            stopped = True
                            child.terminate()
                            break
                    except psutil.NoSuchProcess:
                        break
                    try:
                        child.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                try:
                    code = child.wait(timeout=10 if stopped else None)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        record.update(
            exit_code=code, wall_s=perf_counter() - timer, sampled_cpu_s=cpu, peak_mib=peak / 2**20, finish_utc=utc()
        )
        if log.exists():
            record["log_sha256"] = sha(log)
        if record["status"] == "running":
            marker = folder / marker_for(stage)
            if stopped:
                record.update(status="failed", reason="4.5 GiB child peak working-set cap reached")
            elif code != 0 or not marker.exists():
                text = log.read_text(encoding="utf8", errors="replace") if log.exists() else ""
                reason = "\n".join(text.splitlines()[-20:]) or "missing public completion artifact"
                record.update(
                    status=failure_status(text) if code not in (None, 0) else "failed",
                    reason=f"public command exit {code}: {reason}",
                )
            else:
                try:
                    public = read_json(marker)
                    record.update(
                        public_cost={k: public[k] for k in ("cpu_s", "wall_s", "peak_mib")}, artifact=sha(marker)
                    )
                    record["peak_mib"] = max(record["peak_mib"], public["peak_mib"])
                    verify(record["peak_mib"] <= PEAK_CAP / 2**20, "4.5 GiB child peak working-set cap")
                    record["status"] = "complete"
                except Exception as exc:
                    record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        write(path, record)
    if record["status"] != "complete":
        raise StageFailure(stage, record["status"], record["reason"])
    return record


def attempt_digests(output, site):
    return {
        stage: sha(stage_paths(output, site, stage)[1])
        for stage in ("weather", "case")
        if stage_paths(output, site, stage)[1].exists()
    }


def read_site_from(parent, output, site):
    """Read a single signed terminal site without writing any files."""
    output = Path(output).resolve()
    origin = check_parent_site(parent, site)
    path = output / "receipts" / f"{site}.json"
    digest = sha(path)
    record = read_json(path, digest)
    verify(all(record[k] == v for k, v in origin.provenance.items()), "forward input parent provenance changed")
    source = scripts(SOURCES)
    verify(record["source"] == source and record["status"] in TERMINAL, "forward inputs terminal source identity")
    verify(record["stages"] == attempt_digests(output, site), "stage receipt hashes changed")
    stages = {
        stage: checked_stage(output, site, stage, stage_identity(origin, source, stage), attempt_sha)
        for stage, attempt_sha in record["stages"].items()
    }
    if record["status"] == "admitted":
        verify(
            origin.receipt["status"] == "admitted"
            and list(stages) == ["weather", "case"]
            and all(s["status"] == "complete" for s in stages.values()),
            "complete admitted weather and case stages",
        )
        sources = source_files(parent)
        verify(
            all(s["source_files"] == sources for s in stages.values()),
            "original annual source files changed after preparation",
        )
        weather = output / "weather" / site
        case = output / "cases" / site
        # Reported SHA anchors are checked before loading arrays for exact parity.
        check_file(case / "case.json", record["case"])
        check_file(case / "initial.npz", record["initial"])
        check_file(case / "weather/run.json", record["weather"])
        check_file(case / "weather/atmosphere.npz", record["atmosphere"])
        check_file(weather / "run.json", record["weather"])
        check_file(weather / "atmosphere.npz", record["atmosphere"])
        w = verify_weather(parent, origin, weather, sources)
        c = verify_case(parent, origin, case, weather, w)
        verify(record["verification"] == dict(weather=w, initial=c), "48-year numeric verification changed")
        verify(
            all(
                record[k] == c[k]
                for k in ("case", "initial", "weather", "atmosphere", "deck", "export", "parameters", "arjv")
            ),
            "self-contained case receipt changed",
        )
        verify(source_files(parent) == sources, "original source files changed while verifying")
    else:
        verify(
            isinstance(record.get("reason"), str) and record["reason"],
            "retained terminal rejection requires original reason",
        )
        if origin.receipt["status"] != "admitted":
            verify(
                record["status"] == origin.receipt["status"]
                and record["reason"] == origin.receipt["reason"]
                and not stages,
                "retained original physical exclusion",
            )
        if record.get("stage") in stages:
            attempt = stages[record["stage"]]
            if attempt["status"] in ("excluded", "failed"):
                verify(
                    attempt["status"] == record["status"] and attempt["reason"] == record["reason"],
                    "terminal stage rejection changed",
                )
    verify(sha(path) == digest, "station receipt changed while verifying")
    return record, digest


def read_site(panel, output, site):
    """Return (verified receipt, receipt SHA-256) for an independently signed station."""
    return read_site_from(parent_inputs(panel), output, site)


def prepare_site(args, parent, site, identity):
    origin = check_parent_site(parent, site)
    source = scripts(SOURCES)
    path = args.output / "receipts" / f"{site}.json"
    if path.exists():
        return read_site_from(parent, args.output, site)[0]
    for stage, digest in attempt_digests(args.output, site).items():
        # An altered prior attempt is an integrity failure, so fail closed
        # before creating a new terminal receipt.
        checked_stage(args.output, site, stage, stage_identity(origin, source, stage), digest)
    t, c = perf_counter(), process_time()
    report = dict(
        **origin.provenance,
        source=source,
        identity=identity,
        cpu=args.cpu,
        shard=args.shard,
        start_utc=utc(),
        verification={},
    )
    current = "parent"
    try:
        if origin.receipt["status"] != "admitted":
            report.update(status=origin.receipt["status"], reason=origin.receipt["reason"], stage="parent")
        else:
            sources = source_files(parent)
            current = "weather"
            run_stage(args, origin, source, current, sources)
            weather = args.output / "weather" / site
            current = "weather-verification"
            verify(source_files(parent) == sources, "original forcing changed during weather preparation")
            w = verify_weather(parent, origin, weather, sources)
            report["verification"]["weather"] = w
            current = "case"
            run_stage(args, origin, source, current, sources)
            current = "case-verification"
            verify(source_files(parent) == sources, "original forcing changed during case preparation")
            case = args.output / "cases" / site
            initial = verify_case(parent, origin, case, weather, w)
            report["verification"]["initial"] = initial
            report.update(
                status="admitted",
                **{
                    k: initial[k]
                    for k in ("case", "initial", "weather", "atmosphere", "deck", "export", "parameters", "arjv")
                },
            )
    except StageFailure as exc:
        report.update(status=exc.status, stage=exc.stage, reason=str(exc))
    except Exception as exc:
        report.update(
            status="failed", stage=current, reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
    report["stages"] = attempt_digests(args.output, site)
    records = {
        stage: read_json(stage_paths(args.output, site, stage)[1], digest) for stage, digest in report["stages"].items()
    }
    report["cost"] = dict(
        supervisor_cpu_s=process_time() - c,
        elapsed_wall_s=perf_counter() - t,
        stages={
            stage: {k: r.get(k) for k in ("wall_s", "sampled_cpu_s", "peak_mib", "public_cost", "exit_code")}
            for stage, r in records.items()
        },
    )
    report["finish_utc"] = utc()
    verify(not path.exists(), "terminal station receipt already published")
    write(path, report)
    return read_site_from(parent, args.output, site)[0]


def run(args):
    import os

    from .paired_cost import pin

    pin(args.cpu)
    os.environ.update(confirm_inputs.ENV)
    args.root, args.cache, args.panel, args.output = (
        p.resolve() for p in (args.root, args.cache, args.panel, args.output)
    )
    identity = confirm_inputs.worktree_identity()
    parent = parent_inputs(args.panel)
    verify(args.root == parent.root == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "read-only original data root")
    verify(
        args.panel.name == "panel"
        and args.panel.parent.name == "confirmation"
        and args.output == args.panel.parent.parent / "forward" / "inputs",
        "dedicated forward input output directory",
    )
    for folder in ("weather", "cases", "logs", "attempts", "receipts", "locks"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    for row in shard_rows(parent.rows, args.shard, args.stop_after):
        site = row["site"]
        check_file(parent.panel / "selection.json", parent.selection)
        check_file(parent.panel / "inputs.json", parent.inputs)
        lock = args.output / "locks" / site
        lock.mkdir(exist_ok=True)
        with confirm_inputs.supervisor_lock(lock):
            receipt = prepare_site(args, parent, site, identity)
        print(site, "forward input", receipt["status"], receipt.get("reason", ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=CPUS, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--stop-after", type=int, choices=range(1, 9))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
