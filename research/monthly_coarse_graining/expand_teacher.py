"""Run and verify only round-one expansion Teacher inputs and all five ordinary labels."""

# ruff: noqa: E402

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import psutil

# Inherited before any numerical import by every Windows worker.
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
CPU = 6
if __name__ == "__main__":
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([CPU])

import numpy as np

from . import archive_panel, compact_archive, compact_package, panel_labels
from . import expand_selection as roster
from .compact_audit import check_file, read_json, sha
from .compact_run import PARAMS
from .confirm_inputs import supervisor_lock, worktree_identity
from .daily_fit import FIT_ARMS
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts
from .memory_inputs import runtime

WORKTREE = Path(__file__).resolve().parents[2]
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
TERMINAL = ("admitted", "excluded", "physical_failed", "technical_failed")
STAGES = ("bundle", "case", "labels")
SOURCES = tuple(
    dict.fromkeys(
        (
            *compact_package.SOURCES,
            *archive_panel.WEATHER_SOURCE,
            "compact_archive",
            "compact_sites",
            "compact_run",
            "compact_audit",
            "daily_labels",
            "daily_fit",
            "panel_labels",
            "archive_panel",
            "confirm_inputs",
            "expand_selection",
            "expand_teacher",
        )
    )
)
MAX_ATTEMPTS = 2


def seal(path, record):
    verify(not path.exists(), f"immutable result exists: {path}")
    write(path, record)
    return sha(path)


def load_sealed(folder, name):
    path = folder / f"{name}.json"
    marker = read_json(folder / f"{name}-complete.json")
    return read_json(path, marker["sha256"]), marker["sha256"]


def publish(folder, name, report):
    path = folder / f"{name}.json"
    marker = folder / f"{name}-complete.json"
    if marker.exists():
        verify(load_sealed(folder, name)[0] == report, f"immutable {name} changed")
    else:
        if path.exists():
            verify(read_json(path) == report, f"unsealed {name} changed")
        else:
            seal(path, report)
        seal(marker, dict(sha256=sha(path)))
    return sha(path)


def contract(args, *, create):
    output = args.panel
    if create:
        expected = roster.freeze(args.root)
        identity = worktree_identity()
        verify(
            not subprocess.check_output(["git", "status", "--porcelain", "--", "jax_orchidee"], cwd=WORKTREE),
            "accepted physical tree has local modifications",
        )
        expected.update(
            source=scripts(SOURCES),
            cpu=CPU,
            arms={k: list(ARMS[k]) for k in FIT_ARMS},
            parameter_axes=list(PARAMS),
            identity=identity,
            historical_source=compact_archive.old_sources(args.root / "outputs/e8-17080612", WORKTREE),
        )
        if (output / "selection-complete.json").exists():
            plan, digest = load_sealed(output, "selection")
            verify(all(plan[k] == v for k, v in expected.items() if k != "identity"), "expansion selection changed")
        else:
            verify(not (output / "sites").exists(), "unsealed expansion output")
            digest = publish(output, "selection", expected)
            plan = expected
    else:
        plan, digest = load_sealed(output, "selection")
    verify(
        plan["physics"] == PHYSICS
        and plan["root"] == str(args.root.resolve())
        and plan["cpu"] == CPU
        and plan["source"] == scripts(SOURCES),
        "expansion worker contract",
    )
    verify(
        plan["arms"] == {k: list(ARMS[k]) for k in FIT_ARMS} and plan["parameter_axes"] == list(PARAMS),
        "ordinary arm plan",
    )
    verify(
        plan["count"] == roster.COUNT
        and plan["pilot"] == roster.PILOT_COUNT
        and plan["control"]["site"] == roster.CONTROL
        and plan["control"]["rank"] == 0
        and [r["rank"] for r in plan["rows"]] == list(range(1, roster.COUNT + 1)),
        "expansion rank contract",
    )
    return plan, digest


def trial_dir(panel, site, attempt):
    verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", site) is not None and 1 <= attempt <= MAX_ATTEMPTS, "attempt identity")
    return panel / "sites" / site / f"attempt-{attempt:02d}"


def files(folder):
    return {
        p.relative_to(folder).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in ("attempt.json", "attempt-complete.json")
    }


def verify_files(folder, recorded):
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name not in ("attempt.json", "attempt-complete.json")
    }
    verify(actual == set(recorded), "attempt file set changed")
    for name, record in recorded.items():
        path = folder / name
        verify(path.stat().st_size == record["bytes"], "attempt byte count changed")
        check_file(path, record["sha256"])


def begin(args, row, selection, attempt):
    folder = trial_dir(args.panel, row["site"], attempt)
    folder.mkdir(parents=True, exist_ok=False)
    for name in (
        "archive",
        "bundles",
        "bundle-receipts",
        "cases",
        "weather",
        "receipts/work",
        "labels",
        "label-receipts",
    ):
        (folder / name).mkdir(parents=True)
    original = args.root / roster.ORIGINAL / "receipts/forcing.json"
    check_file(original, roster.FORCING_SHA)
    (folder / "receipts/forcing.json").write_bytes(original.read_bytes())
    seal(folder / "start.json", dict(row=row, selection=selection, attempt=attempt, source=scripts(SOURCES)))
    return folder


def record_path(folder, row, stage):
    mapping = dict(bundle="bundle-receipts", case="receipts", labels="label-receipts")
    return folder / mapping[stage] / f"{row['site']}.json"


def read_stage(folder, row, selection, stage):
    path = record_path(folder, row, stage)
    info = read_json(path)
    verify(
        info["site"] == row["site"]
        and info["group"] == "train"
        and info["selection_sha256" if stage == "case" else "selection"] == selection,
        "worker receipt identity",
    )
    return info, sha(path)


def guarded_bundle(args, row, selected, proc, ident):
    t, c = perf_counter(), process_time()
    site = row["site"]
    info = dict(site=site, group="train", selection=selected, block=row["block"], runtime=ident)
    stage = "static"
    try:
        verify(
            dict(site=site, **compact_archive.static_screen(args.root, site)) == row["static"],
            "static admission differs from frozen selection",
        )
        stage = "archive"
        forcing = archive_panel.forcing_receipts(args.root, args.panel / "receipts")
        members, staging, manifest = compact_archive.archive_records(args.root, row["origin"], [site])
        result = compact_archive.admit(
            args.root,
            row,
            members[site],
            staging,
            args.panel / "archive" / site,
            args.panel / "bundles" / site,
            selected,
            ident,
            PHYSICS,
            forcing["years"][str(archive_panel.YEAR)]["sha256"],
        )
        info.update(status="admitted", archive_manifest_sha256=manifest, **result)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        is_domain = any(key in reason for key in ("restart njsc outside compact domain", "PFT14 layout"))
        info.update(status="excluded" if is_domain else "failed", stage=stage, reason=reason)
    info.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    if info["peak_mib"] >= 1.5 * 1024:
        info.update(status="failed", reason="historical bundle peak exceeded 1.5 GiB")
    write(record_path(args.panel, row, "bundle"), info)


def inspect_bundle(folder, row, selected):
    info, digest = read_stage(folder, row, selected, "bundle")
    verify(info["status"] == "admitted" and info["block"] == row["block"], "bundle admission")
    bundle = folder / "bundles" / row["site"]
    verify(Path(info["bundle"]).resolve() == bundle.resolve(), "bundle path")
    m = read_json(bundle / "manifest.json", info["manifest_sha256"])
    forcing = read_json(folder / "receipts/forcing.json", roster.FORCING_SHA)
    archive_panel.confirm_bundle(m, row["site"], selected, forcing)
    verify(
        m["physics"] == PHYSICS
        and m["history"] == info["history"]
        and m["start"]["parameter_readback"] == info["parameters"],
        "bundle historical origin and parameters",
    )
    verify(
        m["history"]["archive"] == row["origin"]["archive"]
        and m["history"]["archive_sha256"] == row["origin"]["archive_sha256"],
        "selected historical archive",
    )
    check_file(bundle / "start.pkl", m["start"]["checkpoint_sha256"])
    check_file(bundle / "used_run.def", m["deck"])
    check_file(Path(m["history"]["original_deck_path"]), m["history"]["original_deck_sha256"])
    return info, digest, m


def inspect_case(folder, row, selected):
    bundle, bundle_sha, m = inspect_bundle(folder, row, selected)
    info, digest = read_stage(folder, row, selected, "case")
    site = row["site"]
    case, weather = folder / "cases" / site, folder / "weather" / site
    verify(
        info["status"] == "admitted"
        and Path(info["case"]).resolve() == case.resolve()
        and Path(info["weather"]).resolve() == weather.resolve(),
        "ordinary case admission",
    )
    verify(
        info["bundle_receipt_sha256"] == bundle_sha
        and info["bundle_sha256"] == bundle["manifest_sha256"]
        and info["forcing_receipt_sha256"] == roster.FORCING_SHA,
        "case receipt lineage",
    )
    meta = read_json(case / "case.json", info["case_sha256"])
    verify(
        meta["bundle"] == m
        and meta["native_manifest"] == bundle["manifest_sha256"]
        and meta["checks"] == info["checks"]
        and meta["initial"] == info["initial_sha256"]
        and meta["weather"] == info["weather_sha256"],
        "numeric case lineage",
    )
    verify(
        info["checks"]["parameters"] == bundle["parameters"] and info["checks"]["arjv"] == bundle["arjv"],
        "physical parameters and fixed ARJV",
    )
    met = read_json(weather / "run.json", info["weather_sha256"])
    verify(
        met["inputs"] == {k: m[k] for k in ("physics", "deck", "config", "start")}
        and met["counts"] == archive_panel.COUNTS
        and met["years"] == info["years"]
        and info["days"] == panel_labels.DAYS
        and met["forcing"] == info["atmosphere_sha256"],
        "weather provenance",
    )
    forcing = read_json(folder / "receipts/forcing.json", roster.FORCING_SHA)
    for i, (year, annual) in enumerate(zip(archive_panel.YEARS, met["years"], strict=True)):
        verify(
            annual["year"] == year
            and annual["days"] == 365
            and annual["first"] == archive_panel.CLOCK + i * 365 * 48 + 1
            and annual["last"] == archive_panel.CLOCK + (i + 1) * 365 * 48
            and annual["forcing_sha256"] == forcing["years"][str(year)]["sha256"]
            and set(annual["first_forcing"]) == set(archive_panel.FIRST_FIELDS),
            "annual forcing clock and digest",
        )
    for p, h in (
        (case / "initial.npz", info["initial_sha256"]),
        (case / "weather/run.json", info["weather_sha256"]),
        (case / "weather/atmosphere.npz", info["atmosphere_sha256"]),
        (weather / "atmosphere.npz", info["atmosphere_sha256"]),
        (case / "used_run.def", m["deck"]),
        (weather / "used_run.def", m["deck"]),
    ):
        check_file(p, h)
    return info, digest


def label_worker(args, row, selected, proc, ident):
    site = row["site"]
    info, digest = inspect_case(args.panel, row, selected)
    result = dict(site=site, group="train", selection=selected, case_receipt_sha256=digest)
    t, c = perf_counter(), process_time()
    try:
        result.update(
            panel_labels.label_site(
                args,
                ident,
                proc,
                panel_labels.Compiler(),
                info,
                digest,
                "train",
                selected,
                site if row["rank"] == 0 else None,
            )
        )
    except Exception as exc:
        result.update(
            status="failed",
            reason=f"{type(exc).__name__}: {exc}",
            exception=type(exc).__name__,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
    result.update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
    write(record_path(args.panel, row, "labels"), result)


def inspect_labels(folder, row, selected):
    case, case_sha = inspect_case(folder, row, selected)
    info, digest = read_stage(folder, row, selected, "labels")
    verify(
        info["status"] == "admitted"
        and info["case_receipt_sha256"] == case_sha
        and info["case_sha256"] == case["case_sha256"]
        and info["days"] == panel_labels.DAYS,
        "complete labels",
    )
    verify(panel_labels.terminal(folder, row["site"], "train", selected), "ordinary label receipt")
    labels = folder / "labels" / row["site"]
    run = read_json(labels / "run.json", info["run_sha256"])
    verify(
        tuple(run["arms"]) == tuple(info["arms"]) == FIT_ARMS
        and run["parameter_axes"] == list(PARAMS)
        and run["panel"] == dict(selection=selected, group="train", admission=case_sha, arms=list(FIT_ARMS)),
        "ordinary complete arm contract",
    )
    verify(
        run["source"] == scripts(compact_package.SOURCES + ("compact_run",))
        and run["script"] == scripts(("daily_labels",))
        and run["caller"] == scripts(("panel_labels",)),
        "label source",
    )
    for name in FIT_ARMS:
        metrics = run["arms"][name]
        verify(
            metrics["multipliers"] == list(ARMS[name])
            and metrics["last_clock"] == 140160
            and len(metrics["annual"]) == 6
            and metrics["sha"] == info["arms"][name],
            "complete arm clock and provenance",
        )
        np.testing.assert_array_equal(metrics["parameters"], np.asarray(case["checks"]["parameters"]) * ARMS[name])
        verify(
            all(v < (1e-7 if k == "energy" else 1e-8) for k, v in metrics["closure"].items()), "ordinary arm closure"
        )
    return info, digest


def worker(args):
    plan, selection = contract(args, create=False)
    (row,) = [r for r in [plan["control"], *plan["rows"]] if r["site"] == args.site]
    panel = trial_dir(args.panel, args.site, args.attempt)
    start = read_json(panel / "start.json")
    verify(
        start == dict(row=row, selection=selection, attempt=args.attempt, source=scripts(SOURCES)),
        "attempt start contract",
    )
    local = SimpleNamespace(
        root=args.root,
        panel=panel,
        cache=args.cache,
        cpu=CPU,
        site=args.site,
        group="train",
        selection_sha=selection,
        bundle=panel / "bundles" / args.site,
        control_pending=False,
    )
    worktree_identity()
    if args.stage == "case":
        inspect_bundle(panel, row, selection)
        archive_panel.worker(local)
        return
    proc, ident = runtime(local)
    if args.stage == "bundle":
        guarded_bundle(local, row, selection, proc, ident)
    elif args.stage == "labels":
        label_worker(local, row, selection, proc, ident)


def control_arrays(old, old_sha, new, new_sha, *, tolerance):
    a = archive_panel.numeric_npz(old, old_sha)
    b = archive_panel.numeric_npz(new, new_sha)
    verify(set(a) == set(b), "control field set")
    differences = {}
    for k, x in a.items():
        y = b[k]
        verify(x.shape == y.shape and x.dtype == y.dtype, f"control shape and dtype: {k}")
        if tolerance and x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=0.0, atol=tolerance, err_msg=k)
            if k == "gpp":
                np.testing.assert_array_equal(x == 0, y == 0, err_msg="zero mask gpp")
            elif k == "obs":
                np.testing.assert_array_equal(x[:, 0] == 0, y[:, 0] == 0, err_msg="zero GPP day mask")
            differences[k] = float(np.max(np.abs(x - y), initial=0))
        else:
            np.testing.assert_array_equal(x, y, err_msg=k)
    return dict(
        old_sha256=old_sha, new_sha256=new_sha, byte_exact=old_sha == new_sha, fields=len(a), float_max_abs=differences
    )


def compare_metric(a, b, name):
    """Compare all audited label metrics with original zero absolute-relative gates."""
    if isinstance(a, dict):
        verify(isinstance(b, dict) and set(a) == set(b), f"control metric keys {name}")
        for key in a:
            compare_metric(a[key], b[key], f"{name}.{key}")
    elif isinstance(a, list):
        verify(isinstance(b, list) and len(a) == len(b), f"control metric list {name}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare_metric(x, y, f"{name}.{i}")
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8, err_msg=name)
    else:
        verify(a == b, f"control metric {name}")


def compare_control(args, row, selected, folder):
    old = args.root / roster.ORIGINAL
    site = row["site"]
    previous = {k: read_json(old / k / f"{site}.json", v) for k, v in roster.CONTROL_RECEIPTS.items()}
    old_bundle, old_case, old_labels = (previous[k] for k in ("bundle-receipts", "receipts", "label-receipts"))
    verify(all(x["status"] == "admitted" for x in previous.values()), "old control admitted")
    new_bundle, _, nm = inspect_bundle(folder, row, selected)
    new_case, _ = inspect_case(folder, row, selected)
    new_labels, _ = inspect_labels(folder, row, selected)
    om = read_json(old / "bundles" / site / "manifest.json", old_bundle["manifest_sha256"])
    verify(
        {k: v for k, v in om.items() if k != "panel_selection"}
        == {k: v for k, v in nm.items() if k != "panel_selection"},
        "zero-change native manifest",
    )
    verify(
        old_case["checks"] == new_case["checks"]
        and old_case["historical"] == new_case["historical"]
        and old_case["years"] == new_case["years"],
        "zero-change physical and weather metadata",
    )
    for name, digest in (("start.pkl", om["start"]["checkpoint_sha256"]), ("used_run.def", om["deck"])):
        check_file(old / "bundles" / site / name, digest)
        check_file(folder / "bundles" / site / name, digest)
    initial = control_arrays(
        old / "cases" / site / "initial.npz",
        old_case["initial_sha256"],
        folder / "cases" / site / "initial.npz",
        new_case["initial_sha256"],
        tolerance=0,
    )
    atmosphere = control_arrays(
        old / "weather" / site / "atmosphere.npz",
        old_case["atmosphere_sha256"],
        folder / "weather" / site / "atmosphere.npz",
        new_case["atmosphere_sha256"],
        tolerance=0,
    )
    old_weather = read_json(old / "weather" / site / "run.json", old_case["weather_sha256"])
    new_weather = read_json(folder / "weather" / site / "run.json", new_case["weather_sha256"])
    for key in ("format", "inputs", "counts", "years", "checks", "source"):
        verify(old_weather[key] == new_weather[key], f"zero-change weather metadata {key}")
    oc = read_json(old / "cases" / site / "case.json", old_case["case_sha256"])
    nc = read_json(folder / "cases" / site / "case.json", new_case["case_sha256"])
    for key in ("format", "checks", "source"):
        verify(oc[key] == nc[key], f"zero-change case metadata {key}")
    old_dir, new_dir = old / "labels" / site, folder / "labels" / site
    old_run = read_json(old_dir / "run.json", old_labels["run_sha256"])
    new_run = read_json(new_dir / "run.json", new_labels["run_sha256"])
    for key in ("source", "script", "caller", "parameter_axes", "format", "days"):
        verify(old_run[key] == new_run[key], f"zero-change label metadata {key}")
    verify(tuple(old_run["arms"]) == tuple(new_run["arms"]) == FIT_ARMS, "control five ordinary arms")
    arms = {}
    for name in FIT_ARMS:
        a, b = old_run["arms"][name], new_run["arms"][name]
        verify(a["sha"] == old_labels["arms"][name] and b["sha"] == new_labels["arms"][name], "control label digest")
        arms[name] = control_arrays(
            old_dir / (name + ".npz"), a["sha"], new_dir / (name + ".npz"), b["sha"], tolerance=1e-8
        )
        omit = ("sha", "timing", "readout_control")
        aa, bb = ({k: v for k, v in item.items() if k not in omit} for item in (a, b))
        compare_metric(aa, bb, name)
        arms[name]["audit_equal"] = True
        if name == "base":
            compare_metric(a["readout_control"]["max_abs"], b["readout_control"]["max_abs"], "ordinary base control")
            # Each is reported with its own case and run digest and checked by compare_base.
            arms[name]["ordinary_control"] = dict(old=a["readout_control"], new=b["readout_control"])
    report = dict(
        site=site,
        selection=selected,
        admitted=True,
        clock=archive_panel.CLOCK,
        initial=initial,
        atmosphere=atmosphere,
        checkpoint=om["start"]["checkpoint_sha256"],
        forcing=roster.FORCING_SHA,
        arms=arms,
        old_receipts=roster.CONTROL_RECEIPTS,
    )
    seal(folder / "control-comparison.json", report)
    return report


def run_child(args, row, attempt, stage):
    panel = trial_dir(args.panel, row["site"], attempt)
    flags = [
        "--root",
        str(args.root),
        "--mode",
        "worker",
        "--site",
        row["site"],
        "--attempt",
        str(attempt),
        "--stage",
        stage,
    ]
    if stage == "ordinary":
        flags = [
            "--root",
            str(args.root),
            "--cache",
            str(args.cache),
            "--case",
            str(panel / "cases" / row["site"]),
            "--output",
            str(panel / "labels" / row["site"] / "control"),
            "--days",
            "2190",
            "--cpu",
            str(CPU),
            "--repeats",
            "1",
        ]
        module = "compact_run"
    else:
        module = "expand_teacher"
    command = [sys.executable, "-B", "-m", f"research.monthly_coarse_graining.{module}", *flags]
    log = panel / (stage + ".log")
    t = perf_counter()
    archive_panel.wait_vm()
    with log.open("xb") as stream:
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            cwd=WORKTREE,
            env=dict(os.environ, **ENV, PYTHONPATH=str(WORKTREE)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        proc = psutil.Process(child.pid)
        peak, cpu = 0.0, 0.0
        try:
            while child.poll() is None:
                try:
                    peak = max(peak, proc.memory_info().peak_wset / 2**20)
                    times = proc.cpu_times()
                    cpu = max(cpu, times.user + times.system)
                except psutil.NoSuchProcess:
                    pass
                sleep(0.5)
        except BaseException:
            child.terminate()
            child.wait()
            raise
    record = dict(
        stage=stage,
        command=command,
        returncode=child.returncode,
        sampled_cpu_s=cpu,
        sampled_peak_mib=peak,
        wall_s=perf_counter() - t,
        log=log.name,
    )
    seal(panel / f"{stage}-measurement.json", record)
    return record


def disposition(stage, info):
    status = info["status"]
    reason = info.get("reason", "")
    if status == "admitted":
        return "admitted"
    verify(status in ("excluded", "failed") and bool(reason), "failed stage requires reason")
    if stage == "bundle" and status == "excluded":
        return "excluded"
    if stage == "case" and status == "excluded":
        return "excluded" if info["stage"] == "context/domain" else "physical_failed"
    technical = ("cap", "digest", "SHA", "provenance", "unresolved", "contract", "readback", "receipt")
    if stage == "labels" and info.get("exception") in ("ValueError", "AssertionError", "JaxRuntimeError"):
        if not any(word in reason for word in technical):
            return "physical_failed"
    return "technical_failed"


def signed_attempt(folder, row, selection, number, status, reason, stages, *, control=None):
    verify(status in TERMINAL and (status == "admitted" or bool(reason)), "attempt terminal status")
    mapping = files(folder)
    result = dict(
        selection=selection,
        site=row["site"],
        rank=row["rank"],
        attempt=number,
        status=status,
        reason=reason,
        stages=stages,
        files=mapping,
        cost=dict(
            cpu_s=sum(max(s.get("cpu_s", 0.0), s.get("sampled_cpu_s", 0.0)) for s in stages),
            wall_s=sum(s.get("wall_s", 0.0) for s in stages),
            peak_mib=max((max(s.get("peak_mib", 0.0), s.get("sampled_peak_mib", 0.0)) for s in stages), default=0.0),
            bytes=sum(f["bytes"] for f in mapping.values()),
            entries=len(mapping),
        ),
        control=control,
        cost_complete=all(s.get("returncode", 0) == 0 for s in stages) and bool(stages),
    )
    publish(folder, "attempt", result)
    return result


def inspect_attempt(folder, row, selection, number, *, hashes=True):
    result, digest = load_sealed(folder, "attempt")
    verify(
        result["selection"] == selection
        and result["site"] == row["site"]
        and result["rank"] == row["rank"]
        and result["attempt"] == number
        and result["status"] in TERMINAL,
        "attempt terminal identity",
    )
    if hashes:
        verify_files(folder, result["files"])
    if result["status"] == "admitted":
        inspect_labels(folder, row, selection)
        if row["rank"] == 0:
            verify(
                read_json(folder / "control-comparison.json", result["control"])["admitted"], "zero-change control seal"
            )
    return result, digest


def execute_attempt(args, row, selection, number):
    folder = begin(args, row, selection, number)
    stages = []
    ordered = ("bundle", "case", "ordinary", "labels") if row["rank"] == 0 else STAGES
    status, reason = "admitted", None
    for stage in ordered:
        record = run_child(args, row, number, stage)
        stages.append(record)
        print(row["site"], "attempt", number, stage, "exit", record["returncode"], flush=True)
        if stage == "ordinary":
            path = folder / "labels" / row["site"] / "control" / "run.json"
            if record["returncode"] != 0 or not path.exists():
                status, reason = "technical_failed", "ordinary base worker did not complete"
                break
            receipt = read_json(path)
            verify(
                receipt["contract"]["case"] == inspect_case(folder, row, selection)[0]["case_sha256"],
                "ordinary control case",
            )
            check_file(path.parent / "daily.npz", receipt["daily"])
            # Public runner records timings; sampled child costs also cover startup and outputs.
            record.update(receipt_sha256=sha(path), cpu_s=receipt["cpu_s"], peak_mib=receipt["peak_mib"])
            continue
        if record["returncode"] != 0 or not record_path(folder, row, stage).exists():
            status, reason = "technical_failed", f"{stage} exited {record['returncode']} without successful receipt"
            break
        try:
            info, digest = read_stage(folder, row, selection, stage)
            record.update(receipt_sha256=digest, cpu_s=info.get("cpu_s", 0.0), peak_mib=info.get("peak_mib", 0.0))
            status = disposition(stage, info)
            reason = info.get("reason")
            if status != "admitted":
                break
            {"bundle": inspect_bundle, "case": inspect_case, "labels": inspect_labels}[stage](folder, row, selection)
        except Exception as exc:
            status, reason = "technical_failed", f"receipt or provenance check: {type(exc).__name__}: {exc}"
            break
    control = None
    if status == "admitted" and row["rank"] == 0:
        start, cpu = perf_counter(), process_time()
        try:
            compare_control(args, row, selection, folder)
            control = sha(folder / "control-comparison.json")
        except Exception as exc:
            status, reason = "physical_failed", f"zero-change comparison: {type(exc).__name__}: {exc}"
        stages.append(
            dict(
                stage="control-comparison",
                wall_s=perf_counter() - start,
                cpu_s=process_time() - cpu,
                peak_mib=psutil.Process().memory_info().peak_wset / 2**20,
            )
        )
    return signed_attempt(folder, row, selection, number, status, reason, stages, control=control)


def interrupted_stages(folder, row, selection):
    """Recover durable resource measurements and receipts from a partial attempt."""
    recovered = []
    for stage in ("bundle", "case", "ordinary", "labels"):
        path = folder / f"{stage}-measurement.json"
        if not path.exists():
            continue
        record = read_json(path)
        verify(record["stage"] == stage, "interrupted stage identity")
        try:
            if stage == "ordinary":
                receipt = folder / "labels" / row["site"] / "control/run.json"
                info = read_json(receipt)
                digest = sha(receipt)
            else:
                info, digest = read_stage(folder, row, selection, stage)
            record.update(receipt_sha256=digest, cpu_s=info.get("cpu_s", 0.0), peak_mib=info.get("peak_mib", 0.0))
        except (OSError, ValueError):
            # The sampled measurement remains available even if its receipt was interrupted.
            pass
        recovered.append(record)
    recovered.append(dict(stage="interrupted", returncode=-1))
    return recovered


def site_report(args, row, selection):
    site = row["site"]
    site_dir = args.panel / "sites" / site
    if (site_dir / "site-complete.json").exists():
        return validate_site(args.panel, row, selection)[0]
    attempts = []
    for number in range(1, MAX_ATTEMPTS + 1):
        folder = trial_dir(args.panel, site, number)
        if folder.exists():
            if not (folder / "attempt-complete.json").exists():
                if (folder / "attempt.json").exists():
                    report = read_json(folder / "attempt.json")
                    verify_files(folder, report["files"])
                    publish(folder, "attempt", report)
                else:
                    signed_attempt(
                        folder,
                        row,
                        selection,
                        number,
                        "technical_failed",
                        "interrupted worker or supervisor; partial files retained, retry original site",
                        interrupted_stages(folder, row, selection),
                    )
            report, digest = inspect_attempt(folder, row, selection, number)
        else:
            report = execute_attempt(args, row, selection, number)
            report, digest = inspect_attempt(folder, row, selection, number)
        attempts.append(
            dict(
                attempt=number,
                sha256=digest,
                status=report["status"],
                reason=report["reason"],
                cost=report["cost"],
                cost_complete=report["cost_complete"],
            )
        )
        if report["status"] != "technical_failed":
            break
    base = dict(
        site=site,
        rank=row["rank"],
        block=row["block"],
        selection=selection,
        status=report["status"],
        reason=report["reason"],
        attempts=attempts,
        cost_complete=all(r["cost_complete"] for r in attempts),
        cost=dict(
            cpu_s=sum(r["cost"]["cpu_s"] for r in attempts),
            wall_s=sum(r["cost"]["wall_s"] for r in attempts),
            peak_mib=max(r["cost"]["peak_mib"] for r in attempts),
            bytes=sum(r["cost"]["bytes"] for r in attempts),
            entries=sum(r["cost"]["entries"] for r in attempts),
        ),
    )
    if report["status"] == "admitted":
        label, _ = inspect_labels(folder, row, selection)
        base.update(
            case=(folder / "cases" / site).relative_to(args.panel).as_posix(),
            labels=(folder / "labels" / site).relative_to(args.panel).as_posix(),
            case_sha256=label["case_sha256"],
            run_sha256=label["run_sha256"],
            arms=label["arms"],
            control=report["control"],
        )
    publish(site_dir, "site", base)
    print(site, "terminal", base["status"], base["reason"], base["cost"], flush=True)
    return base


def validate_site(panel, row, selection, *, hashes=True):
    """Fresh-cohort reader must bind a complete admission to the expansion seal."""
    site = row["site"]
    base, digest = load_sealed(panel / "sites" / site, "site")
    verify(
        base["site"] == site
        and base["rank"] == row["rank"]
        and base["block"] == row["block"]
        and base["selection"] == selection
        and base["status"] in TERMINAL,
        "site receipt identity",
    )
    attempts = base["attempts"]
    verify(
        1 <= len(attempts) <= MAX_ATTEMPTS
        and [r["attempt"] for r in attempts] == list(range(1, len(attempts) + 1))
        and all(r["status"] == "technical_failed" for r in attempts[:-1]),
        "attempt order",
    )
    for item in attempts:
        folder = trial_dir(panel, site, item["attempt"])
        current, actual = inspect_attempt(folder, row, selection, item["attempt"], hashes=hashes)
        verify(
            item["sha256"] == actual
            and item["status"] == current["status"]
            and item["reason"] == current["reason"]
            and item["cost"] == current["cost"]
            and item["cost_complete"] == current["cost_complete"],
            "site attempt seal",
        )
    verify(base["status"] == current["status"] and base["reason"] == current["reason"], "site terminal status")
    if base["status"] == "admitted":
        info, _ = inspect_labels(folder, row, selection)
        verify(
            base["case"] == (folder / "cases" / site).relative_to(panel).as_posix()
            and base["labels"] == (folder / "labels" / site).relative_to(panel).as_posix()
            and base["case_sha256"] == info["case_sha256"]
            and base["run_sha256"] == info["run_sha256"]
            and base["arms"] == info["arms"]
            and base["control"] == current["control"],
            "portable site paths and digests",
        )
    return base, digest


def summarize(panel, rows, selection):
    reports = []
    for row in rows:
        report, digest = validate_site(panel, row, selection, hashes=False)
        reports.append(dict(**report, receipt_sha256=digest))
    return dict(
        selection=selection,
        denominator=len(rows),
        rows=reports,
        counts={s: sum(r["status"] == s for r in reports) for s in TERMINAL},
        cost_complete=all(r["cost_complete"] for r in reports),
        costs=dict(
            cpu_s=sum(r["cost"]["cpu_s"] for r in reports),
            wall_s=sum(r["cost"]["wall_s"] for r in reports),
            peak_mib=max(r["cost"]["peak_mib"] for r in reports),
            bytes=sum(r["cost"]["bytes"] for r in reports),
            entries=sum(r["cost"]["entries"] for r in reports),
        ),
    )


def supervise(args):
    output = args.panel
    output.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(output):
        plan, selection = contract(args, create=True)
        control = site_report(args, plan["control"], selection)
        verify(control["status"] == "admitted" and control["control"], "zero-change control failed")
        if args.mode == "pilot":
            for row in plan["rows"][: roster.PILOT_COUNT]:
                site_report(args, row, selection)
            report = summarize(output, plan["rows"][: roster.PILOT_COUNT], selection)
            report.update(control=control["control"], ready=report["counts"]["technical_failed"] == 0)
            publish(output, "pilot", report)
            print("pilot report", report["counts"], report["costs"], flush=True)
        else:
            pilot, _ = load_sealed(output, "pilot")
            verify(
                pilot["ready"]
                and pilot["control"] == control["control"]
                and pilot["denominator"] == roster.PILOT_COUNT
                and pilot["selection"] == selection,
                "pilot completion required",
            )
            expected = summarize(output, plan["rows"][: roster.PILOT_COUNT], selection)
            verify(all(pilot[k] == v for k, v in expected.items()), "pilot receipt changed")
            for row in plan["rows"][roster.PILOT_COUNT :]:
                site_report(args, row, selection)
            report = summarize(output, plan["rows"], selection)
            report.update(control=control["control"], pilot=sha(output / "pilot.json"))
            publish(output, "expansion", report)
            print("complete expansion", report["counts"], report["costs"], flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "expand", "worker"), required=True)
    parser.add_argument("--site")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    args.root = args.root.resolve()
    verify(args.root == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "expansion data root")
    args.panel = args.root / roster.OUTPUT
    args.cache = args.root / "tmp/scale1/expand"
    args.cpu = CPU
    return args


if __name__ == "__main__":
    args = options()
    if args.mode == "worker":
        worker(args)
    else:
        supervise(args)
