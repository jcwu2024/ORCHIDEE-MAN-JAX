"""Prepare only the 16 immutable second-confirmation physical input packages."""

import argparse
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

from . import archive_panel, compact_archive, compact_package
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

WORKTREE = Path(__file__).resolve().parents[2]
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
COUNT = 16
GROUP = "confirm"
CPU = 14
TERMINAL = ("admitted", "excluded", "failed")
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *compact_package.SOURCES,
            "compact_archive",
            "compact_sites",
            "archive_panel",
            "confirm_protocol",
            "confirm_inputs",
        )
    )
)


def ordered_rows(plan):
    """Keep the exact frozen roster, even after individual sites fail."""
    sites = plan["groups"][GROUP]
    rows = plan["sites"]
    verify(set(plan["groups"]) == {GROUP} and len(sites) == len(rows) == COUNT, "16 frozen confirmation sites")
    verify([r["site"] for r in rows] == sites and all(r["group"] == GROUP for r in rows), "frozen order")
    verify(len(set(sites)) == COUNT, "duplicate confirmation site")
    for row in rows:
        site = row["site"]
        verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", site), "invalid full-site code")
        verify(
            tuple(row["block"]) == compact_archive.block(site)
            and tuple(row["coordinate"]) == compact_archive.coordinate(site),
            "selected geography",
        )
        verify(not row["static"]["failures"], "frozen static eligibility")
        verify(
            all(
                k in row["origin"]
                for k in (
                    "archive",
                    "archive_sha256",
                    "archive_bytes",
                    "receipt",
                    "receipt_sha256",
                    "batch",
                    "checkpoint",
                )
            ),
            "archived origin",
        )
    verify(len({tuple(r["block"]) for r in rows}) == COUNT, "overlapping confirmation blocks")
    return rows


def worktree_identity():
    import jax_orchidee

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=WORKTREE, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ).strip()

    verify(
        Path.cwd().resolve() == WORKTREE and Path(git("rev-parse", "--show-toplevel")).resolve() == WORKTREE,
        "research checkout required",
    )
    verify(git("branch", "--show-current") == "research/efficient-differentiable-hybrid", "research branch")
    verify(git("rev-parse", "HEAD:jax_orchidee") == PHYSICS, "accepted physical source tree")
    verify(
        Path(jax_orchidee.__file__).resolve() == WORKTREE / "jax_orchidee/__init__.py",
        "physical module from this checkout",
    )
    verify(Path(sys.executable).parent.name.lower() == "orcjax", "ORCJAX environment required")
    return dict(
        worktree=str(WORKTREE),
        git=git("rev-parse", "HEAD"),
        physics=PHYSICS,
        python=sys.executable,
        module=jax_orchidee.__file__,
    )


def frozen(args):
    from .confirm_protocol import read

    plan, digest = read(args.panel)
    verify(
        sha(args.panel / "selection.json") == digest and Path(plan["root"]).resolve() == args.root.resolve(),
        "confirmation selection SHA and data root",
    )
    return ordered_rows(plan), digest


@contextmanager
def supervisor_lock(panel):
    """The OS releases this exclusive lock if a supervisor process exits."""
    path = panel / "inputs.lock"
    with path.open("a+b") as file:
        if file.tell() == 0:
            file.write(b"\0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def startup(args, selection, identity, *, create):
    """Seal source, read-only origin, forcing receipt and exact selection."""
    path = args.panel / "inputs-start.json"
    expected = dict(
        selection=selection,
        root=str(args.root.resolve()),
        panel=str(args.panel.resolve()),
        physics=PHYSICS,
        worktree=identity["worktree"],
        python=identity["python"],
        source=scripts(SOURCES),
        cpu=CPU,
    )
    receipts = args.panel / "receipts"
    if path.exists():
        info = read_json(path)
        verify(all(info[k] == v for k, v in expected.items()), "confirmation restart contract changed")
        check_file(receipts / "forcing.json", info["forcing"])
        archive_panel.forcing_receipts(args.root, receipts)
        return info
    verify(create, "missing supervisor startup receipt")
    for name in ("archive", "bundles", "bundle-receipts", "cases", "weather", "receipts/work"):
        folder = args.panel / name
        verify(not folder.exists() or not any(folder.iterdir()), f"unreceipted output: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
    verify(not list(receipts.glob("???.0-???.0.json")), "unreceipted station outputs")
    started, cpu = perf_counter(), process_time()
    forcing = archive_panel.forcing_receipts(args.root, receipts)
    historical = compact_archive.old_sources(args.root / "outputs/e8-17080612", WORKTREE)
    info = dict(
        **expected,
        identity=identity,
        forcing=sha(receipts / "forcing.json"),
        forcing_start=forcing["years"][str(archive_panel.YEAR)]["sha256"],
        config=forcing["config"]["sha256"],
        historical=historical,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - started,
    )
    write(path, info)
    return info


def paths(panel, site):
    return panel / "bundle-receipts" / f"{site}.json", panel / "receipts" / f"{site}.json"


def receipt_identity(receipt, site, selection, *, bundle=False, prepared=False):
    verify(
        receipt["site"] == site
        and receipt["group"] == GROUP
        and receipt["selection" if bundle else "selection_sha256"] == selection,
        "confirmation receipt identity",
    )
    status = receipt["status"]
    verify(status in TERMINAL or (prepared and status == "prepared"), "confirmation receipt status")
    if status in ("excluded", "failed"):
        verify(isinstance(receipt.get("reason"), str) and receipt["reason"], "terminal rejection requires reason")
    return status


def checked_bundle(panel, row, selection, start):
    site = row["site"]
    path, _ = paths(panel, site)
    receipt = read_json(path)
    status = receipt_identity(receipt, site, selection, bundle=True)
    verify(receipt["block"] == row["block"], "bundle spatial block")
    if status == "admitted":
        bundle = panel / "bundles" / site
        verify(Path(receipt["bundle"]).resolve() == bundle.resolve(), "native bundle path")
        manifest = read_json(bundle / "manifest.json", receipt["manifest_sha256"])
        verify(
            manifest["physics"] == PHYSICS
            and manifest["panel_selection"] == selection
            and manifest["site_code"] == site
            and manifest["start"]["site"] == site,
            "native bundle identity",
        )
        verify(
            manifest["format"] == 1 and manifest["mode"] == manifest["name"] == "control" and "weights" not in manifest,
            "native control bundle",
        )
        verify(
            manifest["history"] == receipt["history"]
            and manifest["history"]["archive_sha256"] == row["origin"]["archive_sha256"]
            and manifest["history"]["archive"] == row["origin"]["archive"],
            "historical archive lineage",
        )
        initial = manifest["start"]
        verify(
            initial["year"] == archive_panel.YEAR
            and initial["initial_clock"] == archive_panel.CLOCK
            and initial["forcing_sha256"] == start["forcing_start"]
            and manifest["config"] == start["config"],
            "initial source date and forcing",
        )
        verify(initial["parameter_readback"] == receipt["parameters"], "initial parameters")
        check_file(bundle / "start.pkl", initial["checkpoint_sha256"])
        check_file(bundle / "used_run.def", manifest["deck"])
        check_file(Path(manifest["history"]["original_deck_path"]), manifest["history"]["original_deck_sha256"])
    return receipt, sha(path)


def checked_case(panel, row, selection, start, *, prepared=False):
    site = row["site"]
    bundle, bundle_sha = checked_bundle(panel, row, selection, start)
    _, path = paths(panel, site)
    receipt = read_json(path)
    status = receipt_identity(receipt, site, selection, prepared=prepared)
    if status in ("admitted", "prepared"):
        verify(
            bundle["status"] == "admitted"
            and receipt["bundle_receipt_sha256"] == bundle_sha
            and receipt["bundle_sha256"] == bundle["manifest_sha256"]
            and receipt["forcing_receipt_sha256"] == start["forcing"],
            "case input provenance",
        )
        case, weather = panel / "cases" / site, panel / "weather" / site
        verify(
            Path(receipt["case"]).resolve() == case.resolve()
            and Path(receipt["weather"]).resolve() == weather.resolve(),
            "prepared package paths",
        )
        meta = read_json(case / "case.json", receipt["case_sha256"])
        manifest = read_json(panel / "bundles" / site / "manifest.json", bundle["manifest_sha256"])
        verify(
            meta["native_manifest"] == bundle["manifest_sha256"]
            and meta["bundle"] == manifest
            and meta["initial"] == receipt["initial_sha256"]
            and meta["weather"] == receipt["weather_sha256"],
            "numeric package lineage",
        )
        verify(
            meta["checks"] == receipt["checks"]
            and receipt["checks"]["parameters"] == bundle["parameters"]
            and receipt["checks"]["arjv"] == bundle["arjv"],
            "effective physical parameters and independent ARJV",
        )
        met = read_json(weather / "run.json", receipt["weather_sha256"])
        verify(met["inputs"] == {k: manifest[k] for k in ("physics", "deck", "config", "start")}, "weather inputs")
        verify(
            met["counts"] == archive_panel.COUNTS
            and met["years"] == receipt["years"]
            and receipt["days"] == sum(archive_panel.COUNTS)
            and met["forcing"] == receipt["atmosphere_sha256"],
            "six-year weather contract",
        )
        forcing = read_json(panel / "receipts/forcing.json", start["forcing"])
        for i, (year, annual) in enumerate(zip(archive_panel.YEARS, met["years"], strict=True)):
            verify(
                annual["year"] == year
                and annual["days"] == 365
                and annual["first"] == archive_panel.CLOCK + i * 365 * 48 + 1
                and annual["last"] == archive_panel.CLOCK + (i + 1) * 365 * 48
                and annual["forcing_sha256"] == forcing["years"][str(year)]["sha256"]
                and set(annual["first_forcing"]) == set(archive_panel.FIRST_FIELDS),
                "annual native clock and forcing digest",
            )
        check_file(case / "initial.npz", receipt["initial_sha256"])
        check_file(case / "weather/run.json", receipt["weather_sha256"])
        check_file(case / "weather/atmosphere.npz", receipt["atmosphere_sha256"])
        check_file(weather / "atmosphere.npz", receipt["atmosphere_sha256"])
        check_file(case / "used_run.def", manifest["deck"])
        check_file(weather / "used_run.def", manifest["deck"])
    else:
        if bundle["status"] != "admitted":
            verify(
                receipt["bundle_receipt_sha256"] == bundle_sha and status == bundle["status"],
                "retained bundle rejection",
            )
    return receipt, sha(path)


def bundle_worker(args, row, selection, start, identity):
    from .memory_inputs import runtime

    t, c = perf_counter(), process_time()
    site = row["site"]
    proc, ident = runtime(args)
    path, _ = paths(args.panel, site)
    verify(not path.exists(), "bundle terminal receipt already exists")
    bundle, archive = args.panel / "bundles" / site, args.panel / "archive" / site
    verify(not bundle.exists() and not archive.exists(), "preserve partial bundle output")
    info = dict(site=site, group=GROUP, selection=selection, block=row["block"], runtime=ident, identity=identity)
    try:
        members, staging, manifest_sha = compact_archive.archive_records(args.root, row["origin"], [site])
        result = compact_archive.admit(
            args.root, row, members[site], staging, archive, bundle, selection, ident, PHYSICS, start["forcing_start"]
        )
        info.update(status="admitted", archive_manifest_sha256=manifest_sha, **result)
    except Exception as exc:
        info.update(
            status="excluded" if isinstance(exc, (ValueError, AssertionError)) else "failed",
            reason=f"{type(exc).__name__}: {exc}",
        )
    info.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    if info["peak_mib"] >= 1.5 * 1024:
        info.update(status="failed", reason="1.5 GiB historical bundle cap reached; partial files retained")
    write(path, info)
    print(site, "bundle", info["status"], info.get("reason", ""), flush=True)


def hidden_child(args, module, flags):
    archive_panel.wait_vm()
    env = dict(os.environ, **ENV, PYTHONPATH=str(WORKTREE))
    t = perf_counter()
    code = subprocess.run(
        [sys.executable, "-B", "-m", "research.monthly_coarse_graining." + module, *flags],
        cwd=WORKTREE,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    ).returncode
    return dict(returncode=code, wall_s=perf_counter() - t)


def launch_stage(args, row, phase, *, control_pending=False):
    flags = [
        "--root",
        str(args.root),
        "--panel",
        str(args.panel),
        "--cache",
        str(args.cache),
        "--cpu",
        str(args.cpu),
        "--phase",
        phase,
        "--site",
        row["site"],
    ]
    if control_pending:
        flags.append("--control-pending")
    return hidden_child(args, "confirm_inputs", flags)


def retain_bundle_failure(panel, row, selection, reason, child=None):
    path, _ = paths(panel, row["site"])
    verify(not path.exists(), "bundle receipt exists")
    write(
        path,
        dict(
            site=row["site"],
            group=GROUP,
            selection=selection,
            block=row["block"],
            status="failed",
            reason=reason,
            child=child,
        ),
    )


def retain_case_failure(panel, site, selection, bundle_sha, reason, *, status="failed", stage="worker", child=None):
    _, path = paths(panel, site)
    verify(not path.exists(), "case receipt exists")
    write(
        path,
        dict(
            site=site,
            group=GROUP,
            selection_sha256=selection,
            status=status,
            stage=stage,
            reason=reason,
            bundle_receipt_sha256=bundle_sha,
            child=child,
        ),
    )


def public_control(args, site):
    """Repeat the two public entry points and reuse the original exact comparison."""
    panel = args.panel
    dest = panel / "receipts/public-control" / site
    dest.mkdir(parents=True, exist_ok=True)
    weather, case = dest / "weather", dest / "case"
    common = [
        "--root",
        str(args.root),
        "--cache",
        str(args.cache),
        "--bundle",
        str(panel / "bundles" / site),
        "--cpu",
        str(args.cpu),
    ]
    if not (weather / "run.json").exists():
        verify(not weather.exists(), "interrupted public weather output")
        result = hidden_child(
            args, "compact_driver", common + ["--output", str(weather), "--days", *map(str, archive_panel.COUNTS)]
        )
        verify(result["returncode"] == 0, f"public weather exit {result['returncode']}")
    if not (case / "export.json").exists():
        verify(not case.exists(), "interrupted public case output")
        result = hidden_child(args, "compact_package", common + ["--weather", str(weather), "--output", str(case)])
        verify(result["returncode"] == 0, f"public package exit {result['returncode']}")
    t, c = perf_counter(), process_time()
    control = archive_panel.verify_control(panel, site, weather, case)
    verify(control["exact"], "ordinary public entrypoint control")
    control["cost"] = dict(
        weather={k: read_json(weather / "run.json")[k] for k in ("cpu_s", "wall_s", "peak_mib")},
        case={k: read_json(case / "export.json")[k] for k in ("cpu_s", "wall_s", "peak_mib")},
        comparison=dict(cpu_s=process_time() - c, wall_s=perf_counter() - t),
    )
    write(dest / "comparison.json", control)
    write(panel / "receipts/public-control.json", control)
    return control


def prepare_site(args, row, selection, start):
    panel, site = args.panel, row["site"]
    bundle_path, case_path = paths(panel, site)
    if not bundle_path.exists():
        if any((panel / folder / site).exists() for folder in ("bundles", "archive")):
            retain_bundle_failure(panel, row, selection, "interrupted historical bundle; partial files retained")
        else:
            child = launch_stage(args, row, "bundle")
            if not bundle_path.exists():
                retain_bundle_failure(
                    panel, row, selection, f"bundle worker exited {child['returncode']} without terminal receipt", child
                )
    bundle, bundle_sha = checked_bundle(panel, row, selection, start)
    control = panel / "receipts/public-control.json"
    control_failed = panel / "receipts/public-control-failure.json"
    if not case_path.exists():
        if bundle["status"] != "admitted":
            retain_case_failure(
                panel, site, selection, bundle_sha, bundle["reason"], status=bundle["status"], stage="bundle"
            )
        elif any((panel / folder / site).exists() for folder in ("cases", "weather", "receipts/work")):
            retain_case_failure(
                panel, site, selection, bundle_sha, "interrupted native preparation; partial files retained"
            )
        else:
            child = launch_stage(
                args, row, "case", control_pending=not control.exists() and not control_failed.exists()
            )
            if not case_path.exists():
                retain_case_failure(
                    panel,
                    site,
                    selection,
                    bundle_sha,
                    f"native worker exited {child['returncode']} without terminal receipt",
                    child=child,
                )
    case, _ = checked_case(panel, row, selection, start, prepared=True)
    if case["status"] == "prepared":
        try:
            if control.exists():
                report = read_json(control)
                verify(report["site"] == site and report["exact"], "existing public control identity")
            else:
                verify(not control_failed.exists(), "public control previously failed")
                report = public_control(args, site)
            case.update(status="admitted", public_control_sha256=sha(control))
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            case.update(status="failed", reason=reason, stage="public-control")
            if not control_failed.exists():
                write(control_failed, dict(site=site, selection=selection, reason=reason))
        write(case_path, case)
    return checked_case(panel, row, selection, start)


def inventory(panel, rows, selection, start):
    records, bundles = {}, {}
    for row in rows:
        site = row["site"]
        record, digest = checked_case(panel, row, selection, start)
        records[site] = dict(
            digest=digest,
            status=record["status"],
            reason=record.get("reason"),
            cpu_s=record.get("cpu_s"),
            wall_s=record.get("wall_s"),
            peak_mib=record.get("peak_mib"),
            child=record.get("child"),
        )
        bundle, bundle_sha = checked_bundle(panel, row, selection, start)
        bundles[site] = dict(
            digest=bundle_sha,
            status=bundle["status"],
            cpu_s=bundle.get("cpu_s"),
            wall_s=bundle.get("wall_s"),
            peak_mib=bundle.get("peak_mib"),
            child=bundle.get("child"),
        )
    counts = {status: sum(r["status"] == status for r in records.values()) for status in TERMINAL}
    verify(sum(counts.values()) == COUNT and list(records) == [r["site"] for r in rows], "terminal roster denominator")
    return records, bundles, counts


def cost_summary(records):
    return dict(
        cpu_s=sum(r["cpu_s"] for r in records.values() if r["cpu_s"] is not None),
        wall_s=sum(r["wall_s"] for r in records.values() if r["wall_s"] is not None),
        peak_mib=max((r["peak_mib"] for r in records.values() if r["peak_mib"] is not None), default=None),
        recorded=sum(r["cpu_s"] is not None for r in records.values()),
        scheduled=len(records),
    )


def finalize(args, rows, selection, start, supervisor_cost):
    panel = args.panel
    records, bundles, counts = inventory(panel, rows, selection, start)
    control_path = panel / "receipts/public-control.json"
    failure_path = panel / "receipts/public-control-failure.json"
    control = None
    if control_path.exists():
        control = read_json(control_path)
        site = control["site"]
        verify(
            site in records and records[site]["status"] == "admitted" and control["exact"],
            "public control final identity",
        )
        _, case_path = paths(panel, site)
        verify(read_json(case_path)["public_control_sha256"] == sha(control_path), "public control receipt SHA")
    complete = not failure_path.exists() and (control is not None or counts["admitted"] == 0)
    path, marker = panel / "inputs.json", panel / "inputs-complete.json"
    report = dict(
        selection=selection,
        receipts={site: r["digest"] for site, r in records.items()},
        bundle_receipts={site: r["digest"] for site, r in bundles.items()},
        counts=counts,
        records=records,
        bundles=bundles,
        source=start["source"],
        startup=sha(panel / "inputs-start.json"),
        forcing=start["forcing"],
        complete=complete,
        control=sha(control_path) if control is not None else None,
        control_failure=sha(failure_path) if failure_path.exists() else None,
        cost=dict(
            startup={k: start[k] for k in ("cpu_s", "wall_s")},
            supervisor=supervisor_cost,
            bundles=cost_summary(bundles),
            cases=cost_summary(records),
            public_control=None if control is None else control["cost"],
        ),
    )
    verify(not marker.exists() or path.exists(), "completion receipt without its signed input report")
    if path.exists():
        saved = read_json(path)
        verify(
            set(saved) == set(report) and all(saved[k] == v for k, v in report.items() if k != "cost"),
            "immutable final input report changed",
        )
    else:
        write(path, report)
    verify(sha(panel / "selection.json") == selection, "frozen selection changed")
    if marker.exists():
        verify(complete and read_json(marker) == dict(run=sha(path)), "immutable completion receipt")
    elif complete:
        write(marker, dict(run=sha(path)))
    verify(complete, "physical preparation terminal, public control failed or missing")


def run(args):
    from .paired_cost import pin

    verify(args.cpu == CPU, "authorized CPU14")
    pin(CPU)
    os.environ.update(ENV)
    args.root, args.panel, args.cache = (p.resolve() for p in (args.root, args.panel, args.cache))
    verify(args.root == Path("E:/ORCHIDEE-MAN-JAX").resolve() and args.root != WORKTREE, "read-only original data root")
    identity = worktree_identity()
    rows, selection = frozen(args)
    if args.phase:
        row = next((r for r in rows if r["site"] == args.site), None)
        verify(row is not None, "worker site outside confirmation roster")
        start = startup(args, selection, identity, create=False)
        if args.phase == "bundle":
            bundle_worker(args, row, selection, start, identity)
        else:
            bundle, _ = checked_bundle(args.panel, row, selection, start)
            verify(bundle["status"] == "admitted", "native worker needs admitted bundle")
            verify(not paths(args.panel, args.site)[1].exists(), "existing terminal case receipt")
            archive_panel.worker(
                SimpleNamespace(
                    root=args.root,
                    panel=args.panel,
                    cache=args.cache,
                    cpu=CPU,
                    site=args.site,
                    group=GROUP,
                    bundle=args.panel / "bundles" / args.site,
                    selection_sha=selection,
                    control_pending=args.control_pending,
                )
            )
        return
    with supervisor_lock(args.panel):
        t, c = perf_counter(), process_time()
        start = startup(args, selection, identity, create=True)
        if not (args.panel / "inputs.json").exists():
            for row in rows:
                verify(sha(args.panel / "selection.json") == selection, "frozen selection changed")
                receipt, _ = prepare_site(args, row, selection, start)
                print(row["site"], "case", receipt["status"], receipt.get("reason", ""), flush=True)
        check_file(args.panel / "receipts/forcing.json", start["forcing"])
        archive_panel.forcing_receipts(args.root, args.panel / "receipts")
        finalize(args, rows, selection, start, dict(cpu_s=process_time() - c, wall_s=perf_counter() - t))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "cache"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--cpu", type=int, default=CPU)
    p.add_argument("--phase", choices=("bundle", "case"), help=argparse.SUPPRESS)
    p.add_argument("--site", help=argparse.SUPPRESS)
    p.add_argument("--control-pending", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if (args.phase is None) != (args.site is None) or (args.control_pending and args.phase != "case"):
        p.error("invalid internal worker arguments")
    run(args)


if __name__ == "__main__":
    main()
