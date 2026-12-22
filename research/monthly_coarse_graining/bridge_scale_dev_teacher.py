"""C1 development-only, 48-year original-parameter physical reference."""

# ruff: noqa: E402
import argparse
import os
import re
import subprocess
from contextlib import contextmanager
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


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--phase", choices=("pilot", "continue", "finalize", "verify"), required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--site")
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import archive_panel, panel_labels
from . import bridge_reference as b1
from . import bridge_reference_roster as training
from . import scale2_teacher as teacher
from .compact_audit import check_file, read_json, sha
from .confirm_inputs import supervisor_lock, worktree_identity
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish
from .fit_water import scripts

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("E:/ORCHIDEE-MAN-JAX")
PANEL = Path("outputs/research/monthly_coarse_graining/compact_20261219/panel")
OUTPUT = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/scale/dev48/teacher")
PLAN = Path(__file__).with_name("BRIDGE_SCALE_DEV_PROTOCOL.md")
PROTOCOL = "af81b247d77f1734637a5c4d96069beb75e379e3e82ba61ab504c507eb09502c"
SELECTION = "9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1"
SITES = ("163.0-101.0", "259.0-097.0", "339.0-097.0", "261.0-095.0", "321.0-075.0", "237.0-069.0", "003.0-077.0")
FAILED = "229.0-117.0"
ORDER = (*SITES, FAILED)
ORIGINAL_ORDER = (*SITES[:2], FAILED, *SITES[2:])
SOURCES = tuple(dict.fromkeys(b1.SOURCES + ("bridge_scale_dev_teacher", "window_long")))
ARMS = panel_labels.ARM_PLAN["validation"]


def validate_scope(ordered, active):
    validation = tuple(s for s, group in ordered if group == "validation")
    verify(
        validation == ORIGINAL_ORDER and len(active) == len(set(active)) == 58 and not set(ORDER) & set(active),
        "frozen seven development stations, original failure and disjoint 58 training stations",
    )


def source_scope(root):
    """Only the original static selection and an existing training membership index."""
    ordered, digest = archive_panel.selection(root / PANEL / "selection.json")
    verify(digest == SELECTION, "fixed original spatial selection")
    folder = root / training.COHORT
    report = read_json(folder / "run.json", training.SHORT_SHA)
    seals = read_json(folder / "complete.json")
    verify(
        seals == dict(run=training.SHORT_SHA, cohorts=sha(folder / "cohorts.tsv")),
        "sealed expanded training membership",
    )
    active = report["sets"]["expanded"]["ordered_sites"]
    verify(
        set(active) == {r["site"] for r in report["rows"] if r["status"] == "admitted"},
        "actual expanded training membership",
    )
    validate_scope(ordered, active)


def source_row(root, site, rank):
    """Bind an exact validation label and original case using sealed metadata only."""
    verify(
        site in ORDER and 1 <= rank <= len(ORDER) and ORDER[rank - 1] == site, "registered development site and order"
    )
    panel = root / PANEL
    label_path = panel / "label-receipts" / f"{site}.json"
    label_sha = sha(label_path)
    label = read_json(label_path, label_sha)
    receipt_sha = label["case_receipt_sha256"]
    receipt = read_json(panel / "receipts" / f"{site}.json", receipt_sha)
    verify(
        label["site"] == receipt["site"] == site
        and label["group"] == receipt["group"] == "validation"
        and label["selection"] == receipt["selection_sha256"] == SELECTION
        and receipt["status"] == "admitted",
        "original validation-only admission",
    )
    common = dict(
        site=site,
        rank=rank,
        folder=PANEL.as_posix(),
        partition=SELECTION,
        group="validation",
        label_receipt=label_sha,
        case_receipt=receipt_sha,
        original_status=label["status"],
    )
    if site == FAILED:
        verify(label["status"] == "failed" and bool(label["reason"]), "original 229 physical failure")
        return dict(**common, original_reason=label["reason"])
    verify(
        label["status"] == "admitted"
        and receipt["days"] == label["days"] == panel_labels.DAYS
        and tuple(label["arms"]) == ARMS
        and label["case_sha256"] == receipt["case_sha256"],
        "complete original six-year development validation labels",
    )
    folder = panel / "cases" / site
    case = read_json(folder / "case.json", label["case_sha256"])
    met = read_json(folder / "weather/run.json", case["weather"])
    old_run = read_json(panel / "labels" / site / "run.json", label["run_sha256"])
    bundle = case["bundle"]
    bundle_receipt = read_json(panel / "bundle-receipts" / f"{site}.json", receipt["bundle_receipt_sha256"])
    verify(
        Path(receipt["case"]).resolve() == folder.resolve()
        and Path(receipt["weather"]).resolve() == (panel / "weather" / site).resolve()
        and Path(receipt["bundle"]).resolve() == (panel / "bundles" / site).resolve()
        and case["format"] == 1
        and bundle["site_code"] == bundle["start"]["site"] == site
        and bundle["panel_selection"] == SELECTION
        and bundle["physics"] == teacher.PHYSICS
        and bundle["start"]["year"] == teacher.START
        and bundle["start"]["initial_clock"] == teacher.CLOCK
        and case["native_manifest"] == receipt["bundle_sha256"]
        and bundle_receipt["site"] == site
        and bundle_receipt["group"] == "validation"
        and bundle_receipt["selection"] == SELECTION
        and bundle_receipt["status"] == "admitted"
        and bundle_receipt["manifest_sha256"] == case["native_manifest"]
        and bundle_receipt["history"] == bundle["history"]
        and bundle_receipt["parameters"] == bundle["start"]["parameter_readback"]
        and case["checks"] == receipt["checks"]
        and case["initial"] == receipt["initial_sha256"]
        and case["weather"] == receipt["weather_sha256"]
        and met["forcing"] == receipt["atmosphere_sha256"]
        and met["counts"] == [365] * 6
        and met["years"] == receipt["years"]
        and [r["year"] for r in met["years"]] == list(range(1963, 1969)),
        "original validation case, weather and restart lineage",
    )
    verify(
        old_run["format"] == 1
        and old_run["days"] == label["days"]
        and old_run["panel"] == dict(selection=SELECTION, group="validation", admission=receipt_sha, arms=list(ARMS))
        and old_run["origin"]["case"] == label["case_sha256"]
        and old_run["origin"]["bundle"] == bundle
        and old_run["origin"]["initial"] == case["initial"]
        and old_run["origin"]["weather"] == case["weather"]
        and old_run["origin"]["forcing"] == met["forcing"]
        and old_run["origin"]["mode"] == "control"
        and old_run["source"] == label["source"]
        and old_run["script"] == label["script"]
        and tuple(old_run["arms"]) == ARMS
        and {a: old_run["arms"][a]["sha"] for a in ARMS} == label["arms"],
        "six-year validation BASE archive lineage",
    )
    return dict(
        **common,
        case=label["case_sha256"],
        initial=case["initial"],
        weather=case["weather"],
        atmosphere=met["forcing"],
        bundle=case["native_manifest"],
        label_run=label["run_sha256"],
        arms=label["arms"],
    )


def old_case(args, row):
    """Replacement binding for the B1 gates, limited to admitted validation cases."""
    site = row["site"]
    verify(site in SITES and source_row(args.root, site, row["rank"]) == row, "frozen six-year development input")
    panel = args.root / PANEL
    old = read_json(panel / "cases" / site / "case.json", row["case"])
    bundle = panel / "bundles" / site
    meta = read_json(bundle / "manifest.json", row["bundle"])
    verify(
        meta == old["bundle"]
        and meta["format"] == 1
        and meta["mode"] == meta["name"] == "control"
        and "weights" not in meta
        and meta["panel_selection"] == SELECTION,
        "genuine original validation restart",
    )
    check_file(bundle / "start.pkl", meta["start"]["checkpoint_sha256"])
    check_file(bundle / "used_run.def", meta["deck"])
    check_file(args.root / "configs/orchidee_man_250919.yaml", meta["config"])
    check_file(panel / "cases" / site / "initial.npz", row["initial"])
    return bundle, meta, old


@contextmanager
def validation_gates():
    """Use the unchanged B1 worker and receipts with a strictly validation-only source.

    All workers are isolated processes. The B1 scope, source manifest and old-case
    binding are restored before any other caller can use those modules.
    """
    original, sources = teacher.old_case, b1.SOURCES
    teacher.old_case, b1.SOURCES = old_case, SOURCES
    try:
        yield
    finally:
        teacher.old_case, b1.SOURCES = original, sources


def source_identity():
    verify(sha(PLAN) == PROTOCOL, "registered C1 development-only protocol")
    return scripts(SOURCES)


def registration(args):
    verify(re.fullmatch(r"[a-f0-9]{40}", args.registration) is not None, "registered Git SHA")
    identity = worktree_identity()
    path = PLAN.relative_to(ROOT).as_posix()
    verify(
        subprocess.run(["git", "merge-base", "--is-ancestor", args.registration, "HEAD"], cwd=ROOT).returncode == 0
        and not subprocess.check_output(["git", "diff", args.registration, "--", path, "jax_orchidee"], cwd=ROOT)
        and not subprocess.check_output(["git", "status", "--porcelain", "--", path, "jax_orchidee"], cwd=ROOT),
        "registered protocol and accepted physics must be unchanged",
    )
    return identity


def header():
    return dict(
        format=1,
        protocol=PROTOCOL,
        partition=SELECTION,
        source=source_identity(),
        physics=teacher.PHYSICS,
        training_report=training.SHORT_SHA,
        training_count=58,
        order=list(ORDER),
    )


def load_plan(root):
    folder = root / OUTPUT
    plan, digest = load_sealed(folder, "selection")
    verify(
        all(plan[k] == v for k, v in header().items())
        and re.fullmatch(r"[a-f0-9]{40}", plan["registration"]) is not None
        and len(plan["rows"]) == len(ORDER)
        and [(r["site"], r["rank"]) for r in plan["rows"]] == list(zip(ORDER, range(1, 9), strict=True)),
        "sealed development selection and current sources",
    )
    source_scope(root)
    return plan, digest


def plan_selection(args, create):
    if create:
        args.output.mkdir(parents=True, exist_ok=True)
        with supervisor_lock(args.output):
            source_scope(args.root)
            rows = [source_row(args.root, site, i) for i, site in enumerate(ORDER, 1)]
            proposal = dict(**header(), registration=args.registration, rows=rows)
            if not (args.output / "selection-complete.json").exists():
                verify(not (args.output / "sites").exists(), "unsealed development output")
            publish(args.output, "selection", proposal)
    plan, digest = load_plan(args.root)
    verify(plan["registration"] == args.registration, "same registered development plan")
    return plan, digest


def prior_failure(row, selection):
    verify(row["site"] == FAILED and row["original_status"] == "failed", "original upstream failure")
    return dict(
        site=FAILED,
        rank=row["rank"],
        selection=selection,
        status="physical_failed",
        reason=row["original_reason"],
        original_status=row["original_status"],
        prior_label_receipt=row["label_receipt"],
        attempts=[],
        cost_complete=True,
        cost=dict(cpu_s=0.0, wall_s=0.0, peak_mib=0.0, bytes=0, entries=0),
        checks={},
        physical_verified=False,
    )


def retain_failure(folder, row, selection):
    dest = folder / "sites" / FAILED
    dest.mkdir(parents=True, exist_ok=True)
    with supervisor_lock(dest):
        publish(dest, "site", prior_failure(row, selection))


def validated_site(root, plan, selection, row, *, rehash):
    folder = root / OUTPUT
    site = row["site"]
    verify(source_row(root, site, row["rank"]) == row, "unchanged validation source receipts")
    if site == FAILED:
        dest = folder / "sites" / site
        report, digest = load_sealed(dest, "site")
        verify(report == prior_failure(row, selection) and not list(dest.glob("attempt-*")), "229 remains unsimulated")
        return report, digest
    with validation_gates():
        report, digest = b1.validate_site(folder, row, selection, rehash=rehash)
    for item in report["attempts"]:
        attempt = b1.attempt_path(folder, row, item["attempt"])
        start, _ = load_sealed(attempt, "start")
        verify(
            start["registration"] == plan["registration"]
            and start["source"] == plan["source"]
            and start["identity"]["physics"] == plan["physics"],
            "development reference attempt registration",
        )
    return report, digest


def summary(root, plan, selection, *, rehash):
    entries = []
    for row in plan["rows"]:
        report, digest = validated_site(root, plan, selection, row, rehash=rehash)
        entries.append(dict(**report, receipt_sha256=digest))
    return dict(
        selection=selection,
        protocol=PROTOCOL,
        registration=plan["registration"],
        denominator=len(ORDER),
        rows=entries,
        counts={s: sum(r["status"] == s for r in entries) for s in b1.TERMINAL},
        cost_complete=all(r["cost_complete"] for r in entries),
        costs=dict(
            cpu_s=sum(r["cost"]["cpu_s"] for r in entries),
            wall_s=sum(r["cost"]["wall_s"] for r in entries),
            peak_mib=max(r["cost"]["peak_mib"] for r in entries),
            bytes=sum(r["cost"]["bytes"] for r in entries),
            entries=sum(r["cost"]["entries"] for r in entries),
        ),
    )


def release(root, plan, selection):
    record, digest = load_sealed(root / OUTPUT, "reference")
    verify(
        record["selection"] == selection
        and record["protocol"] == PROTOCOL
        and record["registration"] == plan["registration"]
        and record["denominator"] == len(ORDER)
        and tuple(r["site"] for r in record["rows"]) == ORDER,
        "sealed eight-site development reference index",
    )
    return record, digest


def accepted(root, rehash=False):
    """Validate the sealed development reference index, without opening other partitions."""
    root = Path(root)
    plan, selection = load_plan(root)
    record, digest = release(root, plan, selection)
    verify(summary(root, plan, selection, rehash=rehash) == record, "changed development physical reference")
    return record, digest


def load_input(root, site, ident):
    """Revalidate one development site and return its native input and independent BASE."""
    from . import compact_package as package
    from . import shared_data
    from . import window_long as long
    from .compact_run import interval

    verify(site in ORDER, "registered development reference site")
    root = Path(root)
    plan, selection = load_plan(root)
    record, _ = release(root, plan, selection)
    i = ORDER.index(site)
    report, digest = validated_site(root, plan, selection, plan["rows"][i], rehash=True)
    verify(record["rows"][i] == dict(**report, receipt_sha256=digest), "changed development site release")
    proof = dict(
        site=site,
        status=report["status"],
        reason=report["reason"],
        physical_verified=report["physical_verified"],
        receipt=digest,
    )
    if not report["physical_verified"]:
        return None, None, proof
    folder = root / OUTPUT
    path = (folder / report["input"]).resolve()
    verify(
        path == b1.attempt_path(folder, plan["rows"][i], report["attempts"][-1]["attempt"]).resolve(),
        "sealed development attempt path",
    )
    data, origin, weather = package.load(path / "cases" / site, ident, teacher.PHYSICS, learned=False)
    static, state, params, days, weights, norm = data
    check = report["checks"]["control"]
    verify(
        weights is None
        and norm is None
        and origin["case"] == report["checks"]["case"]["case"]
        and [r["year"] for r in weather["years"]] == list(range(1963, 2011))
        and check["last_clock"] == long.END_CLOCK,
        "original native development BASE case",
    )
    target = package.read_npz(path / "control" / site / "daily.npz", check["daily"])
    case = shared_data.Case(static, state, params, interval(days, int(state.clock), 0, long.DAYS), origin)
    long.verify_case(case, target)
    return case, target, dict(**proof, input=str(path), checks=report["checks"])


def pilot_entry(root, plan, selection, rehash):
    report, digest = validated_site(root, plan, selection, plan["rows"][0], rehash=rehash)
    return dict(
        selection=selection, row=dict(**report, receipt_sha256=digest), ready=report["status"] != "technical_failed"
    )


def supervise(args):
    verify(
        args.root.resolve() == DATA_ROOT.resolve() and args.output.resolve() == (args.root / OUTPUT).resolve(),
        "registered development-only physical root and output",
    )
    verify(
        psutil.Process().cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()),
        "single CPU, original double-precision environment",
    )
    verify((args.phase == "continue") == (args.site is not None), "site argument only for continuation")
    identity = registration(args)
    plan, selection = plan_selection(args, create=args.phase == "pilot")
    provenance = dict(registration=args.registration, selection=selection, source=plan["source"], identity=identity)
    folder = args.output
    if args.phase == "pilot":
        retain_failure(folder, plan["rows"][-1], selection)
        with validation_gates():
            b1.run_site(args, plan["rows"][0], selection, provenance)
        report = pilot_entry(args.root, plan, selection, True)
        publish(folder, "pilot", report)
    else:
        pilot, _ = load_sealed(folder, "pilot")
        verify(
            pilot["ready"] and pilot == pilot_entry(args.root, plan, selection, False), "completed development pilot"
        )
        if args.phase == "continue":
            verify(args.site in SITES[1:], "only the six preregistered remaining development sites")
            row = plan["rows"][ORDER.index(args.site)]
            with validation_gates():
                report = b1.run_site(args, row, selection, provenance)
        elif args.phase == "finalize":
            report = summary(args.root, plan, selection, rehash=True)
            publish(folder, "reference", report)
        else:
            report, _ = accepted(args.root, rehash=True)
    verify(plan["source"] == source_identity(), "running development source changed")
    print(args.phase, report.get("counts", report.get("status", report.get("ready"))), flush=True)
    return report


if __name__ == "__main__":
    cli.root = cli.root.resolve()
    cli.output = cli.output.resolve()
    cli.cache = cli.cache.resolve()
    supervise(cli)
