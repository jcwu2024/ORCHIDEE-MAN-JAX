"""Run the original 24-year five-arm label worker against a B15 source row."""

import argparse
import os
import re
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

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
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("selection", "registration", "site"):
        parser.add_argument("--" + key, required=True)
    for key in ("cpu", "attempt"):
        parser.add_argument("--" + key, type=int, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import psutil

from . import bridge_reference as base
from . import scale2_long as long
from . import scale2_teacher as teacher
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish
from .fit_water import scripts

ARMS = long.ARMS
ARM_STATUSES = ("admitted", "physical_failed", "technical_failed", "not_attempted")


def source_path(root, row):
    path = Path(row["folder"])
    verify(
        not path.is_absolute()
        and ".." not in path.parts
        and row["pool"] in ("existing", "candidate")
        and re.fullmatch(r"[0-9a-f]{64}", row["partition"]) is not None,
        "B15 source folder and partition",
    )
    return base.source_path(root, row)


@contextmanager
def source_gates(root, row, cpu):
    """Bind both unchanged original modules, independently restoring each alias."""
    source = source_path(root, row)
    original = long.roster
    with base.existing_gates(source, row, cpu):
        long.roster = SimpleNamespace(
            OLD=source,
            DAYS=original.DAYS,
            expand_selection=SimpleNamespace(ORIGINAL_SHA=row["partition"]),
        )
        try:
            yield source
        finally:
            long.roster = original


def source_preflight(args, row):
    """Recheck both original receipt paths and bind their exact partition."""
    source = source_path(args.root, row)
    verify(
        teacher.roster.OLD == long.roster.OLD == source
        and teacher.roster.expand_selection.ORIGINAL_SHA
        == long.roster.expand_selection.ORIGINAL_SHA
        == row["partition"],
        "source alias disagreement",
    )
    original = teacher.old_case(args, row)
    label = read_json(source / "label-receipts" / f"{row['site']}.json", row["label_receipt"])
    verify(
        label["site"] == row["site"]
        and label["group"] == "train"
        and label["selection"] == row["partition"]
        and label["case_sha256"] == row["case"]
        and label["days"] == long.roster.DAYS
        and tuple(label["arms"]) == ARMS,
        "ordinary training label partition",
    )
    return original


@contextmanager
def stage_adapter(args):
    """Use the original process supervisor; replace only its label-worker command."""
    original = teacher.stage_spec

    def stage_spec(options, row, attempt, stage):
        if stage != "labels":
            return original(options, row, attempt, stage)
        flags = [
            "--output",
            str(args.output),
            "--cache",
            str(args.cache),
            "--registration",
            args.registration,
            "--selection",
            args.selection,
            "--cpu",
            str(args.cpu),
            "--site",
            row["site"],
            "--attempt",
            str(int(attempt.name[-2:])),
        ]
        return "bridge_expand_labels", flags, attempt / "labels-result.json"

    teacher.stage_spec = stage_spec
    try:
        yield
    finally:
        teacher.stage_spec = original


def label_state(folder, row, case, physical, rehash=True):
    """Read partial journal metadata, without granting training admission."""
    path = folder / "labels" / row["site"] / "run.json"
    if not path.exists():
        return dict(run=None, arms={}, arm_status={})
    record = read_json(path)
    verify(
        record["origin"]["case"] == case["case"]
        and record["old_labels"] == row["label_run"]
        and record["physical"] == physical["receipt"]
        and record["days"] == long.DAYS
        and record["source"] == scripts(long.SOURCE)
        and record["script"] == scripts(("daily_labels",))
        and record["method"] == scripts(("scale2_long",)),
        "B15 partial label journal lineage",
    )
    arms = {name: arm["sha"] for name, arm in record["arms"].items()}
    statuses = {name: value["status"] for name, value in record["arm_status"].items()}
    verify(
        set(statuses) <= set(ARMS)
        and set(arms) == {name for name, status in statuses.items() if status == "admitted"}
        and all(status in ARM_STATUSES[:-1] for status in statuses.values()),
        "label journal arm status",
    )
    for name, digest in arms.items():
        if rehash:
            check_file(path.parent / (name + ".npz"), digest)
    return dict(run=sha(path), arms=arms, arm_status=statuses)


def label_result(folder, row, case, physical, *, rehash=True):
    """Validate a sealed worker result and its journal, including nonadmitted arms."""
    result, digest = load_sealed(folder, "labels-result")
    verify(
        result["status"] in teacher.TERMINAL and ((result["reason"] is None) == (result["status"] == "admitted")),
        "label worker result",
    )
    if result.get("journal_error"):
        verify(
            result["status"] == "technical_failed" and not result["arms"] and not result["arm_status"],
            "unreadable partial journal",
        )
        path = folder / "labels" / row["site"] / "run.json"
        verify(result["run"] == (sha(path) if path.exists() else None), "partial journal digest")
    else:
        state = label_state(folder, row, case, physical, rehash)
        verify(all(result[k] == v for k, v in state.items()), "label worker and run journal")
    return result, digest


def worker(args):
    """Isolated subprocess, reached only by the registered parent stage."""
    from . import bridge_expand_reference as reference

    args.root, args.output, args.cache = (p.resolve() for p in (args.root, args.output, args.cache))
    verify(
        args.root == base.DATA_ROOT.resolve()
        and args.output == (args.root / reference.roster.OUTPUT).resolve()
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B15 label worker scope",
    )
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    verify(proc.cpu_affinity() == [args.cpu], "label worker affinity")
    _, selection, rows = reference.plan_contract(args.output)
    provenance = reference.registration(args, selection)
    (row,) = [r for r in rows if r["site"] == args.site]
    attempt = base.attempt_path(args.output, row, args.attempt)
    start, _ = load_sealed(attempt, "start")
    verify(
        start["site"] == row["site"]
        and start["rank"] == row["rank"]
        and start["attempt"] == args.attempt
        and start["selection"] == selection
        and start["registration"] == provenance["registration"]
        and start["source"] == provenance["source"]
        and start["cpu"] == args.cpu
        and all(start["identity"][k] == provenance["identity"][k] for k in ("worktree", "physics", "python", "module")),
        "label worker start provenance",
    )
    physical, _ = load_sealed(attempt, "physical")
    reference.validate_physical(attempt, row, physical)
    t, c = perf_counter(), process_time()
    with source_gates(args.root, row, args.cpu):
        source_preflight(args, row)
        try:
            result = long.label_site(args, row, attempt, physical["case"], physical["control"])
        except Exception as exc:
            # The original worker catches the exercised physical gate per arm.
            # An exception outside those arm gates is a technical interruption.
            result = dict(status="technical_failed", reason=f"{type(exc).__name__}: {exc}")
            try:
                result.update(label_state(attempt, row, physical["case"], physical["control"]))
            except Exception as journal:
                path = attempt / "labels" / row["site"] / "run.json"
                result.update(
                    run=sha(path) if path.exists() else None,
                    arms={},
                    arm_status={},
                    journal_error=f"{type(journal).__name__}: {journal}",
                )
            result.update(
                cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
            )
    verify(scripts(reference.SOURCES) == provenance["source"], "label worker code changed")
    publish(attempt, "labels-result", result)


if __name__ == "__main__":
    worker(cli)
