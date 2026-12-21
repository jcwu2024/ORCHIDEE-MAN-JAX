"""B10 末步权重复用已冻结开发站和长期预报入口。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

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
    for name in ("root", "cache", "output", "fit"):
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

from . import batch_assess as batch
from . import bridge_assess as original
from . import capacity_assess as capacity
from . import scale_base_assess as cross
from . import seed_assess as evaluator
from . import shared_assess, shared_score, spatial_evidence, weak_directions
from . import window_assess as dev
from . import window_long as long
from . import window_review as review
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = original.ROOT
BASE = original.BRIDGE / "pair"
PLAN = Path(__file__).with_name("BRIDGE_PAIR_PROTOCOL.md")
PLAN_SHA = "454f46e4dea451d60706d7f0dbc017c7e04f98f51606d375780b36b4a15e4793"
OBJECTIVES = ("grouped", "base", "response", "joint")
SEEDS = (43, 71)
KINDS = ("validation", "long")
STEPS = 232


def protocol_digest():
    digest = sha(PLAN)
    verify(digest == PLAN_SHA, "registered B10 training protocol")
    return digest


def source_ids():
    return batch.source_ids() | scripts(("bridge_assess", "bridge_pair_fit", "bridge_pair_assess"))


def fit_location(root, fit):
    path = Path(fit).resolve()
    base = (root / BASE / "fit").resolve()
    verify(path.is_relative_to(base), "B10 fit root")
    parts = path.relative_to(base).parts
    verify(len(parts) == 2 and parts[0] in OBJECTIVES and parts[1] in ("43", "71"), "B10 fit objective and seed")
    return parts[0], int(parts[1])


def training_sites(root, meta, kind, objective, seed):
    """B10 has a different final step and initialization, with the original 58-site roster."""
    verify(
        kind in KINDS
        and objective in OBJECTIVES
        and seed in SEEDS
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["objective"] == objective
        and meta["contract"]["seed"] == seed
        and meta["contract"]["protocol"] == protocol_digest()
        and meta["completed"] == STEPS
        and meta["control"] is False
        and meta["network"] == evaluator.network("m48", seed)
        and meta["parameters"] == evaluator.COUNTS["m48"]
        and meta["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS)
        and meta["roster"]["group"] == "train"
        and meta["rate"] == 0.0001
        and meta["epochs"] == 4,
        "registered B10 final checkpoint",
    )
    rows = meta["roster"]["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(len(rows) == len(active) == 58, "B10 training cohort")
    expected = {s: 24 if s in long.MAIN else 6 for s in active}
    verify(set(long.MAIN) <= active and meta["contract"]["years"] == expected, "B10 training windows")
    start = meta["starting"]
    historical = original.CONTROL[seed]
    verify(
        start["step"] == 1450
        and start["network"] == meta["network"]
        and start["report"] == historical["fit"]
        and start["weights"] == historical["weights"]
        and start["folder"] == original.historical_path(root, "fit", seed).relative_to(root).as_posix(),
        "B10 same-seed original M48 initialization",
    )
    return active


def verified_fit(root, fit, kind):
    from . import bridge_pair_fit

    objective, seed = fit_location(root, fit)
    meta = bridge_pair_fit.verify_fit(root, Path(fit))
    active = training_sites(root, meta, kind, objective, seed)
    ck = shared_assess.provenance(Path(fit), STEPS, meta["roster"])
    verify(ck["network"] == meta["network"] and ck["step"] == STEPS, "B10 final weights")
    return meta, active, ck


def check_unchanged(fit, meta, ck, source):
    verify(
        source == source_ids()
        and protocol_digest() == meta["contract"]["protocol"]
        and shared_assess.provenance(fit, STEPS, meta["roster"]) == ck
        and spatial_evidence.digest(fit / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"],
        "changed B10 checkpoint or evaluator source",
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed physical data root")
    verify(
        args.output.resolve().is_relative_to((args.root / BASE / "assess").resolve()) and not args.output.exists(),
        "new B10 assessment directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()
    meta, active, ck = verified_fit(args.root, args.fit, args.kind)
    verify(meta["runtime"] == ident, "B10 training runtime")
    original_roster = capacity.original_roster(args.root, meta, active, args.kind)
    source, protocol = source_ids(), batch.protocol_digest()
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
        fit_kind="pair",
        objective=meta["objective"],
        training_protocol=meta["contract"]["protocol"],
        starting=meta["starting"],
        variant=meta["variant"],
        seed=meta["contract"]["seed"],
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        worktree=worktree,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=protocol,
        fit=ck,
        fit_path=str(args.fit.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        **evaluator.fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        builds={},
        sites={},
    )
    verify(record["physics"] == meta["physics"], "accepted physical tree")
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = original.development_roster(panel, active)
        record.update(roster=roster, plan=protocol, arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, original_roster)
        record.update(
            roster=meta["roster"],
            reference_roster=original_roster,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    forecasts = evaluator.predictors(args.fit, meta, ck, record["builds"])
    args.output.mkdir(exist_ok=False, parents=True)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B10 assessment memory/CPU limit")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(site, entry["status"], *(f"{b}={entry[b]['status']}" for b in dev.BACKENDS), flush=True)
        verify(original.development_roster(panel, active) == roster, "development roster changed")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                site,
                entry["role"],
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(long.frozen_references(args.root, original_roster)[2] == manifests, "long reference receipts changed")
        summary = long.summarize(record["sites"])
    verify(
        capacity.original_roster(args.root, meta, active, args.kind) == original_roster,
        "reference training roster changed",
    )
    check_unchanged(args.fit, meta, ck, source)
    verify(protocol == batch.protocol_digest(), "changed B5 scoring protocol")
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", capacity.seal(record, sha(args.output / "run.json")))
    return record


def readback(root, folder, ident):
    """重新读回原指标、物理参考和逐日/终态门限。"""
    root, folder = Path(root), Path(folder)
    verify(
        root.resolve() == ROOT.resolve() and folder.resolve().is_relative_to((root / BASE / "assess").resolve()),
        "B10 assessment root",
    )
    record, digest = weak_directions.complete_report(folder)
    fit, kind = Path(record["fit_path"]), record["kind"]
    meta, active, ck = verified_fit(root, fit, kind)
    source, protocol = source_ids(), batch.protocol_digest()
    verify(
        record["fit_kind"] == "pair"
        and record["objective"] == meta["objective"]
        and record["starting"] == meta["starting"]
        and record["training_protocol"] == meta["contract"]["protocol"]
        and meta["runtime"] == ident,
        "B10 fit label and initial checkpoint",
    )
    evaluator.verify_receipt(record, digest, read_json(folder / "complete.json"), meta, ck, ident, source, protocol)
    original_roster = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        evaluator.verify_development(record, original.development_roster(root / long.PANEL, active), protocol)
        successful = review.check_validation(root, folder, record, ident, {})
    else:
        evaluator.verify_long(record, meta, original_roster)
        successful = review.check_long(root, folder, record, ident)
    verify(
        sha(folder / "run.json") == digest and read_json(folder / "complete.json") == capacity.seal(record, digest),
        "changed B10 forecast receipt",
    )
    check_unchanged(fit, meta, ck, source)
    return record, digest, successful


if __name__ == "__main__":
    run(cli)
