"""Autonomous validation and independent raw readback for the wider-memory fits."""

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


# Establish the single-CPU environment before importing numerical modules.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import rooted_assess, shared_assess, shared_data, shared_score, signed_audit, spatial_evidence, weak_directions
from . import scale_base_assess as cross
from . import window_assess as dev
from . import window_long as long
from . import window_review as review
from .compact_audit import read_json
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("CAPACITY_PROTOCOL.md")
SOURCES = tuple(dict.fromkeys(review.SOURCES + ("capacity_fit", "capacity_assess")))
NETWORK = dict(seed=17, width=24, memory=96)
PARAMETERS = 75504
STEPS = dict(core29=730, expanded=1450, matched=730, **{"10A": 250, "10B": 250})
COUNTS = dict(core29=29, expanded=58, matched=58, **{"10A": 10, "10B": 10})
LONG_TASKS = ("core29", "expanded", "matched")


def training_sites(meta, kind):
    task, mode, roster = meta["task"], meta["mode"], meta["roster"]
    verify(
        task in STEPS
        and (mode == "short" or (mode == "extended" and task in ("core29", "expanded")))
        and kind in ("validation", "long")
        and (kind != "long" or task in LONG_TASKS)
        and meta["network"] == NETWORK
        and meta["parameters"] == PARAMETERS
        and meta["completed"] == STEPS[task]
        and meta["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS)
        and roster["group"] == "train",
        "registered final wider-memory checkpoint",
    )
    rows = roster["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(
        len(active) == COUNTS[task]
        and len({r["site"] for r in rows}) == len(rows) == (32 if task == "core29" else COUNTS[task]),
        "actual wider-memory training roster",
    )
    years = {s: 24 if mode == "extended" and s in long.MAIN else 6 for s in active}
    verify(
        meta["contract"]["years"] == years and (mode != "extended" or set(long.MAIN) <= active),
        "registered wider-memory years",
    )
    return active


def verified_fit(root, fit, kind):
    from .capacity_fit import verify_fit

    meta = verify_fit(root, fit)
    active = training_sites(meta, kind)
    ck = shared_assess.provenance(fit, meta["completed"], meta["roster"])
    verify(ck["network"] == NETWORK, "verified wider-memory checkpoint")
    return meta, active, ck


def original_roster(root, meta, active, kind):
    if meta["task"] == "core29":
        roster = shared_data.roster(root / long.PANEL, "train")
        verify(roster == meta["roster"], "original 32-name core29 training roster")
        return roster
    if kind == "long":
        return cross.reference_roster(root, active)
    return None


def fingerprints(ck, physics):
    return dict(
        candidate=shared_assess.fingerprint("rooted", ck, physics, scripts(rooted_assess.Rooted.sources)),
        signed_candidate=shared_assess.fingerprint("signed_rooted", ck, physics, scripts(signed_audit.SOURCES)),
    )


def check_unchanged(fit, meta, ck, source, protocol):
    verify(
        source == scripts(SOURCES)
        and protocol == sha(PLAN.read_bytes())
        and shared_assess.provenance(fit, meta["completed"], meta["roster"]) == ck
        and spatial_evidence.digest(fit / meta["checkpoints"][str(meta["completed"])]["file"]) == ck["weights"],
        "changed checkpoint, protocol or evaluator source",
    )


def seal(record, digest):
    receipt = dict(run=digest, group="validation" if record["kind"] == "validation" else "train")
    if record["kind"] == "long":
        receipt["mode"] = record["mode"]
    return receipt


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "fixed physical data root")
    meta, active, ck = verified_fit(args.root, args.fit, args.kind)
    original = original_roster(args.root, meta, active, args.kind)
    source, protocol = scripts(SOURCES), sha(PLAN.read_bytes())
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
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
        **fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        builds={},
        sites={},
    )
    verify(record["physics"] == meta["physics"], "accepted physical tree")
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = cross.development_roster(panel, active)
        record.update(roster=roster, plan=protocol, arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, original)
        record.update(
            roster=meta["roster"],
            reference_roster=original,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    rooted = rooted_assess.Rooted(args.fit, ck)
    predictors = dict(strict=rooted, signed=weak_directions.Signed(rooted, record["builds"]))
    args.output.mkdir(exist_ok=False, parents=True)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], predictors, args.output / site)
            record["sites"][site] = entry
            persist()
            print(site, entry["status"], *(f"{b}={entry[b]['status']}" for b in dev.BACKENDS), flush=True)
        verify(cross.development_roster(panel, active) == roster, "development roster changed")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, predictors, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                site,
                entry["role"],
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(
            spatial_evidence.digest(args.root / long.OLD_LONG / "manifest.json") == manifests["original"]
            and spatial_evidence.digest(args.root / long.NEW_LONG / "long-ext.json") == manifests["extension"]
            and spatial_evidence.digest(args.root / long.NEW_LONG / "selection.json")
            == manifests["extension_selection"],
            "long reference receipts changed",
        )
        summary = long.summarize(record["sites"])
    verify(original_roster(args.root, meta, active, args.kind) == original, "reference training roster changed")
    check_unchanged(args.fit, meta, ck, source, protocol)
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", seal(record, spatial_evidence.digest(args.output / "run.json")))
    return record


def readback(root, folder, ident):
    """Verify the registered wider fit and raw autonomous arrays through both original review gates."""
    root, folder = Path(root), Path(folder)
    record, digest = weak_directions.complete_report(folder)
    fit = Path(record["fit_path"])
    kind = record["kind"]
    meta, active, ck = verified_fit(root, fit, kind)
    source, protocol = scripts(SOURCES), sha(PLAN.read_bytes())
    verify(
        record["format"] == 1
        and record["status"] == "complete"
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["network"] == NETWORK
        and record["parameters"] == PARAMETERS
        and record["source"] == source
        and record["protocol"] == protocol
        and record["fit"] == ck
        and record["physics"] == meta["physics"]
        and record["training_roster"] == meta["roster"]
        and record["training_windows"] == meta["contract"]["years"]
        and record["group"] == ("validation" if kind == "validation" else "train")
        and record["obs"] == list(OBS)
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["runtime"] == ident
        and record["environment"] == ENV
        and read_json(folder / "complete.json") == seal(record, digest),
        "wider-memory assessment receipt",
    )
    verify(
        all(record[k] == v for k, v in fingerprints(ck, meta["physics"]).items()), "wider-memory forecast fingerprint"
    )
    original = original_roster(root, meta, active, kind)
    if kind == "validation":
        verify(
            record["roster"] == cross.development_roster(root / long.PANEL, active)
            and record["plan"] == protocol
            and record["historical"] == {},
            "development roster and new-weight prediction identity",
        )
        successful = review.check_validation(root, folder, record, ident, {})
    else:
        verify(
            record["roster"] == meta["roster"]
            and record["reference_roster"] == original
            and record["windows"] == {k: list(v) for k, v in long.WINDOWS.items()}
            and record["score_floor"] == list(shared_score.FLOOR)
            and tuple(record["sites"]) == long.SITES,
            "fixed long diagnostic roster and windows",
        )
        for site, item in record["sites"].items():
            role = "main" if site in long.MAIN else "additional" if site == long.EXTRA else "original_physical_failure"
            verify(item["role"] == role, "long diagnostic denominator")
        successful = review.check_long(root, folder, record, ident)
    verify(
        spatial_evidence.digest(folder / "run.json") == digest
        and read_json(folder / "complete.json") == seal(record, digest),
        "forecast receipts changed during readback",
    )
    check_unchanged(fit, meta, ck, source, protocol)
    return record, digest, successful


if __name__ == "__main__":
    run(cli)
