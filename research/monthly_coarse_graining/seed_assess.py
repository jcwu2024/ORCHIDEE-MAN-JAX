"""Evaluate repeated-seed fits with the frozen development and long-window diagnostics."""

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


# Pin before numerical imports in the CLI.
# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import architecture_assess as architecture
from . import architecture_predict as predict
from . import capacity_assess as capacity
from . import rooted_assess, shared_assess, shared_score, spatial_evidence, weak_directions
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

SOURCES = tuple(dict.fromkeys(architecture.SOURCES + ("seed_fit", "seed_assess")))
TASKS = ("core29", "expanded")
SEEDS = (43, 71)
COUNTS = dict(m48=34512, m96=75504, attention=34680, timescale=34512)


def source_ids():
    from . import seed_fit

    return scripts(tuple(dict.fromkeys(SOURCES + tuple(seed_fit.SOURCES))))


def protocol_digest():
    from .seed_fit import PLAN, PLAN_SHA

    protocol = sha(PLAN.read_bytes())
    verify(protocol == PLAN_SHA, "registered repeat-seed protocol")
    return protocol


def network(variant, seed):
    verify(variant in COUNTS and seed in SEEDS, "repeat-seed candidate")
    config = dict(seed=seed, width=24, memory=96 if variant == "m96" else 48)
    if variant in architecture.VARIANTS:
        config["variant"] = variant
    return config


def training_sites(meta, kind):
    variant, task, roster = meta["variant"], meta["task"], meta["roster"]
    seed = meta["contract"]["seed"]
    verify(
        task in TASKS
        and kind in ("validation", "long")
        and meta["mode"] == "short"
        and meta["control"] is False
        and meta["network"] == network(variant, seed)
        and meta["parameters"] == COUNTS[variant]
        and meta["completed"] == capacity.STEPS[task]
        and meta["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == list(weak_directions.FIT_ARMS)
        and roster["group"] == "train",
        "registered final repeat-seed checkpoint",
    )
    rows = roster["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    count = capacity.COUNTS[task]
    verify(
        len(active) == count and len({r["site"] for r in rows}) == len(rows) == (32 if task == "core29" else count),
        "actual repeat-seed training roster",
    )
    verify(meta["contract"]["years"] == dict.fromkeys(active, 6), "six-year repeat-seed training only")
    return active


def verified_fit(root, fit, kind):
    from .seed_fit import verify_fit

    meta = verify_fit(root, fit, pre=False)
    active = training_sites(meta, kind)
    ck = shared_assess.provenance(fit, meta["completed"], meta["roster"])
    verify(
        ck["network"] == meta["network"] and meta["contract"]["protocol"] == protocol_digest(),
        "repeat-seed fit identity",
    )
    return meta, active, ck


def fingerprints(ck, physics):
    # Preserve the evaluator identities of the corresponding seed-17 family.
    if "variant" in ck["network"]:
        return architecture.fingerprints(ck, physics)
    return capacity.fingerprints(ck, physics)


def predictors(fit, meta, ck, builds):
    variant = meta["variant"]
    if variant in architecture.VARIANTS:
        from .seed_fit import restore

        item = meta["checkpoints"][str(ck["step"])]
        verify(
            item["sha"] == ck["weights"] and ck["network"] == meta["network"], "architectural repeat-seed checkpoint"
        )
        p, norm = restore(fit / item["file"], ck["weights"], ck["network"])
        return {b: predict.Predict(p, norm, variant, b, builds) for b in dev.BACKENDS}
    verify(variant in ("m48", "m96"), "rooted repeat-seed variant")
    strict = rooted_assess.Rooted(fit, ck)
    return dict(strict=strict, signed=weak_directions.Signed(strict, builds))


def check_unchanged(fit, meta, ck, source, protocol):
    verify(
        source == source_ids()
        and protocol == protocol_digest()
        and shared_assess.provenance(fit, meta["completed"], meta["roster"]) == ck
        and spatial_evidence.digest(fit / meta["checkpoints"][str(meta["completed"])]["file"]) == ck["weights"],
        "changed repeat-seed checkpoint, protocol or evaluator source",
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    worktree = worktree_identity()
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "fixed physical data root")
    meta, active, ck = verified_fit(args.root, args.fit, args.kind)
    original = capacity.original_roster(args.root, meta, active, args.kind)
    source, protocol = source_ids(), protocol_digest()
    record = dict(
        **identity(args),
        format=1,
        kind=args.kind,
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
    forecasts = predictors(args.fit, meta, ck, record["builds"])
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
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(site, entry["status"], *(f"{b}={entry[b]['status']}" for b in dev.BACKENDS), flush=True)
        verify(cross.development_roster(panel, active) == roster, "development roster changed")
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
        verify(
            spatial_evidence.digest(args.root / long.OLD_LONG / "manifest.json") == manifests["original"]
            and spatial_evidence.digest(args.root / long.NEW_LONG / "long-ext.json") == manifests["extension"]
            and spatial_evidence.digest(args.root / long.NEW_LONG / "selection.json")
            == manifests["extension_selection"],
            "long reference receipts changed",
        )
        summary = long.summarize(record["sites"])
    verify(
        capacity.original_roster(args.root, meta, active, args.kind) == original, "reference training roster changed"
    )
    check_unchanged(args.fit, meta, ck, source, protocol)
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", capacity.seal(record, spatial_evidence.digest(args.output / "run.json")))
    return record


def verify_receipt(record, digest, complete, meta, ck, ident, source, protocol):
    """Bind a saved report to the verified repeat-seed fit before reading any reference arrays."""
    kind = record["kind"]
    verify(
        record["format"] == 1
        and record["status"] == "complete"
        and record["variant"] == meta["variant"]
        and record["seed"] == meta["contract"]["seed"]
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["network"] == meta["network"]
        and record["parameters"] == meta["parameters"]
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
        and complete == capacity.seal(record, digest),
        "repeat-seed assessment receipt",
    )
    verify(
        all(record[k] == v for k, v in fingerprints(ck, meta["physics"]).items()), "repeat-seed forecast fingerprint"
    )


def verify_development(record, roster, protocol):
    verify(
        record["roster"] == roster and record["plan"] == protocol and record["historical"] == {},
        "development roster and repeated-seed prediction identity",
    )


def verify_long(record, meta, original):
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


def readback(root, folder, ident):
    """Reverify the repeated-seed checkpoint and both original raw-array review gates."""
    root, folder = Path(root), Path(folder)
    record, digest = weak_directions.complete_report(folder)
    fit, kind = Path(record["fit_path"]), record["kind"]
    meta, active, ck = verified_fit(root, fit, kind)
    source, protocol = source_ids(), protocol_digest()
    verify_receipt(record, digest, read_json(folder / "complete.json"), meta, ck, ident, source, protocol)
    original = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        verify_development(record, cross.development_roster(root / long.PANEL, active), protocol)
        successful = review.check_validation(root, folder, record, ident, {})
    else:
        verify_long(record, meta, original)
        successful = review.check_long(root, folder, record, ident)
    verify(
        spatial_evidence.digest(folder / "run.json") == digest
        and read_json(folder / "complete.json") == capacity.seal(record, digest),
        "forecast receipts changed during readback",
    )
    check_unchanged(fit, meta, ck, source, protocol)
    return record, digest, successful


if __name__ == "__main__":
    run(cli)
