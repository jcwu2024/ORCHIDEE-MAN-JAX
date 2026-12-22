"""B18 轮换训练权重的原开发站与原长期站预报。"""

import argparse
import os
import re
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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--kind", choices=("validation", "long"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_pair_assess as pair
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT, SEEDS, KINDS, STEPS = pair.ROOT, pair.SEEDS, pair.KINDS, pair.STEPS
BASE = pair.original.BRIDGE / "direction"
ASSESS = BASE / "assess"
PLAN = Path(__file__).with_name("BRIDGE_DIRECTION_PROTOCOL.md")
PROTOCOL = "1285986ab17703ad4fcd30bd7790a3c680d6d364fff51845f4aab0abeaf337b7"
OBJECTIVE = "rotate"


def protocol_digest():
    digest = sha(PLAN)
    verify(digest == PROTOCOL, "registered B18 protocol")
    return digest


def source_ids():
    from . import bridge_direction_fit

    return pair.source_ids() | scripts((*bridge_direction_fit.SOURCES, "bridge_direction_assess"))


def fit_path(root, seed):
    verify(seed in SEEDS, "B18 fit seed")
    return root / BASE / "fit" / str(seed)


def joint_path(root, seed):
    verify(seed in SEEDS, "B18 joint seed")
    return root / pair.BASE / "fit" / "joint" / str(seed)


def forecast_path(root, seed, kind):
    verify(seed in SEEDS and kind in KINDS, "B18 forecast scope")
    return root / ASSESS / str(seed) / kind


def rotation_proof(meta):
    contract = meta["contract"]
    return {k: contract[k] for k in ("selection", "teacher", "rotated_sites", "schedule", "original_schedule", "joint")}


def training_sites(meta, joint, seed, kind):
    """Verify the original M48 recipe, allowing only B18's direction rotation."""
    verify(
        kind in KINDS
        and seed in SEEDS
        and meta["task"] == joint["task"] == "expanded"
        and meta["mode"] == joint["mode"] == "extended"
        and meta["variant"] == joint["variant"] == "m48"
        and meta["objective"] == joint["objective"] == "joint"
        and meta["rotation"] == OBJECTIVE
        and meta["completed"] == joint["completed"] == STEPS
        and meta["control"] is joint["control"] is False
        and meta["network"] == joint["network"] == pair.evaluator.network("m48", seed)
        and meta["parameters"] == joint["parameters"] == pair.evaluator.COUNTS["m48"]
        and meta["physics"] == joint["physics"] == pair.long.long_panel.PHYSICS
        and meta["arms"] == joint["arms"] == list(pair.weak_directions.FIT_ARMS)
        and meta["roster"] == joint["roster"]
        and meta["roster"]["group"] == "train"
        and meta["starting"] == joint["starting"]
        and meta["starting"]["step"] == 1450
        and meta["initial"] == joint["initial"]
        and meta["rate"] == joint["rate"] == 0.0001
        and meta["epochs"] == joint["epochs"] == 4
        and meta["batch"] == joint["batch"] == 5,
        "B18 matched original M48 and B10 joint recipe",
    )
    contract, before = meta["contract"], joint["contract"]
    verify(
        contract["protocol"] == protocol_digest()
        and before["protocol"] == pair.protocol_digest()
        and contract["rotation"] == OBJECTIVE
        and contract["seed"] == before["seed"] == seed
        and contract["updates"] == before["updates"] == STEPS
        and contract["normalization_years"] == before["normalization_years"] == 6
        and contract["total_years"] == before["total_years"] == 9840
        and contract["coefficients"] == before["coefficients"] == [1, 1]
        and contract["original_schedule"] == before["schedule"]
        and all(contract[k] == before[k] for k in ("inputs", "catalog", "years", "epochs", "batch", "rate")),
        "B18 unchanged ordinary windows, exposure and original training recipe",
    )
    rows = meta["roster"]["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    proof = rotation_proof(meta)
    rotated = proof["rotated_sites"]
    verify(
        len(rows) == len(active) == 58
        and set(pair.long.MAIN) <= active
        and contract["years"] == {s: 24 if s in pair.long.MAIN else 6 for s in active}
        and isinstance(rotated, list)
        and len(rotated) == len(set(rotated)) <= 38
        and set(rotated) <= active - set(pair.long.MAIN)
        and all(
            re.fullmatch(r"[0-9a-f]{64}", proof[k])
            for k in ("selection", "teacher", "schedule", "original_schedule", "joint")
        ),
        "B18 training roster and frozen rotation proof",
    )
    return active


def verified_fit(root, seed, kind):
    from . import bridge_direction_fit as fit
    from . import bridge_direction_plan as plan

    path = fit_path(root, seed)
    verify(plan.BASE == BASE and plan.PLAN_SHA == protocol_digest(), "B18 registered fit location")
    meta = fit.verify_fit(root, path)
    joint, existing, joint_ck = pair.verified_fit(root, joint_path(root, seed), kind)
    active = training_sites(meta, joint, seed, kind)
    ck = pair.shared_assess.provenance(path, STEPS, meta["roster"])
    verify(
        active == existing
        and ck["network"] == meta["network"]
        and ck["step"] == STEPS
        and meta["contract"]["joint"] == joint_ck["report"]
        and meta["source"] == scripts(fit.SOURCES),
        "B18 final checkpoint, source and B10 joint comparator",
    )
    return path, meta, active, ck, joint_ck


def check_unchanged(root, seed, inputs, source):
    path, meta, _, ck, joint_ck = inputs
    before = joint_path(root, seed)
    joint = read_json(before / "run.json", joint_ck["report"])
    verify(
        source == source_ids()
        and protocol_digest() == meta["contract"]["protocol"]
        and pair.shared_assess.provenance(path, STEPS, meta["roster"]) == ck
        and pair.spatial_evidence.digest(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"]
        and pair.shared_assess.provenance(before, STEPS, joint["roster"]) == joint_ck
        and pair.spatial_evidence.digest(before / joint["checkpoints"][str(STEPS)]["file"]) == joint_ck["weights"],
        "changed B18 or B10 joint checkpoint or evaluator source",
    )


def assessment_record(args, ident, ids, source, inputs):
    path, meta, _, ck, joint_ck = inputs
    record = dict(
        **ids,
        format=1,
        kind=args.kind,
        fit_kind="direction",
        objective=OBJECTIVE,
        fit_objective=meta["objective"],
        rotation=rotation_proof(meta),
        training_protocol=meta["contract"]["protocol"],
        starting=meta["starting"],
        joint_fit=joint_ck,
        variant=meta["variant"],
        seed=args.seed,
        task=meta["task"],
        mode=meta["mode"],
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        environment=dict(ENV),
        source=source,
        protocol=pair.batch.protocol_digest(),
        fit=ck,
        fit_path=str(path.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        **pair.evaluator.fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "accepted B18 physical tree")
    return record


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed B18 physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.seed, args.kind).resolve() and not args.output.exists(),
        "registered fresh B18 forecast directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    ids = dict(**identity(args), worktree=worktree_identity())
    inputs = verified_fit(args.root, args.seed, args.kind)
    path, meta, active, ck, _ = inputs
    verify(meta["runtime"] == ident, "B18 training runtime")
    source = source_ids()
    record = assessment_record(args, ident, ids, source, inputs)
    roster = pair.capacity.original_roster(args.root, meta, active, args.kind)
    panel = args.root / pair.long.PANEL
    if args.kind == "validation":
        development = pair.original.development_roster(panel, active)
        record.update(roster=development, plan=record["protocol"], arms=list(pair.dev.ARMS), historical={})
    else:
        old, new, manifests = pair.long.frozen_references(args.root, roster)
        record.update(
            roster=meta["roster"],
            reference_roster=roster,
            physical=manifests,
            windows=pair.long.WINDOWS,
            score_floor=pair.shared_score.FLOOR,
        )
    forecasts = pair.evaluator.predictors(path, meta, ck, record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B18 assessment memory/CPU limit")

    persist()
    if args.kind == "validation":
        for row in development["rows"]:
            site = row["site"]
            entry = pair.cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(args.seed, site, entry["status"], *(entry[b]["status"] for b in pair.dev.BACKENDS), flush=True)
        verify(pair.original.development_roster(panel, active) == development, "changed development roster")
        summary = pair.dev.summarize(record["sites"])
    else:
        for site in pair.long.SITES:
            entry = pair.cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                args.seed,
                site,
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(pair.long.frozen_references(args.root, roster)[2] == manifests, "changed long reference receipts")
        summary = pair.long.summarize(record["sites"])
    verify(
        pair.capacity.original_roster(args.root, meta, active, args.kind) == roster, "changed training reference roster"
    )
    check_unchanged(args.root, args.seed, inputs, source)
    verify(record["protocol"] == pair.batch.protocol_digest(), "changed B5 scoring protocol")
    record.update(status="complete", summary=summary)
    persist()
    write(args.output / "complete.json", pair.capacity.seal(record, sha(args.output / "run.json")))
    return record


def verify_receipt(record, digest, seal, inputs, ident, source):
    path, meta, _, ck, joint_ck = inputs
    verify(
        record["kind"] in KINDS
        and record["fit_kind"] == "direction"
        and record["objective"] == OBJECTIVE
        and record["fit_objective"] == meta["objective"]
        and record["rotation"] == rotation_proof(meta)
        and record["starting"] == meta["starting"]
        and record["joint_fit"] == joint_ck
        and record["training_protocol"] == meta["contract"]["protocol"] == protocol_digest()
        and Path(record["fit_path"]).resolve() == path.resolve()
        and meta["runtime"] == ident,
        "B18 rotation receipt",
    )
    pair.evaluator.verify_receipt(record, digest, seal, meta, ck, ident, source, pair.batch.protocol_digest())


def readback(root, folder, ident):
    """Independently recompute original daily, terminal and physical forecast checks."""
    root, folder = Path(root), Path(folder)
    verify(
        root.resolve() == ROOT.resolve() and folder.resolve().is_relative_to((root / ASSESS).resolve()),
        "B18 assessment root",
    )
    record, digest = pair.weak_directions.complete_report(folder)
    seed, kind = record["seed"], record["kind"]
    verify(folder.resolve() == forecast_path(root, seed, kind).resolve(), "B18 forecast location")
    inputs = verified_fit(root, seed, kind)
    _, meta, active, _, _ = inputs
    source = source_ids()
    verify_receipt(record, digest, read_json(folder / "complete.json"), inputs, ident, source)
    roster = pair.capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        pair.evaluator.verify_development(
            record, pair.original.development_roster(root / pair.long.PANEL, active), record["protocol"]
        )
        n = pair.review.check_validation(root, folder, record, ident, {})
    else:
        pair.evaluator.verify_long(record, meta, roster)
        n = pair.review.check_long(root, folder, record, ident)
    verify(
        sha(folder / "run.json") == digest
        and read_json(folder / "complete.json") == pair.capacity.seal(record, digest),
        "changed B18 raw forecast receipt",
    )
    check_unchanged(root, seed, inputs, source)
    return record, digest, n


if __name__ == "__main__":
    run(cli)
