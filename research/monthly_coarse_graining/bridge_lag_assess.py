"""B17 第 2 项，原开发站和长期训练站的自主预报及入口检查。"""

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
MODES = ("water", "canopy")
SEEDS = (43, 71)
KINDS = ("validation", "long")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import batch_assess as batch
from . import bridge_assess as original
from . import bridge_assess_summary as scores
from . import bridge_pair_assess as pair
from . import capacity_assess as capacity
from . import compact_package as package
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
BASE = original.BRIDGE / "lag"
ASSESS = BASE / "assess"
PLAN = Path(__file__).with_name("BRIDGE_LAG_PROTOCOL.md")
PROTOCOL = "ee335ef6b7740c4f0733e1ca397cf209584ed801349c1a82cf281720a86d1592"
STEPS = 232
PARAMETERS = 43267
MEMORY = 96


def protocol_digest():
    digest = sha(PLAN)
    verify(digest == PROTOCOL, "registered B17 protocol")
    return digest


def predictor_source():
    from . import bridge_lag_fit, bridge_lag_predict

    return scripts(tuple(dict.fromkeys((*bridge_lag_fit.SOURCES, *bridge_lag_predict.SOURCES))))


def source_ids():
    return (
        batch.source_ids()
        | predictor_source()
        | scripts(("bridge_assess", "bridge_assess_summary", "bridge_lag_assess"))
    )


def fit_path(root, mode, seed):
    verify(mode in MODES and seed in SEEDS, "B17 fit scope")
    return root / BASE / "fit" / mode / str(seed)


def joint_path(root, seed):
    verify(seed in SEEDS, "B17 joint reference seed")
    return root / pair.BASE / "fit" / "joint" / str(seed)


def forecast_path(root, mode, seed, kind):
    verify(mode in MODES and seed in SEEDS and kind in KINDS, "B17 forecast scope")
    return root / ASSESS / mode / str(seed) / kind


def network(mode, seed):
    verify(mode in MODES and seed in SEEDS, "B17 model identity")
    return dict(seed=seed, width=24, memory=48, feedback=mode)


def training_sites(meta, joint, mode, seed, kind):
    """Same B10 joint recipe, with feedback parameters and their new checkpoint."""
    verify(
        kind in KINDS
        and mode in MODES
        and seed in SEEDS
        and meta["task"] == joint["task"] == "expanded"
        and meta["variant"] == joint["variant"] == "m48"
        and meta["mode"] == joint["mode"] == "extended"
        and meta["objective"] == joint["objective"] == "joint"
        and meta["feedback"] == mode
        and meta["network"] == network(mode, seed)
        and joint["network"] == evaluator.network("m48", seed)
        and meta["parameters"] == PARAMETERS
        and joint["parameters"] == evaluator.COUNTS["m48"]
        and meta["completed"] == joint["completed"] == STEPS
        and meta["control"] is joint["control"] is False
        and meta["physics"] == joint["physics"] == long.long_panel.PHYSICS
        and meta["arms"] == joint["arms"] == list(weak_directions.FIT_ARMS)
        and meta["roster"] == joint["roster"]
        and meta["roster"]["group"] == "train"
        and meta["starting"] == joint["starting"]
        and meta["starting"]["step"] == 1450
        and meta["starting"]["network"] == joint["network"]
        and meta["rate"] == joint["rate"] == 0.0001
        and meta["epochs"] == joint["epochs"] == 4
        and meta["batch"] == joint["batch"] == 5,
        "B17 final fit and matched B10 joint recipe",
    )
    contract, baseline = meta["contract"], joint["contract"]
    verify(
        contract["protocol"] == protocol_digest()
        and baseline["protocol"] == pair.protocol_digest()
        and contract["seed"] == baseline["seed"] == seed
        and contract["updates"] == baseline["updates"] == STEPS
        and contract["normalization_years"] == baseline["normalization_years"] == 6
        and contract["total_years"] == baseline["total_years"] == 9840
        and contract["coefficients"] == baseline["coefficients"] == [1, 1]
        and all(
            contract[k] == baseline[k] for k in ("inputs", "catalog", "years", "epochs", "batch", "rate", "schedule")
        ),
        "B17 source, order, windows and joint objective",
    )
    rows = meta["roster"]["rows"]
    active = {row["site"] for row in rows if row["status"] == "admitted"}
    verify(
        len(rows) == len(active) == 58
        and set(long.MAIN) <= active
        and contract["years"] == {s: 24 if s in long.MAIN else 6 for s in active},
        "B17 fixed training roster and exposure",
    )
    return active


def fit_inputs(root, mode, seed, kind):
    from . import bridge_lag_fit

    path = fit_path(root, mode, seed)
    verify(bridge_lag_fit.BASE == BASE, "B17 fit directory")
    meta, ck, p, norm = bridge_lag_fit.load(root, mode, seed)
    joint, original_active, joint_ck = pair.verified_fit(root, joint_path(root, seed), kind)
    active = training_sites(meta, joint, mode, seed, kind)
    verify(
        active == original_active
        and ck == shared_assess.provenance(path, STEPS, meta["roster"])
        and ck["network"] == meta["network"]
        and ck["step"] == STEPS
        and meta["source"] == scripts(bridge_lag_fit.SOURCES),
        "B17 complete final checkpoint and B10 comparator binding",
    )
    return path, meta, active, ck, p, norm, joint_ck


def check_unchanged(root, seed, inputs, source):
    path, meta, _, ck, _, _, joint_ck = inputs
    reference = joint_path(root, seed)
    joint = read_json(reference / "run.json", joint_ck["report"])
    verify(
        source == source_ids()
        and meta["contract"]["protocol"] == protocol_digest()
        and shared_assess.provenance(path, STEPS, meta["roster"]) == ck
        and spatial_evidence.digest(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"]
        and shared_assess.provenance(reference, STEPS, joint["roster"]) == joint_ck
        and spatial_evidence.digest(reference / joint["checkpoints"][str(STEPS)]["file"]) == joint_ck["weights"],
        "changed B17 or B10 joint checkpoint or source",
    )


def fingerprints(ck, physics):
    source = predictor_source()
    return {
        field: shared_assess.fingerprint(name, ck, physics, source)
        for field, name in (("candidate", "bridge_lag_strict"), ("signed_candidate", "bridge_lag_signed"))
    }


def check_memories(folder, record):
    verify(record["kind"] in KINDS, "B17 terminal domain")
    count = 0
    for site, backend, arm, attempt in scores.forecast_items(record, record["kind"]):
        if attempt["status"] == "ok":
            fields = package.read_npz(folder / site / backend / f"{arm}-end.npz", attempt["final"])
            memory = fields["column.memory"]
            verify(
                memory.shape == (MEMORY,) and memory.dtype == np.float64 and np.isfinite(memory).all(),
                "B17 both persistent 48-dimensional memories",
            )
            count += 1
    return count


def assessment_record(args, ident, ids, source, inputs):
    path, meta, _, ck, _, _, joint_ck = inputs
    record = dict(
        **ids,
        format=1,
        kind=args.kind,
        fit_kind="lag",
        objective=args.mode,
        fit_objective=meta["objective"],
        feedback=meta["feedback"],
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
        protocol=batch.protocol_digest(),
        fit=ck,
        fit_path=str(path.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        packed_memory=MEMORY,
        **fingerprints(ck, meta["physics"]),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "accepted B17 physical tree")
    return record


def run(args):
    from . import bridge_lag_predict as predict

    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed B17 physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.mode, args.seed, args.kind).resolve()
        and not args.output.exists(),
        "registered fresh B17 forecast directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    ids = dict(**identity(args), worktree=worktree_identity())
    inputs = fit_inputs(args.root, args.mode, args.seed, args.kind)
    _, meta, active, _, p, norm, _ = inputs
    verify(meta["runtime"] == ident, "B17 training runtime")
    source = source_ids()
    record = assessment_record(args, ident, ids, source, inputs)
    reference_roster = capacity.original_roster(args.root, meta, active, args.kind)
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = original.development_roster(panel, active)
        record.update(roster=roster, plan=record["protocol"], arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, reference_roster)
        record.update(
            roster=meta["roster"],
            reference_roster=reference_roster,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    forecasts = predict.predictors(p, norm, args.mode, record["builds"])
    verify(set(forecasts) == set(dev.BACKENDS), "both B17 forecast entry points")
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B17 resource bound")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(args.mode, args.seed, site, entry["status"], *(entry[b]["status"] for b in dev.BACKENDS), flush=True)
        verify(original.development_roster(panel, active) == roster, "changed development roster")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                args.mode,
                args.seed,
                site,
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(long.frozen_references(args.root, reference_roster)[2] == manifests, "changed long reference receipts")
        summary = long.summarize(record["sites"])
    verify(capacity.original_roster(args.root, meta, active, args.kind) == reference_roster, "changed training roster")
    check_unchanged(args.root, args.seed, inputs, source)
    verify(record["protocol"] == batch.protocol_digest(), "changed B5 scoring protocol")
    record.update(status="complete", summary=summary, memory_checked=check_memories(args.output, record))
    persist()
    write(args.output / "complete.json", capacity.seal(record, sha(args.output / "run.json")))
    return record


def verify_receipt(record, digest, seal, inputs, ident, source):
    path, meta, _, ck, _, _, joint_ck = inputs
    kind = record["kind"]
    verify(
        kind in KINDS
        and record["format"] == 1
        and record["status"] == "complete"
        and record["fit_kind"] == "lag"
        and record["objective"] == record["feedback"] == meta["feedback"]
        and record["fit_objective"] == meta["objective"]
        and record["seed"] == meta["contract"]["seed"]
        and record["variant"] == meta["variant"]
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["group"] == ("validation" if kind == "validation" else "train")
        and record["protocol"] == batch.protocol_digest()
        and record["training_protocol"] == meta["contract"]["protocol"] == protocol_digest()
        and record["runtime"] == meta["runtime"] == ident
        and record["environment"] == ENV
        and record["source"] == source
        and record["fit"] == ck
        and record["joint_fit"] == joint_ck
        and record["starting"] == meta["starting"]
        and record["network"] == meta["network"]
        and record["parameters"] == meta["parameters"] == PARAMETERS
        and record["packed_memory"] == MEMORY
        and record["training_roster"] == meta["roster"]
        and record["training_windows"] == meta["contract"]["years"]
        and record["physics"] == meta["physics"]
        and record["obs"] == list(OBS)
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and Path(record["fit_path"]).resolve() == path.resolve()
        and seal == capacity.seal(record, digest)
        and all(record[k] == v for k, v in fingerprints(ck, meta["physics"]).items()),
        "B17 forecast receipt and new-architecture fingerprint",
    )


def readback(root, folder, ident):
    """Independent original raw-array gates, plus the full B17 terminal memory."""
    root, folder = Path(root), Path(folder)
    verify(root.resolve() == ROOT.resolve(), "B17 readback root")
    record, digest = weak_directions.complete_report(folder)
    mode, seed, kind = record["feedback"], record["seed"], record["kind"]
    verify(folder.resolve() == forecast_path(root, mode, seed, kind).resolve(), "B17 forecast location")
    inputs = fit_inputs(root, mode, seed, kind)
    _, meta, active, _, _, _, _ = inputs
    source = source_ids()
    verify_receipt(record, digest, read_json(folder / "complete.json"), inputs, ident, source)
    reference_roster = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        evaluator.verify_development(record, original.development_roster(root / long.PANEL, active), record["protocol"])
        n = review.check_validation(root, folder, record, ident, {})
    else:
        evaluator.verify_long(record, meta, reference_roster)
        n = review.check_long(root, folder, record, ident)
    verify(
        check_memories(folder, record) == record["memory_checked"] == n
        and sha(folder / "run.json") == digest
        and read_json(folder / "complete.json") == capacity.seal(record, digest),
        "changed B17 raw forecast receipt or terminal memory",
    )
    check_unchanged(root, seed, inputs, source)
    return record, digest, n


if __name__ == "__main__":
    run(cli)
