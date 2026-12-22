"""B20 原开发站和长期训练站的自主预报。"""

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
MODES = ("today", "weather", "living")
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

from . import bridge_assess_summary as scores
from . import bridge_lag_assess as lag
from . import bridge_pair_assess as pair
from . import compact_package as package
from .compact_audit import read_json, sha
from .compact_run import OBS
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT, STEPS = pair.ROOT, pair.STEPS
BASE = pair.original.BRIDGE / "rain"
ASSESS = BASE / "assess"
PLAN = Path(__file__).with_name("BRIDGE_RAIN_PROTOCOL.md")
PROTOCOL = "04c1e691f0c055cf53db4d9cde8c10ee16eee0c28c3118e5570b58c39c67f6ad"
PARAMETERS = 37704
MEMORY = 60
RAIN_DIM = 12
joint_path = lag.joint_path


def protocol_digest():
    digest = sha(PLAN)
    verify(digest == PROTOCOL, "registered B20 protocol")
    return digest


def source_ids():
    from . import bridge_rain_fit, bridge_rain_predict

    return pair.batch.source_ids() | scripts(
        tuple(
            dict.fromkeys(
                (
                    *bridge_rain_fit.SOURCES,
                    *bridge_rain_predict.SOURCES,
                    "bridge_assess",
                    "bridge_assess_summary",
                    "bridge_pair_assess",
                    "bridge_lag_assess",
                    "bridge_rain_assess",
                )
            )
        )
    )


def fit_path(root, mode, seed):
    verify(mode in MODES and seed in SEEDS, "B20 fit scope")
    return root / BASE / "fit" / mode / str(seed)


def forecast_path(root, mode, seed, kind):
    verify(mode in MODES and seed in SEEDS and kind in KINDS, "B20 forecast scope")
    return root / ASSESS / mode / str(seed) / kind


def network(mode, seed):
    verify(mode in MODES and seed in SEEDS, "B20 model identity")
    return dict(seed=seed, width=24, memory=48, feedback=mode)


def training_sites(meta, joint, mode, seed, kind):
    """The same B10 joint recipe, with the nested B20 architecture."""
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
        and joint["network"] == pair.evaluator.network("m48", seed)
        and meta["parameters"] == PARAMETERS
        and joint["parameters"] == pair.evaluator.COUNTS["m48"]
        and meta["completed"] == joint["completed"] == STEPS
        and meta["control"] is joint["control"] is False
        and meta["physics"] == joint["physics"] == pair.long.long_panel.PHYSICS
        and meta["arms"] == joint["arms"] == list(pair.weak_directions.FIT_ARMS)
        and meta["roster"] == joint["roster"]
        and meta["roster"]["group"] == "train"
        and meta["starting"] == joint["starting"]
        and meta["starting"]["step"] == 1450
        and meta["starting"]["network"] == joint["network"]
        and meta["rate"] == joint["rate"] == 0.0001
        and meta["epochs"] == joint["epochs"] == 4
        and meta["batch"] == joint["batch"] == 5,
        "B20 final fit and B10 joint recipe",
    )
    contract, before = meta["contract"], joint["contract"]
    verify(
        contract["protocol"] == protocol_digest()
        and before["protocol"] == pair.protocol_digest()
        and contract["seed"] == before["seed"] == seed
        and contract["updates"] == before["updates"] == STEPS
        and contract["normalization_years"] == before["normalization_years"] == 6
        and contract["total_years"] == before["total_years"] == 9840
        and contract["coefficients"] == before["coefficients"] == [1, 1]
        and all(
            contract[k] == before[k] for k in ("inputs", "catalog", "years", "epochs", "batch", "rate", "schedule")
        ),
        "B20 same original source, schedule and supervision",
    )
    rows = meta["roster"]["rows"]
    active = {r["site"] for r in rows if r["status"] == "admitted"}
    verify(
        len(rows) == len(active) == 58
        and set(pair.long.MAIN) <= active
        and contract["years"] == {s: 24 if s in pair.long.MAIN else 6 for s in active},
        "B20 fixed 58-site roster and exposure",
    )
    return active


def fit_inputs(root, mode, seed, kind):
    from . import bridge_rain_fit

    path = fit_path(root, mode, seed)
    verify(bridge_rain_fit.BASE == BASE, "B20 fit directory")
    meta, ck, p, norm = bridge_rain_fit.load(root, mode, seed)
    joint, original_active, joint_ck = pair.verified_fit(root, joint_path(root, seed), kind)
    active = training_sites(meta, joint, mode, seed, kind)
    verify(
        active == original_active
        and ck == pair.shared_assess.provenance(path, STEPS, meta["roster"])
        and ck["network"] == meta["network"]
        and ck["step"] == STEPS
        and meta["contract"]["joint"] == joint_ck["report"]
        and meta["source"] == scripts(bridge_rain_fit.SOURCES),
        "B20 complete fit, source and B10 checkpoint",
    )
    return path, meta, active, ck, p, norm, joint_ck


def check_unchanged(root, seed, inputs, source):
    path, meta, _, ck, _, _, joint_ck = inputs
    reference = joint_path(root, seed)
    joint = read_json(reference / "run.json", joint_ck["report"])
    verify(
        source == source_ids()
        and meta["contract"]["protocol"] == protocol_digest()
        and pair.shared_assess.provenance(path, STEPS, meta["roster"]) == ck
        and pair.spatial_evidence.digest(path / meta["checkpoints"][str(STEPS)]["file"]) == ck["weights"]
        and pair.shared_assess.provenance(reference, STEPS, joint["roster"]) == joint_ck
        and pair.spatial_evidence.digest(reference / joint["checkpoints"][str(STEPS)]["file"]) == joint_ck["weights"],
        "changed B20 or B10 checkpoint or source",
    )


def fingerprints(ck, physics, source):
    return {
        field: pair.shared_assess.fingerprint(name, ck, physics, source)
        for field, name in (("candidate", "bridge_rain_strict"), ("signed_candidate", "bridge_rain_signed"))
    }


def memory_field(mode, memory):
    verify(
        mode in MODES
        and memory.shape == (MEMORY,)
        and memory.dtype == np.float64
        and np.isfinite(memory).all()
        and np.all(memory[-RAIN_DIM:] >= 0),
        "B20 finite 60-dimensional state and nonnegative rain memory",
    )
    if mode == "today":
        verify(np.all(memory[-RAIN_DIM:] == 0), "B20 today masked rain memory")


def check_memories(folder, record):
    verify(record["kind"] in KINDS and record["feedback"] in MODES, "B20 terminal domain and mode")
    count = 0
    for site, backend, arm, item in scores.forecast_items(record, record["kind"]):
        if item["status"] == "ok":
            fields = package.read_npz(folder / site / backend / f"{arm}-end.npz", item["final"])
            memory_field(record["feedback"], fields["column.memory"])
            count += 1
    return count


def assessment_record(args, ident, ids, source, inputs):
    path, meta, _, ck, _, _, joint_ck = inputs
    record = dict(
        **ids,
        format=1,
        kind=args.kind,
        fit_kind="rain",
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
        protocol=pair.batch.protocol_digest(),
        fit=ck,
        fit_path=str(path.resolve()),
        network=meta["network"],
        parameters=meta["parameters"],
        packed_memory=MEMORY,
        **fingerprints(ck, meta["physics"], source),
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "accepted B20 physical tree")
    return record


def run(args):
    from . import bridge_rain_predict as predict

    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed B20 physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.mode, args.seed, args.kind).resolve()
        and not args.output.exists(),
        "registered fresh B20 forecast directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    ids = dict(**identity(args), worktree=worktree_identity())
    inputs = fit_inputs(args.root, args.mode, args.seed, args.kind)
    _, meta, active, _, p, norm, _ = inputs
    verify(meta["runtime"] == ident, "B20 training runtime")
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
    forecasts = predict.predictors(p, norm, args.mode, record["builds"])
    verify(set(forecasts) == set(pair.dev.BACKENDS), "both B20 forecast entry points")
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(
            record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B20 original assessment resource bound"
        )

    persist()
    if args.kind == "validation":
        for row in development["rows"]:
            site = row["site"]
            item = pair.cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = item
            persist()
            print(
                args.mode, args.seed, site, item["status"], *(item[b]["status"] for b in pair.dev.BACKENDS), flush=True
            )
        verify(pair.original.development_roster(panel, active) == development, "changed development roster")
        summary = pair.dev.summarize(record["sites"])
    else:
        for site in pair.long.SITES:
            item = pair.cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = item
            persist()
            print(
                args.mode,
                args.seed,
                site,
                item["status"],
                {k: v["status"] for k, v in item.get("backends", {}).items()},
                flush=True,
            )
        verify(pair.long.frozen_references(args.root, roster)[2] == manifests, "changed long reference receipts")
        summary = pair.long.summarize(record["sites"])
    verify(pair.capacity.original_roster(args.root, meta, active, args.kind) == roster, "changed reference roster")
    check_unchanged(args.root, args.seed, inputs, source)
    verify(record["protocol"] == pair.batch.protocol_digest(), "changed B5 scoring protocol")
    record.update(status="complete", summary=summary, memory_checked=check_memories(args.output, record))
    persist()
    write(args.output / "complete.json", pair.capacity.seal(record, sha(args.output / "run.json")))
    return record


def verify_receipt(record, digest, seal, inputs, ident, source):
    path, meta, _, ck, _, _, joint_ck = inputs
    kind = record["kind"]
    verify(
        kind in KINDS
        and record["format"] == 1
        and record["status"] == "complete"
        and record["fit_kind"] == "rain"
        and record["objective"] == record["feedback"] == meta["feedback"]
        and record["fit_objective"] == meta["objective"]
        and record["seed"] == meta["contract"]["seed"]
        and record["variant"] == meta["variant"]
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["group"] == ("validation" if kind == "validation" else "train")
        and record["protocol"] == pair.batch.protocol_digest()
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
        and seal == pair.capacity.seal(record, digest)
        and all(record[k] == v for k, v in fingerprints(ck, meta["physics"], source).items()),
        "B20 forecast receipt and rain-architecture fingerprint",
    )


def readback(root, folder, ident):
    root, folder = Path(root), Path(folder)
    verify(
        root.resolve() == ROOT.resolve() and folder.resolve().is_relative_to((root / ASSESS).resolve()),
        "B20 readback root",
    )
    record, digest = pair.weak_directions.complete_report(folder)
    mode, seed, kind = record["feedback"], record["seed"], record["kind"]
    verify(folder.resolve() == forecast_path(root, mode, seed, kind).resolve(), "B20 forecast location")
    inputs = fit_inputs(root, mode, seed, kind)
    _, meta, active, _, _, _, _ = inputs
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
        check_memories(folder, record) == record["memory_checked"] == n
        and sha(folder / "run.json") == digest
        and read_json(folder / "complete.json") == pair.capacity.seal(record, digest),
        "changed B20 raw forecast receipt or terminal memory",
    )
    check_unchanged(root, seed, inputs, source)
    return record, digest, n


if __name__ == "__main__":
    run(cli)
