"""B11d 复用原开发与长期评估入口，且先通过 B11c 资格与两种子控制。"""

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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", choices=("validation", "long"), required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--gate-sha", required=True)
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
BASE = original.BRIDGE / "conductance"
TRANSFER = BASE / "transfer"
PLAN = Path(__file__).with_name("BRIDGE_CONDUCTANCE_LIVE_PROTOCOL.md")
PROTOCOL = "e6ffc4f7d8c41dad0a8d859137b544e4f0ea31ed15b3ac07986f0d55e48712aa"
SEEDS = (43, 71)
KINDS = ("validation", "long")
BASE_PARAMETERS = 34512
CORRECTION_PARAMETERS = 19371
MEMORY = 104
OBJECTIVE = "joint"


def guard_contract():
    from . import bridge_conductance_guard as guard

    verify(
        Path(guard.BASE) == BASE and guard.PROTOCOL == PROTOCOL and sha(PLAN) == PROTOCOL, "B11d registered protocol"
    )
    return guard


def source_ids():
    guard = guard_contract()
    names = (
        *guard.SOURCES,
        "bridge_conductance_guard",
        "bridge_conductance_predict",
        "bridge_conductance_transfer",
        "bridge_assess",
    )
    return batch.source_ids() | scripts(tuple(dict.fromkeys(names)))


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B11d prediction scope")
    return root / TRANSFER / kind / str(seed)


def digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def enabled_flags(head):
    result = []
    for flag, value in (("h", head.supply), ("dq", head.humidity)):
        scalar = np.asarray(value)
        verify(scalar.shape == () and scalar.dtype == np.dtype(bool), "B11d process switch")
        if bool(scalar):
            result.append(flag)
    verify(bool(result), "no eligible B11d process")
    return result


def bind_guard(root, seed, gate_sha, ck, meta, head, proof):
    """The frozen B11c selection must match both the actual correction and the original checkpoint."""
    expanded = dict(
        **ck, folder=original.historical_path(root, "fit", seed).relative_to(root).as_posix(), start=meta["starting"]
    )
    flags = enabled_flags(head)
    verify(
        seed in SEEDS
        and proof["seed"] == seed
        and proof["checkpoint"] == expanded
        and digest_ok(gate_sha)
        and proof["gate"]["report"] == gate_sha
        and proof["gate"]["selected"] == flags
        and proof["head"]["parameters"] == CORRECTION_PARAMETERS
        and digest_ok(proof["head"]["fit"])
        and digest_ok(proof["head"]["evaluation"])
        and proof["head"]["weights"]
        and set(proof["control"]) == {"43", "71"}
        and all(digest_ok(d) for d in proof["control"].values()),
        "B11d guard checkpoint, head, eligibility or control receipt",
    )
    return flags


def fit_inputs(root, seed, kind, ident, gate_sha):
    # Guard validates every B11c prerequisite before any development or 48-year case is opened.
    import jax

    verify(seed in SEEDS and kind in KINDS and digest_ok(gate_sha), "B11d fit scope and approved gate digest")
    guard = guard_contract()
    p, norm, head, proof = guard.ready(root, seed, ident, gate_sha)
    path = original.historical_path(root, "fit", seed)
    meta, active, ck = original.verified_fit(root, path, kind, "control")
    verify(
        meta["runtime"] == ident
        and meta["parameters"] == BASE_PARAMETERS
        and sum(x.size for x in jax.tree.leaves(p)) == BASE_PARAMETERS
        and sum(x.size for x in jax.tree.leaves(head.weights)) == CORRECTION_PARAMETERS,
        "B11d original and correction parameter counts",
    )
    flags = bind_guard(root, seed, gate_sha, ck, meta, head, proof)
    return path, meta, active, ck, p, norm, head, proof, flags


def check_unchanged(root, seed, ident, gate_sha, inputs, source):
    path, meta, _, ck, _, _, _, proof, flags = inputs
    _, _, head, current = guard_contract().ready(root, seed, ident, gate_sha)
    verify(
        source == source_ids()
        and proof == current
        and flags == enabled_flags(head)
        and shared_assess.provenance(path, 1450, meta["roster"]) == ck
        and spatial_evidence.digest(path / meta["checkpoints"]["1450"]["file"]) == ck["weights"],
        "changed B11d checkpoint, guard or evaluator source",
    )


def memory_field(fields):
    memory = np.asarray(fields["column.memory"])
    verify(
        memory.shape == (MEMORY,) and memory.dtype == np.float64 and np.isfinite(memory).all(),
        "B11d complete packed terminal memory",
    )


def terminal_files(folder, record):
    """Retain separate strict/signed failure slots while checking every successful new terminal state."""
    verify(record["kind"] in KINDS, "B11d terminal domain")
    for site, row in record["sites"].items():
        for backend in dev.BACKENDS:
            if record["kind"] == "validation":
                attempts = row[backend].get("arms", {})
            else:
                attempt = row.get("backends", {}).get(backend)
                attempts = {} if attempt is None else {"base": attempt}
            for arm, attempt in attempts.items():
                if attempt["status"] == "ok":
                    yield folder / site / backend / f"{arm}-end.npz", attempt["final"]


def check_memories(folder, record):
    count = 0
    for path, digest in terminal_files(folder, record):
        memory_field(package.read_npz(path, digest))
        count += 1
    return count


def assessment_record(args, ident, ids, source, inputs):
    path, meta, _, ck, _, _, _, proof, flags = inputs
    record = dict(
        **ids,
        format=1,
        kind=args.kind,
        seed=args.seed,
        objective=OBJECTIVE,
        task="expanded",
        variant="m48",
        mode="extended",
        group="validation" if args.kind == "validation" else "train",
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        protocol=batch.protocol_digest(),
        transfer_protocol=PROTOCOL,
        gate_sha=args.gate_sha,
        guard=proof,
        enabled=flags,
        fit=ck,
        fit_path=str(path.resolve()),
        network=meta["network"],
        parameters=BASE_PARAMETERS,
        additional_parameters=CORRECTION_PARAMETERS,
        total_parameters=BASE_PARAMETERS + CORRECTION_PARAMETERS,
        packed_memory=MEMORY,
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        obs=list(OBS),
        sites={},
        builds={},
    )
    verify(record["physics"] == meta["physics"], "accepted B11d physical tree")
    return record


def run(args):
    from . import bridge_conductance_predict as predict

    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == ROOT.resolve(), "fixed B11d physical root")
    verify(
        args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve() and not args.output.exists(),
        "registered B11d prediction directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "single CPU")
    ids = dict(**identity(args), worktree=worktree_identity())
    inputs = fit_inputs(args.root, args.seed, args.kind, ident, args.gate_sha)
    _, meta, active, _, p, norm, head, _, _ = inputs
    source = source_ids()
    record = assessment_record(args, ident, ids, source, inputs)
    training = capacity.original_roster(args.root, meta, active, args.kind)
    panel = args.root / long.PANEL
    if args.kind == "validation":
        roster = original.development_roster(panel, active)
        record.update(roster=roster, plan=record["protocol"], arms=list(dev.ARMS), historical={})
    else:
        old, new, manifests = long.frozen_references(args.root, training)
        record.update(
            roster=meta["roster"],
            reference_roster=training,
            physical=manifests,
            windows=long.WINDOWS,
            score_floor=shared_score.FLOOR,
        )
    verify(predict.PACKED == MEMORY, "B11d predictor memory shape")
    forecasts = predict.predictors(p, norm, head, record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        record.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "B11d assessment resource bound")

    persist()
    if args.kind == "validation":
        for row in roster["rows"]:
            site = row["site"]
            entry = cross.validation_site(panel, row, ident, record["physics"], forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(args.seed, site, entry["status"], *(entry[b]["status"] for b in dev.BACKENDS), flush=True)
        verify(original.development_roster(panel, active) == roster, "changed development roster")
        summary = dev.summarize(record["sites"])
    else:
        for site in long.SITES:
            entry = cross.long_site(args.root, site, old, new, manifests, ident, forecasts, args.output / site)
            record["sites"][site] = entry
            persist()
            print(
                args.seed,
                site,
                entry["status"],
                {k: v["status"] for k, v in entry.get("backends", {}).items()},
                flush=True,
            )
        verify(long.frozen_references(args.root, training)[2] == manifests, "changed long reference receipts")
        summary = long.summarize(record["sites"])
    verify(
        capacity.original_roster(args.root, meta, active, args.kind) == training, "changed training reference roster"
    )
    check_unchanged(args.root, args.seed, ident, args.gate_sha, inputs, source)
    record.update(status="complete", summary=summary, memory_checked=check_memories(args.output, record))
    persist()
    write(args.output / "complete.json", capacity.seal(record, sha(args.output / "run.json")))
    return record


def verify_receipt(record, digest, complete, inputs, ident, gate_sha, source):
    path, meta, _, ck, _, _, _, proof, flags = inputs
    kind = record["kind"]
    verify(
        kind in KINDS
        and record["format"] == 1
        and record["status"] == "complete"
        and record["group"] == ("validation" if kind == "validation" else "train")
        and record["objective"] == OBJECTIVE
        and record["seed"] == meta["contract"]["seed"]
        and record["variant"] == meta["variant"]
        and record["task"] == meta["task"]
        and record["mode"] == meta["mode"]
        and record["runtime"] == ident
        and record["environment"] == ENV
        and record["source"] == source
        and record["protocol"] == batch.protocol_digest()
        and record["transfer_protocol"] == PROTOCOL
        and record["gate_sha"] == gate_sha
        and record["guard"] == proof
        and record["enabled"] == flags
        and record["fit"] == ck
        and record["network"] == meta["network"]
        and record["parameters"] == BASE_PARAMETERS
        and record["additional_parameters"] == CORRECTION_PARAMETERS
        and record["total_parameters"] == BASE_PARAMETERS + CORRECTION_PARAMETERS
        and record["packed_memory"] == MEMORY
        and record["training_roster"] == meta["roster"]
        and record["training_windows"] == meta["contract"]["years"]
        and record["physics"] == meta["physics"]
        and record["obs"] == list(OBS)
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and Path(record["fit_path"]).resolve() == path.resolve()
        and complete == capacity.seal(record, digest),
        "B11d transfer receipt",
    )


def readback(root, folder, ident, gate_sha):
    root, folder = Path(root), Path(folder)
    verify(
        root.resolve() == ROOT.resolve() and folder.resolve().is_relative_to((root / TRANSFER).resolve()),
        "B11d readback root",
    )
    record, digest = weak_directions.complete_report(folder)
    kind, seed = record["kind"], record["seed"]
    verify(folder.resolve() == forecast_path(root, kind, seed).resolve(), "B11d prediction location")
    inputs = fit_inputs(root, seed, kind, ident, gate_sha)
    _, meta, active, _, _, _, _, _, _ = inputs
    source = source_ids()
    verify_receipt(record, digest, read_json(folder / "complete.json"), inputs, ident, gate_sha, source)
    training = capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        evaluator.verify_development(record, original.development_roster(root / long.PANEL, active), record["protocol"])
        n = review.check_validation(root, folder, record, ident, {})
    else:
        evaluator.verify_long(record, meta, training)
        n = review.check_long(root, folder, record, ident)
    verify(
        check_memories(folder, record) == record["memory_checked"] == n and sha(folder / "run.json") == digest,
        "B11d terminal and raw forecast readback",
    )
    check_unchanged(root, seed, ident, gate_sha, inputs, source)
    return record, digest, n


if __name__ == "__main__":
    run(cli)
