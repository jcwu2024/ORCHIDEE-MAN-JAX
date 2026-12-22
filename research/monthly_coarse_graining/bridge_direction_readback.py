"""B18 单种子独立预报读回与原物理三选一评分。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_direction_assess as assess
from . import bridge_fit_summary as paired
from . import bridge_pair_assess_summary as scores
from . import seed_summary, weak_directions
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

KINDS = assess.KINDS
TABLES = scores.TABLES
OBJECTIVE = assess.OBJECTIVE


def source_ids():
    return assess.source_ids() | scores.source_ids() | scripts(("bridge_direction_readback",))


def readback_path(root, seed):
    verify(seed in assess.SEEDS, "B18 readback seed")
    return root / assess.ASSESS / str(seed) / "summary"


def check_tables(tables, seed, success):
    verify(set(tables) == set(TABLES) and set(success) == set(KINDS), "B18 score table grid")
    for name, rows in tables.items():
        verify(all(r["objective"] == OBJECTIVE and int(r["seed"]) == seed for r in rows), "B18 score identity " + name)
    paired.check_attempts(tables, (OBJECTIVE,))
    verify(
        len(tables["attempts"]) == 68
        and len(tables["endpoints"]) == 20
        and len(tables["development"]) == 16
        and len(tables["overview"]) == 2
        and len(tables["work"]) == 3
        and len(tables["choices"]) == 3 * sum(int(r["development_n"]) for r in tables["overview"])
        and len(tables["terms"]) == 3 * len(tables["choices"]),
        "B18 per-fit denominators",
    )
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"]) == success[kind],
            "B18 independently read trajectory count",
        )


def inspect(root, seed, ident):
    paths = {kind: assess.forecast_path(root, seed, kind) for kind in KINDS}
    records, proof, success = {}, {}, {}
    for kind, path in paths.items():
        item, digest, n = assess.readback(root, path, ident)
        verify(
            item["seed"] == seed and item["kind"] == kind and item["objective"] == OBJECTIVE,
            "B18 raw forecast identity",
        )
        records[kind], proof[str(path.resolve())], success[kind] = item, digest, n
    left, right = (records[k] for k in KINDS)
    for field in (
        "objective",
        "fit_objective",
        "seed",
        "fit",
        "fit_path",
        "joint_fit",
        "rotation",
        "starting",
        "source",
        "network",
        "training_protocol",
        "training_roster",
        "training_windows",
    ):
        verify(left[field] == right[field], "different B18 prediction checkpoint: " + field)
    folder = Path(left["fit_path"]).resolve()
    meta, digest = weak_directions.complete_report(folder)
    verify(left["fit"]["report"] == digest and left["starting"] == meta["starting"], "changed B18 training report")
    records["fit"], proof[str(folder)] = meta, digest
    tables = scores.extract(root, records, paths, ident, success)
    check_tables(tables, seed, success)
    evidence = dict(
        fit=left["fit"],
        fit_path=str(folder),
        joint_fit=left["joint_fit"],
        rotation=left["rotation"],
        starting=left["starting"],
        training_windows=left["training_windows"],
        proof=proof,
        successful=success,
    )
    return tables, evidence


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B18 physical root")
    verify(
        args.output.resolve() == readback_path(args.root, args.seed).resolve() and not args.output.exists(),
        "registered fresh B18 readback directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    tables, evidence = inspect(args.root, args.seed, ident)
    verify(
        source == source_ids()
        and protocol == assess.protocol_digest()
        and all(sha(Path(p) / "run.json") == h for p, h in evidence["proof"].items()),
        "changed B18 score sources",
    )
    hashes = seed_summary.scale.export(args.output, {k: v for k, v in tables.items() if v})
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.pair.batch.protocol_digest(),
        objective=OBJECTIVE,
        seed=args.seed,
        **evidence,
        counts={k: len(v) for k, v in tables.items()},
        development=list(assess.pair.original.DEVELOPMENT),
        main=list(assess.pair.long.MAIN),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B18 readback memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(args.seed, record["successful"], record["cpu_s"], flush=True)
    return record


def load_summary(root, seed, ident):
    """Check the sealed scores, input identities and forecast dependencies without reforecasting."""
    root = Path(root)
    verify(root.resolve() == assess.ROOT.resolve(), "B18 summary root")
    folder = readback_path(root, seed).resolve()
    record, digest = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    inputs = assess.verified_fit(root, seed, "validation")
    fit, meta, _, ck, joint_ck = inputs
    source = assess.source_ids()
    verify(
        record["objective"] == OBJECTIVE
        and record["seed"] == seed
        and record["protocol"] == assess.protocol_digest()
        and record["scoring_protocol"] == assess.pair.batch.protocol_digest()
        and record["source"] == source_ids()
        and record["runtime"] == meta["runtime"] == ident
        and record["fit"] == ck
        and record["joint_fit"] == joint_ck
        and record["rotation"] == assess.rotation_proof(meta)
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and record["starting"] == meta["starting"]
        and record["training_windows"] == meta["contract"]["years"]
        and tuple(record["development"]) == assess.pair.original.DEVELOPMENT
        and tuple(record["main"]) == assess.pair.long.MAIN,
        "B18 sealed summary identity",
    )
    proof = {Path(p).resolve(): h for p, h in record["proof"].items()}
    expected = {fit.resolve(): ck["report"]}
    for kind in KINDS:
        path = assess.forecast_path(root, seed, kind).resolve()
        prediction, actual = weak_directions.complete_report(path)
        verify(
            prediction["kind"] == kind
            and prediction["objective"] == OBJECTIVE
            and prediction["seed"] == seed
            and actual == proof.get(path),
            "changed B18 source forecast",
        )
        assess.verify_receipt(prediction, actual, read_json(path / "complete.json"), inputs, ident, source)
        expected[path] = actual
    verify(proof == expected and sha(fit / "run.json") == ck["report"], "unexpected B18 summary dependency")
    verify(
        set(record["counts"]) == set(TABLES) and set(seal) == {"run", *(k for k, n in record["counts"].items() if n)},
        "B18 score table seals",
    )
    tables = {
        name: paired.table(folder / (name + ".tsv"), seal[name], n) if n else [] for name, n in record["counts"].items()
    }
    check_tables(tables, seed, record["successful"])
    assess.check_unchanged(root, seed, inputs, source)
    return tables, dict(
        path=str(folder),
        report=digest,
        receipt=sha(folder / "complete.json"),
        fit=ck,
        joint_fit=joint_ck,
        rotation=record["rotation"],
        starting=meta["starting"],
        training_windows=record["training_windows"],
        proof=record["proof"],
        successful=record["successful"],
        tables={k: seal.get(k) for k in TABLES},
    )


if __name__ == "__main__":
    run(cli)
