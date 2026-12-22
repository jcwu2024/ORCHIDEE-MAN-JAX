"""B17 单模式种子的独立预报读回、物理三选一及评分封存。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("water", "canopy"), required=True)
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

from . import bridge_fit_summary as paired
from . import bridge_lag_assess as assess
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


def source_ids():
    return assess.source_ids() | scores.source_ids() | scripts(("bridge_lag_readback",))


def readback_path(root, mode, seed):
    verify(mode in assess.MODES and seed in assess.SEEDS, "B17 readback scope")
    return root / assess.ASSESS / mode / str(seed) / "summary"


def check_tables(tables, mode, seed, success):
    verify(set(tables) == set(TABLES) and set(success) == set(KINDS), "B17 score table grid")
    for name, rows in tables.items():
        verify(all(r["objective"] == mode and int(r["seed"]) == seed for r in rows), "B17 score row identity " + name)
    paired.check_attempts(tables, (mode,))
    verify(
        len(tables["attempts"]) == 68
        and len(tables["endpoints"]) == 20
        and len(tables["development"]) == 16
        and len(tables["overview"]) == 2
        and len(tables["work"]) == 3
        and len(tables["choices"]) == 3 * sum(int(r["development_n"]) for r in tables["overview"])
        and len(tables["terms"]) == 3 * len(tables["choices"]),
        "B17 per-fit score denominators",
    )
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"]) == success[kind],
            "B17 independently read trajectory count",
        )


def inspect(root, mode, seed, ident):
    paths = {kind: assess.forecast_path(root, mode, seed, kind) for kind in KINDS}
    records, proof, success = {}, {}, {}
    for kind, path in paths.items():
        entry, digest, n = assess.readback(root, path, ident)
        verify(
            entry["seed"] == seed and entry["kind"] == kind and entry["objective"] == entry["feedback"] == mode,
            "B17 raw forecast identity",
        )
        records[kind], proof[str(path.resolve())], success[kind] = entry, digest, n
    left, right = (records[k] for k in KINDS)
    for field in (
        "objective",
        "feedback",
        "fit_objective",
        "seed",
        "fit",
        "fit_path",
        "joint_fit",
        "starting",
        "source",
        "network",
        "training_protocol",
        "training_roster",
        "training_windows",
    ):
        verify(left[field] == right[field], "different B17 prediction checkpoint: " + field)
    folder = Path(left["fit_path"]).resolve()
    meta, digest = weak_directions.complete_report(folder)
    verify(left["fit"]["report"] == digest and left["starting"] == meta["starting"], "changed B17 training report")
    records["fit"], proof[str(folder)] = meta, digest
    # B10 uses the same five-arm training history, six carbon measures, and physical choice reducer.
    tables = scores.extract(root, records, paths, ident, success)
    check_tables(tables, mode, seed, success)
    evidence = dict(
        fit=left["fit"],
        fit_path=str(folder),
        joint_fit=left["joint_fit"],
        starting=left["starting"],
        training_windows=left["training_windows"],
        proof=proof,
        successful=success,
    )
    return tables, evidence


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B17 physical root")
    verify(
        args.output.resolve() == readback_path(args.root, args.mode, args.seed).resolve() and not args.output.exists(),
        "registered fresh B17 readback directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    tables, evidence = inspect(args.root, args.mode, args.seed, ident)
    verify(
        source == source_ids()
        and protocol == assess.protocol_digest()
        and all(sha(Path(p) / "run.json") == h for p, h in evidence["proof"].items()),
        "changed B17 score sources",
    )
    hashes = seed_summary.scale.export(args.output, {k: v for k, v in tables.items() if v})
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.batch.protocol_digest(),
        objective=args.mode,
        feedback=args.mode,
        seed=args.seed,
        **evidence,
        counts={k: len(v) for k, v in tables.items()},
        development=list(assess.original.DEVELOPMENT),
        main=list(assess.long.MAIN),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B17 readback memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(args.mode, args.seed, record["successful"], record["cpu_s"], flush=True)
    return record


def load_summary(root, mode, seed, ident):
    """Read sealed tables and the exact fit and prediction reports, without reforecasting."""
    root = Path(root)
    verify(root.resolve() == assess.ROOT.resolve(), "B17 summary root")
    folder = readback_path(root, mode, seed).resolve()
    record, digest = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    inputs = assess.fit_inputs(root, mode, seed, "validation")
    fit, meta, _, ck, _, _, joint_ck = inputs
    source = assess.source_ids()
    verify(
        record["objective"] == record["feedback"] == mode
        and record["seed"] == seed
        and record["protocol"] == assess.protocol_digest()
        and record["scoring_protocol"] == assess.batch.protocol_digest()
        and record["source"] == source_ids()
        and record["runtime"] == meta["runtime"] == ident
        and record["fit"] == ck
        and record["joint_fit"] == joint_ck
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and record["starting"] == meta["starting"]
        and record["training_windows"] == meta["contract"]["years"]
        and tuple(record["development"]) == assess.original.DEVELOPMENT
        and tuple(record["main"]) == assess.long.MAIN,
        "B17 sealed summary identity",
    )
    proof = {Path(p).resolve(): h for p, h in record["proof"].items()}
    expected = {fit.resolve(): ck["report"]}
    for kind in KINDS:
        path = assess.forecast_path(root, mode, seed, kind).resolve()
        prediction, actual = weak_directions.complete_report(path)
        verify(
            prediction["kind"] == kind
            and prediction["objective"] == prediction["feedback"] == mode
            and prediction["seed"] == seed
            and actual == proof.get(path)
            and prediction["memory_checked"] == record["successful"][kind],
            "changed B17 source forecast",
        )
        assess.verify_receipt(prediction, actual, read_json(path / "complete.json"), inputs, ident, source)
        expected[path] = actual
    verify(proof == expected and sha(fit / "run.json") == ck["report"], "unexpected B17 summary dependency")
    verify(
        set(record["counts"]) == set(TABLES) and set(seal) == {"run", *(k for k, n in record["counts"].items() if n)},
        "B17 score table seals",
    )
    tables = {
        name: paired.table(folder / (name + ".tsv"), seal[name], n) if n else [] for name, n in record["counts"].items()
    }
    check_tables(tables, mode, seed, record["successful"])
    assess.check_unchanged(root, seed, inputs, source)
    return tables, dict(
        path=str(folder),
        report=digest,
        receipt=sha(folder / "complete.json"),
        fit=ck,
        joint_fit=joint_ck,
        starting=meta["starting"],
        training_windows=record["training_windows"],
        proof=record["proof"],
        successful=record["successful"],
        tables={k: seal.get(k) for k in TABLES},
    )


if __name__ == "__main__":
    run(cli)
