"""B15 原开发与原八长期站逐轨迹读回及单种子评分封存。"""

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

from . import batch_assess as batch
from . import bridge_assess_summary as scores
from . import bridge_expand_assess as assess
from . import bridge_fit_summary as paired
from . import seed_summary, weak_directions, window_review
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

KINDS = assess.KINDS
TABLES = (
    "choices",
    "terms",
    "status",
    "counts",
    "attempts",
    "endpoints",
    "forecast",
    "windows",
    "annual",
    "development",
    "overview",
    "work",
)


def source_ids():
    return assess.source_ids() | scripts(
        tuple(dict.fromkeys(scores.SOURCES + ("bridge_fit_summary", "bridge_expand_readback", "window_review")))
    )


def readback_path(root, seed):
    verify(seed in assess.SEEDS, "B15 readback seed")
    return root / assess.ASSESS / "readback" / str(seed)


def verify_receipt(record, digest, seal, inputs, ident, source):
    fit, meta, _, ck, old_ck, admission = inputs
    kind = record["kind"]
    verify(
        kind in KINDS
        and record["fit_kind"] == "expand"
        and record["objective"] == assess.OBJECTIVE
        and record["starting"] == meta["starting"]
        and record["historical_fit"] == old_ck
        and record["acceptance"] == admission
        and record["training_protocol"] == meta["contract"]["protocol"]
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and meta["runtime"] == ident,
        "B15 expansion receipt",
    )
    assess.evaluator.verify_receipt(record, digest, seal, meta, ck, ident, source, batch.protocol_digest())


def readback(root, folder, ident):
    root, folder = Path(root), Path(folder)
    verify(
        root.resolve() == assess.ROOT.resolve() and folder.resolve().is_relative_to((root / assess.ASSESS).resolve()),
        "B15 assessment root",
    )
    record, digest = weak_directions.complete_report(folder)
    kind, seed = record["kind"], record["seed"]
    verify(folder.resolve() == assess.forecast_path(root, kind, seed).resolve(), "B15 forecast location")
    inputs = assess.verified_fit(root, seed, kind)
    _, meta, active, _, _, _ = inputs
    source = assess.source_ids()
    verify_receipt(record, digest, read_json(folder / "complete.json"), inputs, ident, source)
    original_roster = assess.capacity.original_roster(root, meta, active, kind)
    if kind == "validation":
        assess.evaluator.verify_development(
            record, assess.original.development_roster(root / assess.long.PANEL, active), record["protocol"]
        )
        n = window_review.check_validation(root, folder, record, ident, {})
    else:
        assess.evaluator.verify_long(record, meta, original_roster)
        n = window_review.check_long(root, folder, record, ident)
    verify(
        sha(folder / "run.json") == digest
        and read_json(folder / "complete.json") == assess.capacity.seal(record, digest),
        "changed B15 raw forecast receipt",
    )
    assess.check_unchanged(root, seed, inputs, source)
    return record, digest, n


def inspect(root, seed, ident):
    paths = {k: assess.forecast_path(root, k, seed) for k in KINDS}
    records, proof, success = {}, {}, {}
    for kind, path in paths.items():
        entry, digest, n = readback(root, path, ident)
        verify(entry["seed"] == seed and entry["kind"] == kind, "B15 raw readback identity")
        records[kind], proof[str(path.resolve())], success[kind] = entry, digest, n
    left, right = (records[k] for k in KINDS)
    for field in (
        "objective",
        "seed",
        "fit",
        "fit_path",
        "historical_fit",
        "acceptance",
        "starting",
        "source",
        "training_protocol",
        "training_roster",
        "training_windows",
    ):
        verify(left[field] == right[field], "different B15 prediction checkpoint")
    folder = Path(left["fit_path"]).resolve()
    meta, digest = weak_directions.complete_report(folder)
    verify(left["fit"]["report"] == digest and left["starting"] == meta["starting"], "changed B15 training report")
    proof[str(folder)] = digest
    records["fit"] = meta
    rows, _ = scores.extract(records, paths, ident, root, success)
    tables = {k: [dict(objective=assess.OBJECTIVE, **r) for r in v] for k, v in rows.items()}
    tables["work"] = []
    for stage in ("fit", *KINDS):
        r = records[stage]
        path = folder if stage == "fit" else paths[stage]
        tables["work"].append(
            dict(
                objective=assess.OBJECTIVE,
                seed=seed,
                stage=stage,
                report=sha(path / "run.json"),
                cpu=r["cpu"],
                git=r["git"],
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
            )
        )
    check_tables(tables, success)
    evidence = dict(
        fit=left["fit"],
        fit_path=str(folder),
        historical_fit=left["historical_fit"],
        starting=left["starting"],
        acceptance=left["acceptance"],
        training_windows=left["training_windows"],
        proof=proof,
        successful=success,
    )
    return tables, evidence


def check_tables(tables, success):
    verify(set(tables) == set(TABLES), "B15 score table grid")
    paired.check_attempts(tables, (assess.OBJECTIVE,))
    verify(
        len(tables["attempts"]) == 68
        and len(tables["endpoints"]) == 20
        and len(tables["development"]) == 16
        and len(tables["overview"]) == 2
        and len(tables["choices"]) == 3 * sum(int(r["development_n"]) for r in tables["overview"])
        and len(tables["terms"]) == 3 * len(tables["choices"]),
        "B15 per-fit score denominators",
    )
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"]) == success[kind],
            "B15 raw readback count",
        )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed physical root")
    verify(
        args.output.resolve() == readback_path(args.root, args.seed).resolve() and not args.output.exists(),
        "registered fresh B15 readback directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    rows, evidence = inspect(args.root, args.seed, ident)
    verify(
        source == source_ids()
        and protocol == assess.protocol_digest()
        and all(sha(Path(p) / "run.json") == h for p, h in evidence["proof"].items()),
        "changed B15 score sources",
    )
    hashes = seed_summary.scale.export(args.output, {k: v for k, v in rows.items() if v})
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=batch.protocol_digest(),
        objective=assess.OBJECTIVE,
        seed=args.seed,
        **evidence,
        counts={k: len(v) for k, v in rows.items()},
        development=list(assess.original.DEVELOPMENT),
        main=list(assess.long.MAIN),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B15 readback memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(args.seed, record["successful"], record["cpu_s"], flush=True)
    return record


def load_summary(root, seed, ident):
    """Read only the sealed score tables and strongly bound training/forecast reports."""
    folder = readback_path(root, seed).resolve()
    record, digest = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    inputs = assess.verified_fit(root, seed, "validation")
    fit, meta, _, ck, old_ck, admission = inputs
    verify(
        record["objective"] == assess.OBJECTIVE
        and record["seed"] == seed
        and record["protocol"] == assess.protocol_digest()
        and record["scoring_protocol"] == batch.protocol_digest()
        and record["source"] == source_ids()
        and record["runtime"] == meta["runtime"] == ident
        and record["fit"] == ck
        and Path(record["fit_path"]).resolve() == fit.resolve()
        and record["historical_fit"] == old_ck
        and record["starting"] == meta["starting"]
        and record["acceptance"] == admission
        and record["training_windows"] == meta["contract"]["years"]
        and tuple(record["development"]) == assess.original.DEVELOPMENT
        and tuple(record["main"]) == assess.long.MAIN,
        "changed B15 readback summary identity",
    )
    proof = {Path(p).resolve(): h for p, h in record["proof"].items()}
    expected = {fit.resolve(): ck["report"]}
    for kind in KINDS:
        path = assess.forecast_path(root, kind, seed).resolve()
        prediction, actual = weak_directions.complete_report(path)
        verify(prediction["kind"] == kind and actual == proof.get(path), "changed B15 source forecast")
        verify_receipt(prediction, actual, read_json(path / "complete.json"), inputs, ident, assess.source_ids())
        expected[path] = actual
    verify(proof == expected and sha(fit / "run.json") == ck["report"], "unexpected B15 summary dependency")
    verify(
        set(record["counts"]) == set(TABLES) and set(seal) == {"run", *(k for k, n in record["counts"].items() if n)},
        "B15 score table seals",
    )
    tables = {
        name: paired.table(folder / (name + ".tsv"), seal[name], n) if n else [] for name, n in record["counts"].items()
    }
    check_tables(tables, record["successful"])
    return tables, dict(
        path=str(folder),
        report=digest,
        receipt=sha(folder / "complete.json"),
        fit=ck,
        historical_fit=old_ck,
        starting=meta["starting"],
        acceptance=admission,
        training_windows=meta["contract"]["years"],
        proof=record["proof"],
        successful=record["successful"],
        tables={k: seal.get(k) for k in TABLES},
    )


if __name__ == "__main__":
    run(cli)
