"""B10 单份权重的原评估读回、六量及三配置评分。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "validation", "long"):
        parser.add_argument("--" + name, type=Path, required=True)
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

from collections import defaultdict
from math import isfinite

from . import batch_assess, batch_summary, bridge_fit_summary, seed_summary, weak_directions
from . import bridge_pair_assess as assess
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
        tuple(dict.fromkeys(batch_summary.SOURCES + ("bridge_fit_summary", "bridge_pair_assess_summary")))
    )


def training_balance(meta):
    """Use the original per-trajectory live-carbon check, independently of the B10 objective."""
    verify(len(meta["history"]) == assess.STEPS, "complete B10 training history")
    checks = []
    for row in meta["history"]:
        verify(len(row["examples"]) == 5, "B10 five-arm joint batch")
        for sample in row["examples"]:
            stats = sample["stats"]
            verify(
                len(stats) == 9 and all(isfinite(v) for v in stats) and 0 <= stats[7] < 1e-8,
                "B10 training carbon diagnostics",
            )
            checks.append(stats[7])
    verify(len(checks) == assess.STEPS * 5, "B10 training examples")
    return max(checks)


def read_pair(root, paths, ident):
    records, proof, success = {}, {}, {}
    for kind in KINDS:
        entry, digest, n = assess.readback(root, paths[kind], ident)
        verify(entry["kind"] == kind, "wrong B10 prediction domain")
        records[kind], proof[str(paths[kind])] = entry, digest
        success[kind] = n
    left, right = (records[k] for k in KINDS)
    for field in (
        "objective",
        "seed",
        "fit",
        "fit_path",
        "starting",
        "source",
        "training_protocol",
        "training_roster",
        "training_windows",
    ):
        verify(left[field] == right[field], "different B10 prediction checkpoint")
    folder = Path(left["fit_path"]).resolve()
    meta, digest = weak_directions.complete_report(folder)
    verify(left["fit"]["report"] == digest and left["starting"] == meta["starting"], "changed B10 training report")
    proof[str(folder)] = digest
    records["fit"] = meta
    return records, proof, success


def extract(root, records, paths, ident, success):
    """Reuse the original BATCH forecast reducers, with the actual B10 history balance."""
    rows, models = defaultdict(list), {}
    meta = records["fit"]
    seed = records["validation"]["seed"]
    key = ("m48", "expanded", seed, "extended")
    batch_summary.add_variant(
        rows,
        key,
        records,
        dict(max_live=training_balance(meta)),
        {},
        seed_summary.targets(root, ident),
        paths,
        success,
        models,
        {},
    )
    objective = records["validation"]["objective"]
    values = {k: [dict(objective=objective, **r) for r in rs] for k, rs in rows.items()}
    values["work"] = []
    for stage in ("fit", *KINDS):
        r = records[stage]
        path = Path(records["validation"]["fit_path"]) if stage == "fit" else paths[stage]
        values["work"].append(
            dict(
                objective=objective,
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
    verify(set(values) == set(TABLES), "missing B10 score table")
    bridge_fit_summary.check_attempts(values, (objective,))
    verify(
        len(values["attempts"]) == 68
        and len(values["endpoints"]) == 20
        and len(values["development"]) == 16
        and len(values["overview"]) == 2
        and len(values["choices"]) == 3 * sum(r["development_n"] for r in values["overview"])
        and len(values["terms"]) == 3 * len(values["choices"]),
        "B10 per-fit score grid",
    )
    return values


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B10 physical root")
    verify(
        args.output.resolve().is_relative_to((args.root / assess.BASE / "assess").resolve())
        and not args.output.exists(),
        "new B10 summary directory",
    )
    proc, ident = runtime(args)
    verify(
        proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()),
        "CPU/thread contract",
    )
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    paths = {k: getattr(args, k).resolve() for k in KINDS}
    records, proof, success = read_pair(args.root, paths, ident)
    tables = extract(args.root, records, paths, ident, success)
    prediction = records["validation"]
    verify(
        source == source_ids()
        and protocol == assess.protocol_digest()
        and all(sha(Path(path) / "run.json") == digest for path, digest in proof.items()),
        "changed B10 score inputs",
    )
    hashes = seed_summary.scale.export(args.output, {k: v for k, v in tables.items() if v})
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=batch_assess.protocol_digest(),
        objective=prediction["objective"],
        seed=prediction["seed"],
        fit=prediction["fit"],
        starting=prediction["starting"],
        fit_path=prediction["fit_path"],
        prediction_paths={k: str(v) for k, v in paths.items()},
        proof=proof,
        successful=success,
        counts={k: len(v) for k, v in tables.items()},
        development=list(assess.original.DEVELOPMENT),
        main=list(assess.long.MAIN),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B10 summary memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["objective"], record["seed"], record["successful"], record["cpu_s"], flush=True)
    return record


def load_summary(root, folder, objective, seed, ident):
    """Reverify the sealed score tables and report/checkpoint dependencies without new forecasts."""
    folder = Path(folder).resolve()
    verify(folder.is_relative_to((root / assess.BASE / "assess").resolve()), "B10 summary scope")
    record, digest = weak_directions.complete_report(folder)
    seal = read_json(folder / "complete.json")
    fit = Path(record["fit_path"]).resolve()
    meta, _, ck = assess.verified_fit(root, fit, "validation")
    verify(
        record["objective"] == meta["objective"] == objective
        and record["seed"] == meta["contract"]["seed"] == seed
        and record["protocol"] == assess.protocol_digest()
        and record["scoring_protocol"] == batch_assess.protocol_digest()
        and record["source"] == source_ids()
        and record["runtime"] == meta["runtime"] == ident
        and record["fit"] == ck
        and record["starting"] == meta["starting"]
        and tuple(record["development"]) == assess.original.DEVELOPMENT
        and tuple(record["main"]) == assess.long.MAIN,
        "different B10 summary checkpoint or protocol",
    )
    proof = {Path(p).resolve(): h for p, h in record["proof"].items()}
    expected = {fit: ck["report"]}
    for kind in KINDS:
        path = Path(record["prediction_paths"][kind]).resolve()
        verify(
            path.is_relative_to((root / assess.BASE / "assess").resolve()) and path in proof, "B10 forecast dependency"
        )
        prediction, actual = weak_directions.complete_report(path)
        verify(
            actual == proof[path]
            and prediction["status"] == "complete"
            and prediction["fit_kind"] == "pair"
            and prediction["runtime"] == ident
            and prediction["protocol"] == batch_assess.protocol_digest()
            and read_json(path / "complete.json") == assess.capacity.seal(prediction, actual)
            and prediction["fit"] == ck
            and prediction["starting"] == meta["starting"]
            and prediction["kind"] == kind
            and prediction["objective"] == objective
            and prediction["seed"] == seed
            and prediction["source"] == assess.source_ids()
            and prediction["training_protocol"] == assess.protocol_digest(),
            "changed B10 source prediction",
        )
        expected[path] = actual
    verify(proof == expected and sha(fit / "run.json") == ck["report"], "unexpected B10 summary dependency")
    verify(
        set(record["counts"]) == set(TABLES) and set(seal) == {"run", *(k for k, n in record["counts"].items() if n)},
        "B10 table seal",
    )
    tables = {
        name: bridge_fit_summary.table(folder / (name + ".tsv"), seal[name], n) if n else []
        for name, n in record["counts"].items()
    }
    bridge_fit_summary.check_attempts(tables, (objective,))
    for kind, domain in (("validation", "development"), ("long", "long")):
        verify(
            sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"])
            == record["successful"][kind],
            "B10 forecast readback count",
        )
    return tables, dict(
        path=str(folder),
        report=digest,
        receipt=sha(folder / "complete.json"),
        fit=ck,
        starting=meta["starting"],
        proof=record["proof"],
        tables={k: seal.get(k) for k in TABLES},
    )


if __name__ == "__main__":
    run(cli)
