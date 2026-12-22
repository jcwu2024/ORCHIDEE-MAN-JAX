"""B18 第 2 项后半，原开发与长期站对 B10 joint 和 historical 的两种子评价。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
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

from . import bridge_direction_assess as assess
from . import bridge_direction_readback as read
from . import bridge_pair_assess_summary as joint_read
from . import bridge_pair_summary as comparison
from . import seed_summary
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS, BACKENDS = assess.SEEDS, comparison.BACKENDS
OBJECTIVE = assess.OBJECTIVE
REFERENCES = ("historical", "joint")
MODELS = (*REFERENCES, OBJECTIVE)


def source_ids():
    return read.source_ids() | comparison.source_ids() | scripts(("bridge_direction_summary",))


def summary_path(root):
    return root / assess.ASSESS / "summary"


def joint_summary(root, seed, ident):
    folder = root / assess.pair.BASE / "assess" / "joint" / str(seed) / "summary"
    return joint_read.load_summary(root, folder, "joint", seed, ident)


def check_pairing(evidence, seed):
    prior, joint, rotate = (evidence[f"{label}/{seed}"] for label in MODELS)
    verify(
        all(joint["starting"][k] == v for k, v in prior["fit"].items())
        and joint["starting"]["step"] == 1450
        and joint["starting"] == rotate["starting"]
        and joint["fit"] == rotate["joint_fit"]
        and rotate["rotation"]["joint"] == joint["fit"]["report"]
        and rotate["fit"]["network"] == joint["fit"]["network"] == prior["fit"]["network"],
        "B18 same-seed initial weights, ordinary architecture and B10 reference",
    )


def eligibility(gates):
    expected = {(OBJECTIVE, ref, seed, backend) for ref in REFERENCES for seed in SEEDS for backend in BACKENDS}
    verify(
        len(gates) == len(expected)
        and {(r["objective"], r["reference"], r["seed"], r["backend"]) for r in gates} == expected,
        "B18 comparison gate grid",
    )
    rows = []
    for ref in REFERENCES:
        data = [r for r in gates if r["reference"] == ref]
        strict, signed = (all(r["full_eligible"] for r in data if r["backend"] == b) for b in BACKENDS)
        rows.append(
            dict(
                objective=OBJECTIVE,
                reference=ref,
                strict_both_seeds=strict,
                signed_both_seeds=signed,
                full_eligible=strict and signed,
            )
        )
    result = {r["reference"]: r["full_eligible"] for r in rows}
    return rows, dict(
        objective=OBJECTIVE,
        vs_historical=result["historical"],
        vs_joint=result["joint"],
        forecast_eligible=all(result.values()),
    )


def collect(root, ident):
    rows, tables, evidence, values = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        tables["historical", seed], evidence[f"historical/{seed}"] = comparison.historical(root, seed, ident)
        tables["joint", seed], evidence[f"joint/{seed}"] = joint_summary(root, seed, ident)
        tables[OBJECTIVE, seed], evidence[f"{OBJECTIVE}/{seed}"] = read.load_summary(root, seed, ident)
        check_pairing(evidence, seed)
        print("B18 paired", seed, flush=True)
    first, second = (evidence[f"{OBJECTIVE}/{s}"] for s in SEEDS)
    verify(
        first["training_windows"] == second["training_windows"]
        and all(first["rotation"][k] == second["rotation"][k] for k in ("selection", "teacher", "rotated_sites")),
        "B18 same admitted direction cohort and windows across seeds",
    )
    for key, data in tables.items():
        values[key] = comparison.model_values(data, *key)
        for name, items in data.items():
            rows["raw_choices" if name == "choices" else name].extend(items)
    for reference in REFERENCES:
        comparison.add_comparison(rows, tables, values, OBJECTIVE, reference)
    rows["eligibility"], decision = eligibility(rows["gates"])
    rows["candidate"] = [decision]
    fits, contrasts = len(MODELS) * len(SEEDS), len(REFERENCES)
    verify(
        len(rows["attempts"]) == 68 * fits
        and len(rows["development"]) == 16 * fits
        and len(rows["endpoints"]) == 20 * fits
        and len(rows["work"]) == 3 * fits
        and len(rows["pairs"]) == 36 * contrasts
        and len(rows["sites"]) == 270 * contrasts
        and len(rows["choices"]) == 96 * contrasts
        and len(rows["decisions"]) == 64 * contrasts
        and len(rows["gates"]) == 4 * contrasts,
        "B18 complete raw and paired denominator",
    )
    return rows, evidence


def check_evidence(root, evidence):
    comparison.check_evidence(evidence)
    for seed in SEEDS:
        folders = dict(
            historical=assess.pair.original.historical_path(root, "fit", seed),
            joint=assess.joint_path(root, seed),
            rotate=assess.fit_path(root, seed),
        )
        for label, folder in folders.items():
            ck = evidence[f"{label}/{seed}"]["fit"]
            meta = read_json(folder / "run.json", ck["report"])
            verify(
                assess.pair.shared_assess.provenance(folder, ck["step"], meta["roster"]) == ck
                and assess.pair.spatial_evidence.digest(folder / meta["checkpoints"][str(ck["step"])]["file"])
                == ck["weights"],
                "changed B18 comparison checkpoint",
            )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B18 physical root")
    verify(
        args.output.resolve() == summary_path(args.root).resolve() and not args.output.exists(),
        "registered fresh B18 aggregate directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    rows, evidence = collect(args.root, ident)
    check_evidence(args.root, evidence)
    verify(source == source_ids() and protocol == assess.protocol_digest(), "changed B18 assessment sources")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_DIRECTION_ASSESS_{name.upper()}": values for name, values in rows.items() if values}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.pair.batch.protocol_digest(),
        comparisons=[(OBJECTIVE, ref) for ref in REFERENCES],
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"],
        candidate=rows["candidate"][0],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B18 summary memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["candidate"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
