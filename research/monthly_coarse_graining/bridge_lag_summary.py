"""B17 第 2 项，两种子各自与 historical、B10 joint 及跨模式配对。"""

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

from . import bridge_lag_assess as assess
from . import bridge_lag_readback as read
from . import bridge_pair_assess_summary as joint_read
from . import bridge_pair_summary as comparison
from . import seed_summary, shared_assess, spatial_evidence
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS = assess.SEEDS
BACKENDS = comparison.BACKENDS
MODELS = ("historical", "joint", *assess.MODES)
COMPARISONS = (
    ("water", "historical"),
    ("water", "joint"),
    ("canopy", "historical"),
    ("canopy", "joint"),
    ("canopy", "water"),
)


def source_ids():
    return read.source_ids() | comparison.source_ids() | scripts(("bridge_lag_summary",))


def summary_path(root):
    return root / assess.ASSESS / "summary"


def joint_summary(root, seed, ident):
    folder = root / assess.pair.BASE / "assess" / "joint" / str(seed) / "summary"
    return joint_read.load_summary(root, folder, "joint", seed, ident)


def check_pairing(inputs, seed):
    old, joint, water, canopy = (inputs[f"{label}/{seed}"] for label in MODELS)
    verify(
        all(joint["starting"][k] == v for k, v in old["fit"].items())
        and joint["starting"]["step"] == 1450
        and joint["starting"] == water["starting"] == canopy["starting"]
        and water["joint_fit"] == canopy["joint_fit"] == joint["fit"]
        and water["training_windows"] == canopy["training_windows"]
        and water["fit"]["network"] == assess.network("water", seed)
        and canopy["fit"]["network"] == assess.network("canopy", seed),
        "B17 same-seed old initialization and B10 joint comparator",
    )


def eligibility(gates):
    """Both strict seeds and both signed seeds must satisfy every registered contrast gate."""
    expected = {(a, b, s, backend) for a, b in COMPARISONS for s in SEEDS for backend in BACKENDS}
    verify(
        len(gates) == len(expected)
        and {(r["objective"], r["reference"], r["seed"], r["backend"]) for r in gates} == expected,
        "B17 comparison gate grid",
    )
    rows = []
    for objective, reference in COMPARISONS:
        data = [r for r in gates if (r["objective"], r["reference"]) == (objective, reference)]
        strict, signed = (all(r["full_eligible"] for r in data if r["backend"] == b) for b in BACKENDS)
        rows.append(
            dict(
                objective=objective,
                reference=reference,
                strict_both_seeds=strict,
                signed_both_seeds=signed,
                full_eligible=strict and signed,
            )
        )
    complete = {(r["objective"], r["reference"]): r["full_eligible"] for r in rows}
    candidates = [
        dict(
            objective=mode,
            vs_historical=complete[mode, "historical"],
            vs_joint=complete[mode, "joint"],
            vs_water=complete[mode, "water"] if mode == "canopy" else None,
            forecast_eligible=complete[mode, "historical"] and complete[mode, "joint"],
        )
        for mode in assess.MODES
    ]
    return rows, candidates


def collect(root, ident):
    rows, tables, evidence, values = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        tables["historical", seed], evidence[f"historical/{seed}"] = comparison.historical(root, seed, ident)
        tables["joint", seed], evidence[f"joint/{seed}"] = joint_summary(root, seed, ident)
        for mode in assess.MODES:
            tables[mode, seed], evidence[f"{mode}/{seed}"] = read.load_summary(root, mode, seed, ident)
        check_pairing(evidence, seed)
        print("B17 paired", seed, flush=True)
    windows = [evidence[f"{mode}/{seed}"]["training_windows"] for mode in assess.MODES for seed in SEEDS]
    verify(all(x == windows[0] for x in windows), "B17 same 58 training windows in all four fits")
    for key, data in tables.items():
        values[key] = comparison.model_values(data, *key)
        for name, items in data.items():
            rows["raw_choices" if name == "choices" else name].extend(items)
    for objective, reference in COMPARISONS:
        comparison.add_comparison(rows, tables, values, objective, reference)
    rows["eligibility"], rows["candidates"] = eligibility(rows["gates"])
    fits, contrasts = len(MODELS) * len(SEEDS), len(COMPARISONS)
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
        "B17 complete raw and paired denominator",
    )
    return rows, evidence


def check_evidence(root, evidence):
    comparison.check_evidence(evidence)
    for seed in SEEDS:
        for label in MODELS:
            if label == "historical":
                folder = assess.original.historical_path(root, "fit", seed)
            elif label == "joint":
                folder = assess.joint_path(root, seed)
            else:
                folder = assess.fit_path(root, label, seed)
            ck = evidence[f"{label}/{seed}"]["fit"]
            meta = read_json(folder / "run.json", ck["report"])
            verify(
                shared_assess.provenance(folder, ck["step"], meta["roster"]) == ck
                and spatial_evidence.digest(folder / meta["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
                "changed B17 comparison checkpoint",
            )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B17 physical root")
    verify(
        args.output.resolve() == summary_path(args.root).resolve() and not args.output.exists(),
        "registered fresh B17 aggregate directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    rows, evidence = collect(args.root, ident)
    check_evidence(args.root, evidence)
    verify(source == source_ids() and protocol == assess.protocol_digest(), "changed B17 assessment sources")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_LAG_ASSESS_{name.upper()}": values for name, values in rows.items() if values}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.batch.protocol_digest(),
        comparisons=COMPARISONS,
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"],
        candidates=rows["candidates"],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B17 overview memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["candidates"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
