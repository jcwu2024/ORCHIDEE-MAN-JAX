"""B20 两参照和三个嵌套模式之间的开发与长期两种子评价。"""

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

from . import bridge_lag_summary as lag
from . import bridge_pair_summary as comparison
from . import bridge_rain_assess as assess
from . import bridge_rain_readback as read
from . import seed_summary
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS, BACKENDS = assess.SEEDS, comparison.BACKENDS
REFERENCES = ("historical", "joint")
MODELS = (*REFERENCES, *assess.MODES)
NESTED = (("living", "weather"), ("weather", "today"), ("living", "today"))
COMPARISONS = tuple((m, ref) for m in assess.MODES for ref in REFERENCES) + NESTED
PRIORITY = ("living", "weather", "today")


def source_ids():
    return read.source_ids() | comparison.source_ids() | scripts(("bridge_lag_summary", "bridge_rain_summary"))


def summary_path(root):
    return root / assess.ASSESS / "summary"


def check_pairing(inputs, seed):
    old, joint = (inputs[f"{label}/{seed}"] for label in REFERENCES)
    current = [inputs[f"{mode}/{seed}"] for mode in assess.MODES]
    verify(
        joint["starting"]["step"] == 1450
        and all(joint["starting"][k] == v for k, v in old["fit"].items())
        and all(item["starting"] == joint["starting"] and item["joint_fit"] == joint["fit"] for item in current)
        and all(item["training_windows"] == current[0]["training_windows"] for item in current)
        and all(
            item["fit"]["network"] == assess.network(mode, seed)
            for mode, item in zip(assess.MODES, current, strict=True)
        ),
        "B20 same-seed original initialization and B10 joint comparator",
    )


def eligibility(gates):
    """Use both seeds and both original entry points for each individual contrast."""
    expected = {(a, b, s, backend) for a, b in COMPARISONS for s in SEEDS for backend in BACKENDS}
    verify(
        len(gates) == len(expected)
        and {(r["objective"], r["reference"], r["seed"], r["backend"]) for r in gates} == expected,
        "B20 comparison gate grid",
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
            priority=i,
            vs_historical=complete[mode, "historical"],
            vs_joint=complete[mode, "joint"],
            vs_today=complete.get((mode, "today")),
            vs_weather=complete.get((mode, "weather")),
            forecast_eligible=complete[mode, "historical"] and complete[mode, "joint"],
        )
        for i, mode in enumerate(PRIORITY, 1)
    ]
    return rows, candidates


def comparison_rows(tables):
    """Reduce the complete planned set of model/seed score tables."""
    verify(set(tables) == {(label, seed) for label in MODELS for seed in SEEDS}, "B20 model grid")
    rows, values = defaultdict(list), {}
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
        "B20 complete raw and paired denominators",
    )
    return rows


def collect(root, ident):
    tables, evidence = {}, {}
    for seed in SEEDS:
        tables["historical", seed], evidence[f"historical/{seed}"] = comparison.historical(root, seed, ident)
        tables["joint", seed], evidence[f"joint/{seed}"] = lag.joint_summary(root, seed, ident)
        for mode in assess.MODES:
            tables[mode, seed], evidence[f"{mode}/{seed}"] = read.load_summary(root, mode, seed, ident)
        check_pairing(evidence, seed)
        print("B20 paired", seed, flush=True)
    windows = [evidence[f"{mode}/{seed}"]["training_windows"] for mode in assess.MODES for seed in SEEDS]
    verify(all(x == windows[0] for x in windows), "B20 same 58 training windows in all six fits")
    return comparison_rows(tables), evidence


def check_evidence(root, evidence):
    comparison.check_evidence(evidence)
    for seed in SEEDS:
        folders = dict(
            historical=assess.pair.original.historical_path(root, "fit", seed),
            joint=assess.joint_path(root, seed),
            **{mode: assess.fit_path(root, mode, seed) for mode in assess.MODES},
        )
        for label, folder in folders.items():
            ck = evidence[f"{label}/{seed}"]["fit"]
            meta = read_json(folder / "run.json", ck["report"])
            verify(
                assess.pair.shared_assess.provenance(folder, ck["step"], meta["roster"]) == ck
                and assess.pair.spatial_evidence.digest(folder / meta["checkpoints"][str(ck["step"])]["file"])
                == ck["weights"],
                "changed B20 comparison checkpoint",
            )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B20 physical root")
    verify(
        args.output.resolve() == summary_path(args.root).resolve() and not args.output.exists(),
        "registered fresh B20 aggregate",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    rows, evidence = collect(args.root, ident)
    check_evidence(args.root, evidence)
    verify(source == source_ids() and protocol == assess.protocol_digest(), "changed B20 assessment sources")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_RAIN_ASSESS_{name.upper()}": values for name, values in rows.items() if values}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scoring_protocol=assess.pair.batch.protocol_digest(),
        comparisons=COMPARISONS,
        inputs=evidence,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"],
        candidates=rows["candidates"],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B20 overview memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["candidates"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
