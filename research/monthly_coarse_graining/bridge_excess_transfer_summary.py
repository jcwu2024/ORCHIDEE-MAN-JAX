"""B7c 逐轨迹读回、原评分、同种子与两种子配对结果。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--gate-sha", required=True)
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

import csv
from collections import defaultdict

from . import batch_assess, bridge_assess, weak_directions
from . import bridge_assess_summary as original
from . import bridge_excess_transfer as transfer
from . import bridge_fit_summary as paired
from .compact_audit import sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

KINDS = ("validation", "long")
SEEDS = (43, 71)
BACKENDS = original.BACKENDS


def read_seed(root, seed, ident, gate_sha):
    old, new, proof, success = {}, {}, {}, dict(old={}, coupled={})
    old_paths = {k: bridge_assess.historical_path(root, k, seed) for k in KINDS}
    new_paths = {k: root / transfer.TRANSFER / k / str(seed) for k in KINDS}
    for k in KINDS:
        prior, digest, n = batch_assess.readback(root, old_paths[k], ident)
        verify(digest == bridge_assess.CONTROL[seed][k], "changed B7c historical forecast")
        old[k], success["old"][k] = prior, n
        proof[str(old_paths[k])] = digest
        current, digest, n = transfer.readback(root, new_paths[k], ident, gate_sha)
        new[k], success["coupled"][k] = current, n
        proof[str(new_paths[k])] = digest
    for field in ("fit", "fit_path", "seed", "head", "control", "gate", "source"):
        verify(new["validation"][field] == new["long"][field], "different B7c assessment pairs")
    for k in KINDS:
        verify(new[k]["fit"] == old[k]["fit"] and new[k]["seed"] == old[k]["seed"] == seed, "different B7c backbone")
    fit_path = bridge_assess.historical_path(root, "fit", seed)
    meta, digest = weak_directions.complete_report(fit_path)
    verify(digest == bridge_assess.CONTROL[seed]["fit"], "changed B7c historical weights")
    old["fit"] = new["fit"] = meta
    proof[str(fit_path)] = digest
    control_path = transfer.control_path(root, seed)
    control, digest = weak_directions.complete_report(control_path)
    verify(digest == new["validation"]["control"] and control["comparison"]["passed"], "changed B7c control")
    proof[str(control_path)] = digest
    return old, new, old_paths, new_paths, control, proof, success


def control_rows(seed, control):
    result = []
    comparison = control["comparison"]
    for backend, r in comparison["disabled"].items():
        result.append(
            dict(
                seed=seed,
                comparison="disabled",
                backend=backend,
                **{k: v for k, v in r.items() if k not in ("daily", "final")},
            )
        )
    r = comparison["coupled_archive"]
    result.append(
        dict(
            seed=seed,
            comparison="B7b_archive",
            backend="signed",
            **{k: v for k, v in r.items() if k not in ("daily", "final")},
        )
    )
    overlap = comparison["enabled_overlap"]
    result.append(
        dict(
            seed=seed,
            comparison="enabled_overlap",
            backend="both",
            **{
                k: v
                for k, v in overlap.items()
                if k not in ("daily", "final", "obs_max_abs", "observation_sign_mismatches")
            },
        )
    )
    return result


def timing_rows(root, seed, old, new, control):
    backbone = old["fit"]
    head_folder = root / transfer.BASE / "fit" / str(seed)
    head, digest = transfer.live.fit.sealed(head_folder, seed)
    verify(digest == transfer.live.RECEIPTS[seed], "changed B7a training cost")
    coupled = head["fits"]["coupled"]
    rows = [
        dict(
            seed=seed,
            stage="backbone_joint",
            parameters=backbone["parameters"],
            updates=backbone["completed"],
            examples=2900,
            years=24600,
            cpu_s=backbone["cpu_s"],
            wall_s=backbone["wall_s"],
            peak_mib=backbone["peak_mib"],
            report=new["validation"]["fit"]["report"],
        ),
        dict(
            seed=seed,
            stage="coupled_head",
            parameters=head["parameters"],
            updates=sum(r["updates"] for r in coupled["epochs"]),
            examples=sum(r["samples"] for r in coupled["epochs"]),
            cpu_s=coupled["cpu_s"],
            wall_s=coupled["wall_s"],
            peak_mib=None,
            report=digest,
        ),
        dict(
            seed=seed,
            stage="control",
            parameters=1178,
            cpu_s=control["cpu_s"],
            wall_s=control["wall_s"],
            peak_mib=control["peak_mib"],
            report=new["validation"]["control"],
        ),
    ]
    for name, records in (("old", old), ("coupled", new)):
        for kind in KINDS:
            r = records[kind]
            folder = (
                bridge_assess.historical_path(root, kind, seed)
                if name == "old"
                else root / transfer.TRANSFER / kind / str(seed)
            )
            rows.append(
                dict(
                    seed=seed,
                    stage=f"{name}_{kind}",
                    cpu_s=r["cpu_s"],
                    wall_s=r["wall_s"],
                    peak_mib=r["peak_mib"],
                    report=sha(folder / "run.json"),
                )
            )
    return rows


def add_case(rows, seed, before, after, left, right):
    labels = ("historical", "coupled")
    for name, data in zip(labels, (before, after), strict=True):
        for table, items in data.items():
            target = "raw_choices" if table == "choices" else table
            rows[target].extend(dict(objective=name, **r) for r in items)
    values = {b: (left[b], right[b]) for b in BACKENDS}
    for backend, (a, b) in values.items():
        header = dict(objective="coupled", aggregation="seed", seed=seed, backend=backend)
        counts = [{m: dict.fromkeys(side[m], 1) for m in paired.METRICS} for side in (a, b)]
        pairs, sites, results = paired.pair_rows(header, a, b, counts)
        rows["pairs"].extend(pairs)
        rows["sites"].extend(sites)
        original_counts = original.decision_pairs(before, after, backend)
        table = {
            k: [
                dict(objective=label, **r)
                for label, source in zip(labels, (before, after), strict=True)
                for r in source[k]
            ]
            for k in ("choices", "development")
        }
        table["decisions"] = original_counts
        cases, decisions = paired.choice_rows(table, header, *labels)
        rows["choices"].extend(cases)
        rows["decisions"].extend(decisions)
        rows["gates"].append(paired.gate(header, results, decisions))
    return values


def save(path, data):
    """Portable, full precision score tables, including optional failure fields."""
    fields = list(dict.fromkeys(k for row in data for k in row))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return sha(path)


def run(args):
    started = (process_time(), perf_counter())
    verify(args.root.resolve() == transfer.ROOT.resolve(), "B7c physical root")
    verify(
        args.output.resolve().is_relative_to((args.root / transfer.TRANSFER).resolve()) and not args.output.exists(),
        "new B7c summary",
    )
    proc, ident = runtime(args)
    worktree = worktree_identity()
    ids = identity(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in transfer.ENV.items()), "single CPU")
    _, gate = transfer.checked_gate(args.root, args.gate_sha)
    source = transfer.source_ids() | scripts(
        ("bridge_excess_transfer_summary", "bridge_assess_summary", "bridge_fit_summary")
    )
    rows, proof, values, successful = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        old, new, old_paths, new_paths, control, inputs, success = read_seed(args.root, seed, ident, args.gate_sha)
        proof.update(inputs)
        successful[str(seed)] = success
        before, left = original.extract(old, old_paths, ident, args.root, success["old"])
        after, right = original.extract(new, new_paths, ident, args.root, success["coupled"])
        values[seed] = add_case(rows, seed, before, after, left, right)
        rows["control"].extend(control_rows(seed, control))
        rows["timing"].extend(timing_rows(args.root, seed, old, new, control))
        verify(proc.memory_info().peak_wset / 2**20 < 3072, "B7c summary memory bound")
        print("read", seed, success, flush=True)
    for backend in BACKENDS:
        header = dict(objective="coupled", aggregation="two_seed_site_mean", seed=None, backend=backend)
        sides, counts = paired.average_metrics({s: values[s][backend] for s in SEEDS})
        pairs, sites, _ = paired.pair_rows(header, *sides, counts)
        rows["pairs"].extend(pairs)
        rows["sites"].extend(sites)
    strict, signed = [all(r["full_eligible"] for r in rows["gates"] if r["backend"] == b) for b in BACKENDS]
    rows["eligibility"] = [
        dict(strict_both_seeds=strict, signed_both_seeds=signed, candidate_eligible=strict and signed)
    ]
    verify(
        len(rows["attempts"]) == 272
        and len(rows["development"]) == 64
        and len(rows["endpoints"]) == 80
        and len(rows["choices"]) == 96
        and len(rows["decisions"]) == 64
        and len(rows["gates"]) == 4
        and len(rows["pairs"]) == 36
        and len(rows["sites"]) == 270,
        "complete B7c denominators",
    )
    verify(
        source
        == (
            transfer.source_ids()
            | scripts(("bridge_excess_transfer_summary", "bridge_assess_summary", "bridge_fit_summary"))
        )
        and gate == transfer.checked_gate(args.root, args.gate_sha)[1]
        and all(sha(Path(path) / "run.json") == digest for path, digest in proof.items()),
        "changed B7c summary sources",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {
        f"BRIDGE_EXCESS_C_{name.upper()}": save(args.output / f"BRIDGE_EXCESS_C_{name.upper()}.tsv", data)
        for name, data in rows.items()
        if data
    }
    record = dict(
        **ids,
        worktree=worktree,
        runtime=ident,
        source=source,
        gate=gate,
        proof=proof,
        successful=successful,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"][0],
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["eligibility"], record["cpu_s"], record["peak_mib"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
