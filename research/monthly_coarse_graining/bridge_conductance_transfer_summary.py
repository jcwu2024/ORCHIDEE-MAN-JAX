"""B11d 从原日值与终态独立读回后，比较 joint 与同种子历史 M48。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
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

from collections import defaultdict

from . import bridge_assess_summary, bridge_pair_summary, seed_summary, weak_directions
from . import bridge_conductance_transfer as transfer
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS = transfer.SEEDS
KINDS = transfer.KINDS
BACKENDS = bridge_pair_summary.BACKENDS


def source_ids():
    return transfer.source_ids() | scripts(
        ("bridge_assess_summary", "bridge_fit_summary", "bridge_pair_summary", "bridge_conductance_transfer_summary")
    )


def read_joint(root, seed, ident, gate_sha):
    """Validate B11d guard and control before opening any actual forecast archive."""
    records, proof, successful = {}, {}, {}
    paths = {k: transfer.forecast_path(root, k, seed) for k in KINDS}
    for kind, path in paths.items():
        r, digest, n = transfer.readback(root, path, ident, gate_sha)
        verify(
            r["kind"] == kind and r["seed"] == seed and r["objective"] == transfer.OBJECTIVE,
            "wrong B11d prediction identity",
        )
        records[kind], proof[str(path)], successful[kind] = r, digest, n
    left, right = (records[k] for k in KINDS)
    for field in (
        "fit",
        "fit_path",
        "guard",
        "enabled",
        "source",
        "gate_sha",
        "network",
        "training_roster",
        "training_windows",
    ):
        verify(left[field] == right[field], "different B11d assessment pairs")
    fit = transfer.original.historical_path(root, "fit", seed)
    meta, digest = weak_directions.complete_report(fit)
    verify(digest == transfer.original.CONTROL[seed]["fit"] == left["fit"]["report"], "changed frozen M48 fit")
    records["fit"], proof[str(fit)] = meta, digest
    rows, _ = bridge_assess_summary.extract(records, paths, ident, root, successful)
    tables = {k: [dict(objective=transfer.OBJECTIVE, **r) for r in v] for k, v in rows.items()}
    tables["work"] = [
        dict(
            objective=transfer.OBJECTIVE,
            seed=seed,
            stage=kind,
            report=proof[str(paths[kind])],
            cpu=records[kind]["cpu"],
            git=records[kind]["git"],
            cpu_s=records[kind]["cpu_s"],
            wall_s=records[kind]["wall_s"],
            peak_mib=records[kind]["peak_mib"],
        )
        for kind in KINDS
    ]
    return tables, dict(
        proof=proof, successful=successful, fit=left["fit"], guard=left["guard"], enabled=left["enabled"]
    )


def architecture_rows(seed, original, current):
    """Keep frozen backbone and newly trained correction counts distinct."""
    verify(original["fit"] == current["fit"], "B11d historical backbone match")
    ck = current["guard"]["checkpoint"]
    verify(all(ck[k] == v for k, v in original["fit"].items()), "B11d correction uses frozen backbone")
    head = current["guard"]["head"]
    flags = current["enabled"]
    verify(
        head["parameters"] == transfer.CORRECTION_PARAMETERS and flags == current["guard"]["gate"]["selected"],
        "B11d correction parameter count or switches",
    )
    return [
        dict(
            seed=seed,
            objective=label,
            base_parameters=transfer.BASE_PARAMETERS,
            additional_parameters=added,
            total_parameters=transfer.BASE_PARAMETERS + added,
            supply_correction=(label == transfer.OBJECTIVE and "h" in flags),
            humidity_correction=(label == transfer.OBJECTIVE and "dq" in flags),
            backbone_report=original["fit"]["report"],
            backbone_weights=original["fit"]["weights"],
            head_fit=head["fit"] if added else None,
            head_evaluation=head["evaluation"] if added else None,
        )
        for label, added in (("historical", 0), (transfer.OBJECTIVE, transfer.CORRECTION_PARAMETERS))
    ]


def eligibility(gates):
    expected = {(seed, backend) for seed in SEEDS for backend in BACKENDS}
    verify(
        {(r["seed"], r["backend"]) for r in gates} == expected
        and len(gates) == len(expected)
        and all(r["objective"] == transfer.OBJECTIVE and r["reference"] == "historical" for r in gates),
        "B11d main gate grid",
    )
    strict, signed = [all(r["full_eligible"] for r in gates if r["backend"] == b) for b in BACKENDS]
    return dict(
        objective=transfer.OBJECTIVE,
        reference="historical",
        strict_both_seeds=strict,
        signed_both_seeds=signed,
        candidate_eligible=strict and signed,
    )


def collect(root, ident, gate_sha):
    rows, tables, inputs, values = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        current, now = read_joint(root, seed, ident, gate_sha)
        old, prior = bridge_pair_summary.historical(root, seed, ident)
        tables["historical", seed], tables[transfer.OBJECTIVE, seed] = old, current
        inputs[f"historical/{seed}"], inputs[f"{transfer.OBJECTIVE}/{seed}"] = prior, now
        rows["architecture"].extend(architecture_rows(seed, prior, now))
        print(seed, "old", prior["successful"], "joint", now["successful"], flush=True)
    for key, data in tables.items():
        values[key] = bridge_pair_summary.model_values(data, *key)
        for name, records in data.items():
            dest = "raw_choices" if name == "choices" else name
            rows[dest].extend(records)
    first, second = (inputs[f"{transfer.OBJECTIVE}/{s}"] for s in SEEDS)
    verify(
        first["guard"]["gate"] == second["guard"]["gate"]
        and first["guard"]["control"] == second["guard"]["control"]
        and first["enabled"] == second["enabled"]
        and first["guard"]["gate"]["report"] == gate_sha,
        "different B11d process gate across seeds",
    )
    bridge_pair_summary.add_comparison(rows, tables, values, transfer.OBJECTIVE, "historical")
    rows["eligibility"] = [eligibility(rows["gates"])]
    verify(
        len(rows["architecture"]) == 4
        and len(rows["attempts"]) == 272
        and len(rows["development"]) == 64
        and len(rows["endpoints"]) == 80
        and len(rows["choices"]) == 96
        and len(rows["decisions"]) == 64
        and len(rows["gates"]) == 4
        and len(rows["pairs"]) == 36
        and len(rows["sites"]) == 270,
        "B11d complete denominators",
    )
    return rows, inputs


def sealed_report(path, digest):
    return sha(path / "run.json") == digest and read_json(path / "complete.json")["run"] == digest


def check_evidence(root, inputs, gate_sha):
    bridge_pair_summary.check_evidence(inputs)
    base = root / transfer.BASE
    verify(sealed_report(base / "report", gate_sha), "changed B11c gate report")
    for seed in SEEDS:
        proof = inputs[f"{transfer.OBJECTIVE}/{seed}"]["guard"]
        verify(
            sealed_report(base / "fit" / "joint" / str(seed), proof["head"]["fit"])
            and sealed_report(base / "eval" / "joint" / str(seed), proof["head"]["evaluation"])
            and all(sealed_report(base / "control" / key, digest) for key, digest in proof["control"].items()),
            "changed B11d head, evaluation or control report",
        )


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == transfer.ROOT.resolve(), "fixed B11d root")
    verify(
        args.output.resolve().is_relative_to((args.root / transfer.BASE).resolve()) and not args.output.exists(),
        "new B11d summary directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in transfer.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source = source_ids()
    rows, inputs = collect(args.root, ident, args.gate_sha)
    check_evidence(args.root, inputs, args.gate_sha)
    verify(source == source_ids(), "changed B11d summary sources")
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_CONDUCTANCE_TRANSFER_{k.upper()}": v for k, v in rows.items() if v}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=transfer.PROTOCOL,
        gate_sha=args.gate_sha,
        inputs=inputs,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"][0],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B11d summary memory bound")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["eligibility"], record["counts"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
