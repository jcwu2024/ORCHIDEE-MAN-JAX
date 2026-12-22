"""B23 autonomous ordinary-CO2 five-arm process forecasts, on the original 58 sites."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seed", choices=(43, 71), type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_direction_process as direction
from . import bridge_enrich_reference as teacher
from . import bridge_pair_process as pair
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE, PLAN, PLAN_SHA = teacher.BASE, teacher.PLAN, teacher.PLAN_SHA
trace, read = pair.trace, pair.read
SEEDS, UPDATES, TABLES = pair.SEEDS, pair.UPDATES, pair.TABLES
MODE, PARAMETERS = "enrich", direction.PARAMETERS
site_trace = direction.site_trace  # Preserve the original five attempts even if 021 fails.
PROOF_FIELDS = (
    "selection",
    "teacher",
    "verification",
    "rotated_sites",
    "schedule",
    "original_schedule",
    "joint",
    "joint_protocol",
    "joint_control",
    "exposure",
)


def source_files():
    from . import bridge_enrich_fit as fit

    return tuple(dict.fromkeys((*fit.SOURCES, *pair.SOURCES, "bridge_direction_process", "bridge_enrich_process")))


def rotation_proof(meta):
    return {k: meta["contract"][k] for k in PROOF_FIELDS}


def check_fit(meta, joint, seed, ident, data, start):
    pair.check_fit(joint, "joint", seed, ident, data, start)
    before, after = joint["contract"], meta["contract"]
    common = (
        "task",
        "mode",
        "variant",
        "objective",
        "runtime",
        "physics",
        "network",
        "parameters",
        "arms",
        "roster",
        "starting",
        "initial",
        "rate",
        "epochs",
        "batch",
        "control",
        "completed",
    )
    verify(
        all(meta[k] == joint[k] for k in common)
        and meta["rotation"] == after["rotation"] == MODE
        and meta["parameters"] == PARAMETERS
        and meta["arms"] == list(read.ARMS)
        and meta["control"] is False
        and meta["completed"] == UPDATES
        and meta["epochs"] == 4
        and meta["batch"] == 5,
        "B23 unchanged original M48 recipe",
    )
    fields = (
        "seed",
        "updates",
        "total_years",
        "coefficients",
        "years",
        "normalization_years",
        "epochs",
        "batch",
        "rate",
        "inputs",
        "catalog",
        "schedule",
    )
    verify(
        all(after[k] == before[k] for k in fields)
        and after["protocol"] == PLAN_SHA
        and after["joint_protocol"] == before["protocol"]
        and after["joint_control"] == before["control_report"]
        and after["original_schedule"] == before["schedule"]
        and after["total_years"] == 9840
        and after["updates"] == UPDATES
        and after["coefficients"] == [1, 1]
        and after["normalization_years"] == 6,
        "B23 fixed ordinary schedule and training budget",
    )
    proof = rotation_proof(meta)
    active = proof["rotated_sites"]
    verify(
        isinstance(active, list)
        and 30 <= len(active) == len(set(active)) <= 38
        and set(active) <= set(data.rows) - set(data.extended)
        and all(
            direction.digest_valid(proof[k])
            for k in (
                "selection",
                "teacher",
                "verification",
                "schedule",
                "original_schedule",
                "joint",
                "joint_protocol",
                "exposure",
            )
        ),
        "B23 admitted high-CO2 training roster and digests",
    )
    return proof


def check_teacher_roster(groups, records, proof, data):
    verify(
        len(groups["fit"]) == 38
        and len(groups["diagnostic"]) == 20
        and len(groups["long"]) == 8
        and len(groups["short"]) == 12
        and set(groups["fit"]).isdisjoint(groups["diagnostic"])
        and set(groups["fit"] + groups["diagnostic"]) == set(data.rows)
        and set(groups["long"] + groups["short"]) == set(groups["diagnostic"])
        and set(groups["long"]) == set(data.extended)
        and tuple(records) == tuple(groups["sites"]),
        "B23 original ordinary roster and CO2 partition",
    )
    admitted = [s for s in groups["fit"] if records[s]["status"] == "admitted"]
    verify(admitted == proof["rotated_sites"], "B23 actual fit-site enrichment order")


def sealed_teacher(root, proof, data, ident):
    groups, selected = teacher.selection(root, ident, data)
    folder = teacher.folder_of(root)
    record = read_json(folder / "run.json", proof["teacher"])
    verify(
        read_json(folder / "complete.json") == dict(run=proof["teacher"], sites=58)
        and record["protocol"] == PLAN_SHA
        and record["source"] == scripts(teacher.SOURCES)
        and record["physics"] == trace.replay.PHYSICS
        and record["runtime"] == ident
        and record["selection"] == proof["selection"] == selected == teacher.SELECTION
        and teacher.verification_seal(root, record, proof["teacher"]) == proof["verification"],
        "B23 sealed supplemental teacher and independent verification",
    )
    check_teacher_roster(groups, record["sites"], proof, data)
    return {k: groups[k] for k in ("fit", "diagnostic", "long", "short")}


def fit_evidence(root, meta, ck, seed, ident, data):
    from . import bridge_enrich_fit as fit

    folder = fit.location(root, "fit", seed)
    baseline = root / pair.BASE / "fit" / "joint" / str(seed)
    start = pair.original_start(root, seed)
    joint = read_json(baseline / "run.json", meta["contract"]["joint"])
    proof = check_fit(meta, joint, seed, ident, data, start)
    groups = sealed_teacher(root, proof, data, ident)
    joint_ck = trace.shared_assess.provenance(baseline, UPDATES, joint["roster"])
    verify(
        fit.BASE == BASE
        and fit.PLAN_SHA == PLAN_SHA
        and meta["source"] == scripts(fit.SOURCES)
        and joint["source"] == scripts(tuple(joint["source"]))
        and ck == trace.shared_assess.provenance(folder, UPDATES, meta["roster"])
        and ck["network"] == joint_ck["network"] == start["network"]
        and ck["step"] == joint_ck["step"] == UPDATES
        and joint_ck["report"] == proof["joint"],
        "B23 and same-seed B10 final checkpoint identity",
    )
    for path, record, entry in ((folder, meta, ck), (baseline, joint, joint_ck)):
        verify(
            sha(path / record["checkpoints"][str(UPDATES)]["file"]) == entry["weights"], "unchanged B23 and B10 weights"
        )
    return (
        dict(**ck, folder=folder.relative_to(root).as_posix(), start=start),
        dict(**joint_ck, folder=baseline.relative_to(root).as_posix(), start=start),
        proof,
        groups,
    )


def weights(args, ident, data):
    import jax

    from . import bridge_enrich_fit as fit

    meta, ck, p, norm = fit.load(args.root, args.seed)
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B23 original parameter count")
    return p, norm, *fit_evidence(args.root, meta, ck, args.seed, ident, data)


def sealed(folder, seed):
    marker = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", marker["run"])
    verify(
        seed in SEEDS
        and (record["mode"], record["seed"]) == (MODE, seed)
        and record["protocol"] == sha(PLAN) == PLAN_SHA
        and record["source"] == scripts(source_files())
        and record["physics"] == trace.replay.PHYSICS
        and record["environment"] == ENV
        and record["checkpoint"]["step"] == record["joint_checkpoint"]["step"] == UPDATES
        and record["checkpoint"]["start"]["report"]
        == record["joint_checkpoint"]["start"]["report"]
        == trace.REPORTS["extended", seed]
        and record["rotation"]["joint"] == record["joint_checkpoint"]["report"]
        and record["sites"] == list(record["receipts"])
        and len(set(record["sites"])) == marker["sites"] == 58
        and set(record["files"]) == set(TABLES)
        and not (folder / "failure.json").exists(),
        "B23 sealed ordinary signed cases",
    )
    successes, failures = (record["files"][k]["count"] for k in ("supply", "failures"))
    verify(
        marker
        == dict(run=marker["run"], sites=58, attempts=58 * len(read.ARMS), successes=successes, failures=failures)
        and successes + failures == marker["attempts"],
        "B23 sealed complete attempt denominator",
    )
    for name, item in record["files"].items():
        verify(sha(folder / (name + ".tsv")) == item["sha"], "unchanged B23 process TSV")
    return record, marker["run"]


def unchanged(root, record):
    for name in ("checkpoint", "joint_checkpoint"):
        ck = record[name]
        folder = root / ck["folder"]
        meta = read_json(folder / "run.json", ck["report"])
        verify(sha(folder / meta["checkpoints"][str(UPDATES)]["file"]) == ck["weights"], "unchanged B23 or B10 weights")
    proof = record["rotation"]
    selection = root / teacher.plan.BASE / "selection" / "run.json"
    reference = read_json(teacher.folder_of(root) / "run.json", proof["teacher"])
    verify(
        sha(selection) == proof["selection"]
        and teacher.verification_seal(root, reference, proof["teacher"]) == proof["verification"],
        "unchanged B23 selection, new teacher and verification",
    )


def run(args):
    cpu, wall = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.seed in SEEDS
        and sha(PLAN) == PLAN_SHA
        and sha(trace.PLAN) == trace.PLAN_SHA
        and args.output.resolve() == (root / BASE / "process" / str(args.seed)).resolve()
        and not args.output.exists(),
        "registered B23 ordinary process path",
    )
    data = trace.inputs(root, ident)
    data.cache_size = 1
    p, norm, ck, joint, proof, groups = weights(args, ident, data)
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    record = dict(
        **ids,
        protocol=PLAN_SHA,
        source=scripts(source_files()),
        runtime=ident,
        environment=ENV,
        mode=MODE,
        seed=args.seed,
        checkpoint=ck,
        joint_checkpoint=joint,
        rotation=proof,
        groups=groups,
        control=pair.b5.control_receipt(root, args.seed),
        selection=data.evidence,
        sites=sites,
        builds={},
        receipts={},
    )
    compiler = trace.signed_audit.Compiler(record["builds"])
    tables = {name: [] for name in TABLES}
    args.output.mkdir(parents=True, exist_ok=False)
    current = None
    try:
        for i, site in enumerate(sites, start=1):
            current = site
            target = args.output / site
            site_trace(data, site, compiler, p, norm, target)
            record["receipts"][site] = sha(target / "site.json")
            read.site_rows(site, data, {(MODE, args.seed): (args.output, record)}, tables)
            memory = process.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            verify(
                record["peak_mib"] < 3072 and process.cpu_affinity() == [args.cpu], "local B23 process resource bound"
            )
            write(args.output / "run.json", record)
            if i % 5 == 0 or i == len(sites):
                print(MODE, args.seed, i, round(record["cpu_s"], 2), flush=True)
        current = None
        verify(
            len(tables["supply"]) + len(tables["failures"]) == len(sites) * len(read.ARMS),
            "B23 complete prediction roster",
        )
        record["files"] = {k: read.save(args.output / (k + ".tsv"), rows) for k, rows in tables.items()}
        unchanged(root, record)
        verify(scripts(source_files()) == record["source"] and sha(PLAN) == PLAN_SHA, "B23 process source unchanged")
        memory = process.memory_info()
        record.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        write(args.output / "run.json", record)
        write(
            args.output / "complete.json",
            dict(
                run=sha(args.output / "run.json"),
                sites=len(sites),
                attempts=len(sites) * len(read.ARMS),
                successes=len(tables["supply"]),
                failures=len(tables["failures"]),
            ),
        )
        print("complete", sealed(args.output, args.seed)[1], flush=True)
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(
                current=current,
                reason=repr(exc),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                receipts=record["receipts"],
            ),
        )
        raise


if __name__ == "__main__":
    run(args)
