"""B18 ordinary five-arm six-year signed forecasts through the original M48 process path."""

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
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seed", choices=(43, 71), type=int, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_direction_plan as plan
from . import bridge_pair_process as pair
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE, PLAN, PLAN_SHA = plan.BASE, plan.PLAN, plan.PLAN_SHA
trace, read = pair.trace, pair.read
SEEDS, UPDATES, TABLES = pair.SEEDS, pair.UPDATES, pair.TABLES
MODE = "rotate"
PARAMETERS = 34512
PROOF_FIELDS = ("selection", "teacher", "rotated_sites", "schedule", "original_schedule", "joint")


def source_files():
    from . import bridge_direction_fit as fit

    return tuple(
        dict.fromkeys(
            (
                *pair.SOURCES,
                *fit.SOURCES,
                "bridge_direction_plan",
                "bridge_direction_reference",
                "bridge_direction_process",
            )
        )
    )


def rotation_proof(meta):
    return {name: meta["contract"][name] for name in PROOF_FIELDS}


def digest_valid(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def check_fit(meta, joint, seed, ident, data, start):
    pair.check_fit(joint, "joint", seed, ident, data, start)
    contract, old = meta["contract"], joint["contract"]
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
        and meta["rotation"] == contract["rotation"] == MODE
        and meta["parameters"] == PARAMETERS
        and meta["arms"] == list(read.ARMS)
        and meta["control"] is False
        and meta["completed"] == UPDATES
        and meta["epochs"] == 4
        and meta["batch"] == 5,
        "B18 unchanged M48 architecture and B10 joint continuation",
    )
    same = (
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
    )
    verify(
        all(contract[k] == old[k] for k in same)
        and contract["protocol"] == PLAN_SHA
        and contract["original_schedule"] == old["schedule"]
        and contract["total_years"] == 9840
        and contract["updates"] == UPDATES
        and contract["coefficients"] == [1, 1]
        and contract["normalization_years"] == 6,
        "B18 matched ordinary windows, schedule ancestry and training budget",
    )
    proof = rotation_proof(meta)
    rotated = proof["rotated_sites"]
    verify(
        isinstance(rotated, list)
        and len(rotated) == len(set(rotated)) <= 38
        and set(rotated) <= set(data.rows) - set(data.extended)
        and all(digest_valid(proof[k]) for k in PROOF_FIELDS if k != "rotated_sites"),
        "B18 authenticated rotation roster",
    )
    return proof


def check_rotation_roster(selection, teacher, proof, data, ident):
    """Use the original 38-site order, including unsuccessful slots in the rotation design."""
    verify(
        selection["protocol"] == teacher["protocol"] == PLAN_SHA
        and selection["runtime"] == teacher["runtime"] == ident
        and selection["selection"] == data.evidence
        and selection["roster"] == data.rows
        and teacher["selection"] == proof["selection"]
        and teacher["arms"] == list(plan.ARMS)
        and len(selection["new"]) == len(set(selection["new"])) == 46
        and selection["diagnostic"] == selection["new"][:8]
        and selection["fit"] == selection["new"][8:]
        and tuple(teacher["sites"]) == tuple(selection["new"]),
        "B18 direction selection and teacher identity",
    )
    admitted = [s for s in selection["fit"] if teacher["sites"][s]["status"] == "admitted"]
    verify(
        proof["rotated_sites"] == admitted and set(admitted).isdisjoint(data.extended),
        "B18 frozen admitted training directions",
    )


def sealed_rotation(root, proof, data, ident):
    selection_path, teacher_path = (root / BASE / name for name in ("selection", "teacher"))
    selection = read_json(selection_path / "run.json", proof["selection"])
    teacher = read_json(teacher_path / "run.json", proof["teacher"])
    verify(
        read_json(selection_path / "complete.json") == dict(run=proof["selection"], new=46, diagnostic=8, fit=38)
        and read_json(teacher_path / "complete.json") == dict(run=proof["teacher"], sites=46)
        and selection["physics"] == teacher["physics"] == trace.replay.PHYSICS,
        "B18 immutable direction inputs",
    )
    check_rotation_roster(selection, teacher, proof, data, ident)


def fit_evidence(root, meta, ck, seed, ident, data):
    from . import bridge_direction_fit as fit

    folder = root / BASE / "fit" / str(seed)
    joint_folder = root / pair.BASE / "fit" / "joint" / str(seed)
    start = pair.original_start(root, seed)
    joint = read_json(joint_folder / "run.json", meta["contract"]["joint"])
    proof = check_fit(meta, joint, seed, ident, data, start)
    sealed_rotation(root, proof, data, ident)
    joint_ck = trace.shared_assess.provenance(joint_folder, UPDATES, joint["roster"])
    verify(
        fit.BASE == BASE
        and meta["source"] == scripts(fit.SOURCES)
        and joint["source"] == scripts(tuple(joint["source"]))
        and ck == trace.shared_assess.provenance(folder, UPDATES, meta["roster"])
        and ck["network"] == joint_ck["network"] == start["network"]
        and joint_ck["report"] == proof["joint"],
        "B18 final rotation and matched B10 joint checkpoint",
    )
    for path, record, entry in ((folder, meta, ck), (joint_folder, joint, joint_ck)):
        verify(
            sha(path / record["checkpoints"][str(UPDATES)]["file"]) == entry["weights"], "B18 or B10 changed weights"
        )
    return (
        dict(**ck, folder=folder.relative_to(root).as_posix(), start=start),
        dict(**joint_ck, folder=joint_folder.relative_to(root).as_posix(), start=start),
        proof,
    )


def weights(args, ident, data):
    import jax

    from . import bridge_direction_fit as fit

    meta, ck, p, norm = fit.load(args.root, args.seed)
    verify(sum(v.size for v in jax.tree.leaves(p)) == PARAMETERS, "B18 ordinary M48 parameter count")
    return p, norm, *fit_evidence(args.root, meta, ck, args.seed, ident, data)


def site_trace(data, site, compiler, p, norm, output):
    if site != trace.REFERENCE:
        return trace.site_trace(data, site, compiler, p, norm, output)

    # B3 aborts a reference-site failure; B18 keeps every scheduled arm in
    # the denominator, while preserving the same signed reference control.
    from jax.experimental.checkify import JaxRuntimeError

    cpu, wall = process_time(), perf_counter()
    case = data.case(site)
    _, _, folder, row = data.paths[(site, 6)]
    base_errors, arms = {}, {}
    output.mkdir(exist_ok=False)
    for arm in read.ARMS:
        params = case.params * np.asarray(trace.shared_data.ARMS[arm])
        try:
            pred, terminal, checks = trace.autonomous(compiler, case, params, p, norm, True)
        except JaxRuntimeError as exc:
            arms[arm] = dict(status="failed", reason=str(exc))
            continue
        actual, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(params, actual)
        np.testing.assert_array_equal(pred["clock"], z["clock"])
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < 1e-8, "teacher carbon")
        digest = trace.archive(output / (arm + ".npz"), pred, terminal, z, arm, base_errors)
        arms[arm] = dict(status="ok", sha=digest, params=params.tolist(), **checks)
    result = dict(
        site=site,
        case=row["case"],
        reference=row["arms"],
        report=row["report"],
        arms=arms,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
    )
    write(output / "site.json", result)
    return result


def check_registration(args):
    verify(
        args.seed in SEEDS
        and sha(PLAN) == PLAN_SHA
        and sha(trace.PLAN) == trace.PLAN_SHA
        and args.output.resolve() == (args.root / BASE / "process" / str(args.seed)).resolve(),
        "registered B18 process output",
    )


def sealed(folder, seed):
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    verify(
        seed in SEEDS
        and (r["mode"], r["seed"]) == (MODE, seed)
        and r["protocol"] == sha(PLAN) == PLAN_SHA
        and r["source"] == scripts(source_files())
        and r["physics"] == trace.replay.PHYSICS
        and r["environment"] == ENV
        and r["checkpoint"]["step"] == r["joint_checkpoint"]["step"] == UPDATES
        and r["checkpoint"]["start"]["report"]
        == r["joint_checkpoint"]["start"]["report"]
        == trace.REPORTS["extended", seed]
        and r["rotation"]["joint"] == r["joint_checkpoint"]["report"]
        and r["sites"] == list(r["receipts"])
        and len(set(r["sites"])) == marker["sites"] == 58
        and set(r["files"]) == set(TABLES)
        and not (folder / "failure.json").exists(),
        "B18 signed forecast receipt",
    )
    successes, failures = (r["files"][k]["count"] for k in ("supply", "failures"))
    verify(
        marker
        == dict(run=marker["run"], sites=58, attempts=58 * len(read.ARMS), successes=successes, failures=failures)
        and successes + failures == marker["attempts"],
        "B18 complete attempt denominator",
    )
    for name, info in r["files"].items():
        verify(sha(folder / (name + ".tsv")) == info["sha"], "changed B18 process table")
    return r, marker["run"]


def unchanged(root, record):
    for name in ("checkpoint", "joint_checkpoint"):
        ck = record[name]
        folder = root / ck["folder"]
        meta = read_json(folder / "run.json", ck["report"])
        verify(sha(folder / meta["checkpoints"][str(UPDATES)]["file"]) == ck["weights"], "changed B18 or B10 weights")
    for name in ("selection", "teacher"):
        verify(sha(root / BASE / name / "run.json") == record["rotation"][name], "changed B18 direction input")


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    check_registration(args)
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    p, norm, ck, joint, proof = weights(args, ident, data)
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
        control=pair.b5.control_receipt(args.root, args.seed),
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
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
                peak_mib=memory.peak_wset / 2**20,
                peak_private_mib=memory.peak_pagefile / 2**20,
            )
            verify(record["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "local B18 process resource bound")
            write(args.output / "run.json", record)
            if i % 5 == 0 or i == len(sites):
                print(MODE, args.seed, i, round(record["cpu_s"], 2), flush=True)
        current = None
        verify(len(tables["supply"]) + len(tables["failures"]) == len(sites) * len(read.ARMS), "missing B18 forecasts")
        record["files"] = {k: read.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
        unchanged(args.root, record)
        verify(scripts(source_files()) == record["source"] and sha(PLAN) == PLAN_SHA, "B18 forecast source changed")
        memory = proc.memory_info()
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
    run(cli)
