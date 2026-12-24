"""Prepare, inspect and dispatch a fixed one-process-per-fit Slurm array.

The submit command is a preview. This module does not call sbatch.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from .delivery_capture import verify
from .growth_port_format import FORMAT, digest, manifest, read_json, write_json

ROOT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime"
SCRIPT = "research/monthly_coarse_graining/growth_node.sh"
PARTITIONS = ("cnall", "cnmix", "gnall")


def label(value):
    verify(re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", value), "unsafe archive or task name")
    return value


def check(plan):
    verify(plan["format"] == FORMAT and re.fullmatch("[0-9a-f]{40}", plan["commit"]), "checkout ID")
    verify(plan["partition"] in PARTITIONS, "partition")
    for key in ("name", "tag", "bundle"):
        label(plan[key])
    label(plan.get("input_tag", plan["tag"]))
    tasks = plan["tasks"]
    verify(1 <= plan["parallel"] <= len(tasks) <= 1001, "invalid array concurrency")
    verify(1 <= plan["threads"] <= 56 and plan["minutes"] > 0, "CPU count or time")
    verify(len({label(t["name"]) for t in tasks}) == len(tasks), "duplicate output")
    for job in tasks:
        label(job["stem"])
        verify(re.fullmatch("[0-9a-f]{64}", job["sha256"]) and 1 <= job["steps"] <= 702, "job pin or length")
    return plan


def task(inputs, spec, bundle):
    name, stem = map(label, spec.split("="))
    path = inputs / (stem + ".json")
    job = read_json(path)
    teacher, _ = manifest(inputs / bundle, "teacher", job["bundle"])
    model, _ = manifest(inputs / stem, "model", job["model"])
    n = len(job["steps"])
    verify(
        job["format"] == FORMAT and job["steps"] == teacher["steps"][:n]
        and (model["release"], model["prepare"]) == (teacher["release"], teacher["prepare"]),
        "different training schedules or datasets",
    )
    return dict(name=name, stem=stem, sha256=digest(path), steps=n)


def plan_for(args):
    items = [task(args.inputs, spec, label(args.bundle)) for spec in args.task]
    plan = dict(
        format=FORMAT, tasks=items,
        **{k: getattr(args, k) for k in ("tag", "name", "commit", "partition", "threads", "minutes", "parallel", "bundle")},
    )
    if args.input_tag is not None:
        plan["input_tag"] = args.input_tag
    return check(plan)


def selection(plan, indices=None):
    n = len(plan["tasks"])
    selected = list(range(n)) if indices is None else indices
    verify(selected and all(0 <= i < n for i in selected) and len(set(selected)) == len(selected), "invalid task subset")
    return selected


def preview(plan, pin, indices=None):
    check(plan)
    verify(re.fullmatch("[0-9a-f]{64}", pin), "plan digest")
    selected = selection(plan, indices)
    array = f"0-{len(selected) - 1}" if indices is None and len(selected) > 1 else ",".join(map(str, selected))
    parallel = min(plan["parallel"], len(selected))
    tag, name, partition, threads = (plan[k] for k in ("tag", "name", "partition", "threads"))
    gpu = partition == "gnall"
    transfer = f"{ROOT}/transfer/{tag}"
    script = f"{ROOT}/worktrees/{tag}/{SCRIPT}"
    cmd = [
        "sbatch", "--job-name=growth", f"--partition={partition}", "--nodes=1", "--ntasks=1",
        f"--cpus-per-task={threads}", f"--array={array}%{parallel}", f"--time={plan['minutes']}",
        "--no-requeue", "--signal=B:USR1@180", f"--output={name}-%A_%a.out", f"--error={name}-%A_%a.err",
    ]
    if gpu:
        cmd += ["--gres=gpu:1"]
    cmd.extend([script, tag, name, pin, "gpu" if gpu else "cpu", "batch"])
    hours = Decimal(plan["minutes"] * len(selected)) / 60
    cpu_cost = hours * threads * Decimal("0.05")
    gpu_cost = hours * int(gpu) * Decimal("2.20")
    return dict(
        working_directory=transfer, command=shlex.join(cmd), tasks=selected, concurrent=parallel,
        cpu_hours=float(hours * threads), gpu_hours=float(hours * int(gpu)),
        upper_cny=str((cpu_cost + gpu_cost).quantize(Decimal("0.01"), rounding=ROUND_CEILING)),
        note="Preview only. Confirm CPU + GPU billing and any Slurm SMT rounding before authorization.",
    )


def summary(plan, pin, output):
    """Read small atomically published counters. A running record can be stale after a hard kill."""
    check(plan)
    rows = []
    for i, item in enumerate(plan["tasks"]):
        folder = output / plan["name"] / item["name"]
        row = dict(index=i, task=item["name"], target=item["steps"], status="pending", checkpoint=0)
        path = folder / "status.json"
        if path.is_file():
            r = read_json(path)
            verify(
                (r["plan"], r["commit"], r["job"], r["task_index"], r["target"])
                == (pin, plan["commit"], item["sha256"], str(i), item["steps"]),
                "status does not match this plan",
            )
            verify(0 <= r["checkpoint"] <= r["completed"] <= r["target"], "inconsistent step counters")
            if r["status"] == "complete":
                verify(r["checkpoint"] == r["target"], "premature completion")
            if r["checkpoint"]:
                last = folder / "steps" / ("step-%05d" % r["checkpoint"]) / "checkpoint.json"
                stamp = read_json(last)
                verify((stamp["completed"], stamp["binding"]) == (r["checkpoint"], r["binding"]), "checkpoint identity")
                row["checkpoint_sha256"] = digest(last)
            for key in (
                "model", "status", "slurm_job", "completed", "resumed", "checkpoint", "loss", "devices",
                "threads", "wall_s", "cpu_s", "peak_mib", "started_utc", "updated_utc", "error",
            ):
                if key in r:
                    row[key] = r[key]
        rows.append(row)
    return dict(
        plan=pin, tasks=rows, complete=sum(r["status"] == "complete" for r in rows),
        durable_updates=sum(r["checkpoint"] for r in rows), total_updates=sum(r["target"] for r in rows),
    )


def validate_dispatch(plan, index, backend, job, limit, env):
    check(plan)
    selection(plan, [index])
    item = plan["tasks"][index]
    verify(backend == ("gpu" if plan["partition"] == "gnall" else "cpu"), "backend")
    verify(digest(job) == item["sha256"] and len(read_json(job)["steps"]) == item["steps"], "changed job")
    if env.get("SLURM_JOB_ID"):
        verify(
            limit is None and env["SLURM_JOB_PARTITION"] == plan["partition"]
            and int(env["SLURM_ARRAY_TASK_ID"]) == index
            and int(env["SLURM_CPUS_PER_TASK"]) == plan["threads"]
            and int(env["SLURM_JOB_NUM_NODES"]) == int(env["SLURM_NTASKS"]) == 1,
            "unexpected Slurm allocation",
        )
    else:
        verify(item["steps"] <= 4 and plan["threads"] <= 4, "test node is restricted to small probes")
    return item


def dispatch(plan, pin, args):
    verify(plan["tag"] == args.tag and plan["name"] == args.plan.stem, "deployment name")
    paths = Path(ROOT)
    checkout = paths / "worktrees" / args.tag
    inputs = paths / "transfer" / plan.get("input_tag", args.tag) / "inputs"
    verify(
        Path.cwd() == checkout
        and subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == plan["commit"],
        "deployed checkout differs",
    )
    selection(plan, [args.index])
    task_row = plan["tasks"][args.index]
    job = inputs / (task_row["stem"] + ".json")
    item = validate_dispatch(plan, args.index, args.backend, job, args.limit, os.environ)
    output = paths / "outputs" / "research" / args.tag / plan["name"] / item["name"]
    bundle = inputs / plan["bundle"]
    model = inputs / item["stem"]
    for path in (job, output, bundle, model):
        verify(path.resolve() == path, f"unexpected link {path}")
    os.environ.update(GROWTH_COMMIT=plan["commit"], GROWTH_PLAN_SHA256=pin, GROWTH_TASK_ID=str(args.index))
    from .growth_port_run import main

    main(argparse.Namespace(
        job=job, model=model, bundle=bundle, output=output, backend=args.backend, cpu=None,
        threads=plan["threads"], max_updates=args.limit, checkpoint_every=24, max_host_mib=16384, cache=None,
    ))
    if read_json(output / "status.json")["status"] != "complete" and args.limit is None:
        raise SystemExit(75)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    create = commands.add_parser("create")
    for name in ("tag", "name", "commit", "bundle"):
        create.add_argument("--" + name, required=True)
    create.add_argument("--task", required=True, action="append", metavar="RUN=MODEL_STEM")
    create.add_argument("--input-tag", help="reuse inputs from an existing versioned transfer directory")
    create.add_argument("--inputs", type=Path, required=True)
    create.add_argument("--folder", type=Path, required=True)
    create.add_argument("--partition", choices=PARTITIONS, required=True)
    for name in ("threads", "minutes", "parallel"):
        create.add_argument("--" + name, type=int, required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--plan", type=Path, required=True)
    common.add_argument("--sha256", required=True)
    review = commands.add_parser("preview", parents=[common])
    review.add_argument("--index", type=int, action="append")
    status = commands.add_parser("status", parents=[common])
    status.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("dispatch", parents=[common])
    run.add_argument("--index", type=int, required=True)
    run.add_argument("--tag", required=True)
    run.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    run.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "create":
        plan = plan_for(args)
        args.folder.mkdir(parents=True, exist_ok=True)
        path = args.folder / (plan["name"] + ".json")
        verify(not path.exists(), "use a new immutable plan name")
        write_json(path, plan)
        result = dict(plan=str(path), sha256=digest(path))
    else:
        pin = digest(args.plan)
        verify(pin == args.sha256, "plan changed")
        plan = check(read_json(args.plan))
        if args.action == "dispatch":
            return dispatch(plan, pin, args)
        if args.action == "preview":
            result = preview(plan, pin, args.index)
        else:
            result = summary(plan, pin, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli()
