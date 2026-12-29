"""Six independent G2→G3 chains in one bounded allocation, reusing the audited D13 scheduler."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

from . import canopy_data as data
from . import canopy_inputs
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import replicate_run as supervisor
from . import sapling_plan as plan
from . import sapling_training as training
from . import succession_plan as prior
from . import teacher50_store as store
from .delivery_capture import verify

CHECK = ((17, "intraday"), (43, "m96"))
SOURCES = (
    *supervisor.SCRIPTS,
    "sapling_plan",
    "sapling_step",
    "sapling_bench",
    "sapling_cycle",
    "sapling_training",
    "sapling_overnight",
)
MODULE = "research.monthly_coarse_graining.sapling_overnight"
CORE_COUNT = 6


def queues(check):
    return [
        [(s, arm, f"F{k}", mode) for k in ((2,) if check else (2, 3)) for mode in ("train", "eval")]
        for s, arm in (CHECK if check else training.PAIRS)
    ]


def slug(job):
    seed, arm, stage, mode = job
    return training.name(seed, arm, int(stage[1:])) + "-" + mode


def authority():
    return dict(
        git=os.environ["ORCHIDEE_BENCH_GIT"],
        physics=pool.PHYSICS,
        plan=training.CONTRACT,
        script=pool.digest(pool.HERE / "overnight-cpu.sh"),
        method=pool.source(*SOURCES, *runtime.METHOD),
        history=plan.d13.HISTORY,
        shards=prior.d11.SHARDS,
        dataset=prior.history()["dataset"],
        split=data.plan.SPLIT_SHA,
    )


def establish(a):
    host = socket.gethostname().split(".")[0]
    a.job = os.getenv("SLURM_JOB_ID")
    a.check = a.action == "check"
    a.resume = a.action == "resume"
    verify(re.fullmatch("check-[0-9]{2}", a.trial), "pilot id")
    if a.check:
        verify(re.fullmatch("ibtest0[1-4]", host) and not a.job and len(a.cpus) == 2, "free test host")
    else:
        e = os.environ
        verify(
            a.job.isdigit()
            and e["SLURM_JOB_PARTITION"] == "cnall"
            and e["SLURM_STEP_ID"].isdigit()
            and e["SLURM_JOB_NUM_NODES"] == e["SLURM_NTASKS"] == "1"
            and int(e["SLURM_CPUS_PER_TASK"]) == CORE_COUNT
            and not a.cpus
            and not host.startswith(("cln", "ibcln", "ibtest", "gln")),
            "one authorized shared allocation",
        )
    a.output = plan.OUT / (a.trial if a.check else "cpu-01")
    verify(a.output.resolve() == a.output and pool.HERE.parents[1] == plan.WP == Path.cwd(), "checkout")
    a.root, a.home = prior.ROOT, prior.HOME
    for p in (a.root, a.home, plan.TP, plan.OUT, prior.OLD, plan.d13.OUT / "seeds-01"):
        verify(p.is_dir() and p.resolve() == p, "source path")
    data.checked(pool.HERE / "SAPLING_OVERNIGHT.md", training.CONTRACT)
    data.checked(pool.HERE / "SAPLING_PROTOCOL.md", plan.PROTOCOL)
    a.index = canopy_inputs.catalogue(a.home, prior.d11.SHARDS)
    plan.d13.history()


def gate(a):
    proof = {}
    parents = {}
    home = plan.OUT / a.trial
    for seed, arm in CHECK:
        path = home / training.name(seed, arm, 2)
        fit, token = store.sealed(path / "fit/release")
        ev, result = store.sealed(path / "eval/release")
        parents.update(fit["runtime"]["parents"])
        verify(
            fit["pilot"]
            and fit["config"]["order"] == training.schedule(2, True, seed)["order"]
            and fit["updates"] == 1
            and fit["adam"] == fit["config"]["initial"] + 1
            and fit["runtime"]["launch"] == ev["runtime"]["launch"] == authority()
            and ev["binding"]["endpoint"] == token
            and ev["binding"]["moments"] == fit["moments"]
            and ev["binding"]["weights"] == fit["weights"]
            and set(ev["sites"]) == {data.FIRST_DEV}
            and ev["success"] == dict(strict=1, signed=1),
            "pilot fit or forecast",
        )
        first = path / "fit/batch-001.json"
        row = json.loads(data.checked(first, fit["last"]).read_bytes())
        verify(
            row["records"][0]["clock"] == 876000
            and row["step"] == fit["adam"]
            and row["records"][0]["grad_norm"] > 0
            and row["records"][0]["step_norm"] > 0
            and row["proof"][-1]["parameter_effect"]["norm"] > 0,
            "physical, clock and gradient gates",
        )
        training.receipt.state_path(path / "fit", row)
        for k, h in ev["tables"].items():
            data.checked(path / "eval/release" / (k + ".tsv"), h)
        proof[path.name] = dict(fit=token, score=result)
    verify(set(parents) == {f"s{s}-{arm}" for s, arm in training.PAIRS}, "missing parent")
    return dict(identity=authority(), checked=proof, parents=parents)


def validate(a):
    path = plan.OUT / a.trial / "ready.json"
    digest = pool.digest(path)
    orig = json.loads(path.read_bytes())
    verify(orig == gate(a) and digest == os.environ["SAPLING_READY"], "changed pilot")
    return digest, orig


def worker(a):
    verify(os.sched_getaffinity(0) == {a.cpu}, "affinity")
    a.init, a.arm, stage, a.mode = a.ticket.split(":")
    a.init = int(a.init)
    a.number = int(stage[1:])
    verify((a.init, a.arm, stage, a.mode) in sum(queues(a.check), []), "experiment")
    a.cpus = [a.cpu]
    a.platform = "cpu"
    proc, device, catalog, info = runtime.start(a, *SOURCES)
    verify(
        info["dataset"] == a.index["dataset"]
        and info["jax"] == info["jaxlib"] == "0.10.1"
        and info["version"] == "3.11.15"
        and info["optax"] == "0.2.8"
        and info["numpy"] == "2.2.6",
        "environment",
    )
    a.reader = prior.Reader(a.home, a.index, catalog)
    info.update(launch=authority(), job=a.job, host=socket.gethostname(), node_cpu=a.cpu)
    if not a.check:
        pin, ready = validate(a)
        info["checked"] = pin
        from .joint_common import fingerprint

        p, opt, parent = training.origin(a.init, a.arm)
        visit = ready["parents"][f"s{a.init}-{a.arm}"]
        verify(
            parent == visit["pin"] and fingerprint(p) == visit["weights"] and fingerprint(opt) == visit["moments"],
            "parent changed",
        )
        del p, opt
    if a.mode == "train":
        training.train(a, info, catalog)
    else:
        training.evaluate(a, info, catalog)


def coordinate(a):
    cpus = supervisor.choose(os.sched_getaffinity(0), a.cpus, 2 if a.check else CORE_COUNT, prior.d11.physical)
    tasks = queues(a.check)
    for key, row in a.index["shards"].items():
        verify((a.home / (key + ".zip")).stat().st_size == row["size"], "missing shard")
    this = authority()
    if not a.check:
        validate(a)
    run = time.time_ns()
    print("plan", a.action, runtime.utc(), a.job, cpus, tasks, flush=True)
    root = a.output
    if a.resume:
        old = json.loads((root / "start.json").read_bytes())
        verify(old["identity"] == this and old["job"] != a.job, "incorrect resume")
    else:
        root.mkdir()
        with (root / "start.json").open("xb") as f:
            f.write(data.encoded(dict(identity=this, job=a.job, start=runtime.utc(), cpus=cpus, tasks=tasks)))

    def launch(job, cpu):
        dst = root / f"{slug(job)}-{run}.log"
        cmd = [
            "taskset",
            "-c",
            str(cpu),
            os.environ["SAPLING_PY"],
            "-B",
            "-u",
            "-m",
            MODULE,
            a.action,
            a.trial,
            "--ticket",
            ":".join(map(str, job)),
            "--cpu",
            str(cpu),
        ]
        if a.check:
            cmd.extend(["--cpus", *map(str, cpus)])
        print("launch", runtime.utc(), dst, cmd, flush=True)
        with dst.open("xb") as f:
            return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)

    status, events = supervisor.dispatch(queues(a.check), cpus, launch, test=a.check)
    # D13's scheduler keeps F2/F3 identifiers for upstream station ordering. Public output uses G2/G3.
    keys = {supervisor.identifier(j): slug(j) for j in sum(tasks, [])}
    public = {keys[k]: v for k, v in status.items()}
    with (root / f"outcome-{run}.json").open("xb") as f:
        f.write(
            data.encoded(dict(identity=this, job=a.job, status=public, events=events, keys=keys, finish=runtime.utc()))
        )
    verify(keys.keys() == status.keys() and all(v == 0 for v in status.values()), "incomplete child processes")
    if a.check:
        path = root / "ready.json"
        with path.open("xb") as f:
            f.write(data.encoded(gate(a)))
        verify(json.loads(path.read_bytes()) == gate(a), "gate readback")
        print("pilot ready", pool.digest(path), flush=True)
    print("joined", public, runtime.utc(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check", "run", "resume"])
    cli.add_argument("trial")
    cli.add_argument("--ticket")
    cli.add_argument("--cpu", type=int)
    cli.add_argument("--cpus", nargs="*", type=int, default=[])
    args = cli.parse_args()
    establish(args)
    (worker if args.ticket else coordinate)(args)
