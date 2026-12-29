"""D13 one physical core per stream, independent lanes, ordered and recoverable stages."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

from . import canopy_data as data
from . import forge_pool as pool
from . import forge_runtime as runtime
from . import replicate_inputs as extra
from . import replicate_plan as plan
from . import succession_run as old
from .delivery_capture import verify

SCRIPTS = (
    *old.SCRIPTS,
    "succession_restore",
    "replicate_run",
    "replicate_plan",
    "replicate_inputs",
    "replicate_train",
    "replicate_eval",
)
CORES = {"check": 2, "extend": 2, "seeds": 4, "resume": 4}


def choose(available, requested, size, identity):
    selected = {}
    for c in requested or sorted(available):
        verify(c in available, "outside affinity")
        selected.setdefault(identity(c), c)
        if len(selected) == size:
            break
    verify(len(selected) == size, "need separate cores")
    return list(selected.values())


def validate(a):
    host = socket.gethostname().split(".")[0]
    a.job = os.getenv("SLURM_JOB_ID")
    a.task = "check" if a.group == "check" else "full"
    a.resume = a.group == "resume"
    if a.task == "check":
        verify(re.fullmatch("ibtest0[1-4]", host) and not a.job and len(a.cpus) == 2, "test only")
    else:
        env = os.environ
        verify(
            env["SLURM_JOB_PARTITION"] == "cnall"
            and int(env["SLURM_CPUS_PER_TASK"]) == CORES[a.group]
            and env["SLURM_NTASKS"] == env["SLURM_JOB_NUM_NODES"] == "1"
            and a.job.isdigit()
            and env["SLURM_STEP_ID"].isdigit()
            and not a.cpus
            and not host.startswith(("cln", "ibcln", "ibtest", "gln")),
            "registered Slurm step only",
        )
    verify(re.fullmatch(r"check-[0-9]{2}", a.trial), "preflight")
    verify(Path.cwd() == plan.prior.RT / "worktrees" / plan.TAG and pool.HERE.parents[1] == Path.cwd(), "checkout")
    a.home, a.root = plan.prior.HOME, plan.prior.ROOT
    a.check = plan.OUT / a.trial
    for p in (a.home, a.root, plan.TP, plan.OUT, plan.D12):
        verify(p.resolve() == p and p.is_dir(), "runtime " + str(p))
    plan.history()
    a.index = plan.prior.inputs.catalogue(a.home, plan.prior.d11.SHARDS)
    if a.resume:
        a.lanes = (plan.TP / "resume.txt").read_text().split()
        verify(a.lanes and len(set(a.lanes)) == len(a.lanes) and set(a.lanes) <= set(plan.LANES), "resume lanes")
    else:
        a.lanes = [a.group]


def identity(a):
    return dict(
        commit=os.environ["ORCHIDEE_BENCH_GIT"],
        protocol=plan.PLAN,
        manifest=plan.HISTORY,
        script=pool.digest(pool.HERE / "replicate.sh"),
        code=pool.source(*SCRIPTS, *runtime.METHOD),
        controls=plan.prior.d11.CONTROLS,
        shards=plan.prior.d11.SHARDS,
        prescribed=plan.EXTRA,
        trial=a.trial,
    )


def folder(a, lane):
    path = a.check if lane == "check" else plan.OUT / (lane + "-01")
    verify(path.resolve() == path, "alias")
    return path


def queues(lanes):
    streams = []
    for lane in lanes:
        if lane == "check":
            for arm in pool.ARMS:
                streams.append(
                    [
                        (17, arm, "P", "train"),
                        (17, arm, "P", "restore"),
                        (43, arm, "F4", "train"),
                        (43, arm, "F4", "restore"),
                        (43, arm, "F3", "eval"),
                    ]
                )
        else:
            for init in plan.LANES[lane]:
                for arm in pool.ARMS:
                    streams.append(
                        [
                            (init, arm, k, mode)
                            for k in plan.STEPS[lane]
                            for mode in (("train",) if k == "P" else ("train", "eval"))
                        ]
                    )
    return streams


def identifier(job):
    return plan.name(*job[:3]) + "-" + job[3]


def checks(a):
    pins, trunks = {}, []
    for arm in pool.ARMS:
        for init, key in ((17, "P"), (43, "F4")):
            name = plan.name(init, arm, key)
            base = a.check / name / "fit"
            pause = name + "/fit/pause"
            c = plan.schedule(key)
            for part in ("pause", "resumed"):
                sub = name + "/fit/" + part
                path = a.check / sub
                pin = json.loads((path / "complete.json").read_bytes())["report"]
                r = data.sealed(path, pin)
                verify(
                    r["runtime"]["launch"] == identity(a)
                    and r["cursor"]["next_batch"] == 2
                    and r["cursor"]["next_sites"] == c["order"][1]
                    and r["cursor"]["seen"] == c["order"][0],
                    "preflight cursor",
                )
                if part == "pause":
                    row = json.loads((base / "batch-001.json").read_bytes())
                    verify(
                        r["pilot"]
                        and r["config"]["experiment"] == key
                        and r["config"]["init"] == init
                        and r["summary"]["batches"] == 1
                        and r["adam"] == r["cursor"]["adam"]
                        and r["adam"] == r["config"]["initial"] + (50 if key == "P" else 1)
                        and r["weights"] == r["cursor"]["weights"]
                        and r["moments"] == r["cursor"]["optimizer"]
                        and all(x["updated"] and x["grad_norm"] > 0 and x["step_norm"] > 0 for x in row["records"])
                        and row["records"][-1]["end"] == 18250,
                        "first batch not complete",
                    )
                    if key == "P":
                        trunks.append(r["trunks"])
                        verify(
                            r["config"]["parent"] == r["trunks"]["17"]
                            and len(set(r["trunks"].values())) == 2
                            and r["also_checked"]["17"] == r["config"]["start_weights"]
                            and set(row["controls"]) == set(c["order"][0]),
                            "initialization or P validation",
                        )
                    else:
                        verify(row["records"][0]["clock"] == 876000, "clock")
                else:
                    tail = str(len(c["order"]))
                    verify(
                        r["parent"] == pins[pause]
                        and r["trials"]["2"]["sites"] == c["order"][1]
                        and r["trials"][tail]["sites"] == c["order"][-1]
                        and r["trials"]["2"]["event"]["end"] == (365 if key == "P" else 730)
                        and r["trials"][tail]["event"]["end"] == (365 if key == "P" else 18250)
                        and all(x["event"]["updated"] for x in r["trials"].values()),
                        "next and tail",
                    )
                pins[sub] = pin
        sub = plan.name(43, arm, "F3") + "/eval/release"
        path = a.check / sub
        pins[sub] = json.loads((path / "complete.json").read_bytes())["report"]
        r = data.sealed(path, pins[sub])
        verify(
            r["runtime"]["launch"] == identity(a)
            and r["success"] == dict(strict=1, signed=1)
            and set(r["checks"]) == {"strict", "signed"}
            and r["binding"]["endpoint"] == plan.history()["packages"][arm + "-F3"]["fit"],
            "F3 control",
        )
        for k, pin in r["tables"].items():
            data.checked(path / (k + ".tsv"), pin)
    verify(trunks[0] == trunks[1], "initial weights mismatch")
    return dict(identity=identity(a), passed=pins, common=trunks[0])


def confirmation(a):
    path = a.check / "ready.json"
    verify(json.loads(path.read_bytes()) == checks(a), "preflight drift")
    return pool.digest(path)


def worker(a):
    from . import replicate_eval as ev
    from . import replicate_train as training

    verify(os.sched_getaffinity(0) == {a.cpu}, "physical affinity")
    verify((a.init, a.arm, a.experiment, a.mode) in sum(queues(a.lanes), []), "scope")
    a.output = folder(a, "check" if a.task == "check" else plan.lane(a.init))
    a.cpus = [a.cpu]
    a.platform = "cpu"
    proc, device, catalog, info = runtime.start(a, *SCRIPTS)
    verify(
        info["dataset"] == a.index["dataset"]
        and info["jax"] == info["jaxlib"] == "0.10.1"
        and info["optax"] == "0.2.8"
        and info["version"] == "3.11.15"
        and info["numpy"] == "2.2.6",
        "environment",
    )
    if a.experiment == "P":
        a.reader = extra.Reader(a.home, a.index, catalog, plan.TP / extra.SUPPLEMENT, plan.EXTRA)
    else:
        a.reader = plan.prior.Reader(a.home, a.index, catalog)
    info.update(
        node=socket.gethostname(),
        job=a.job,
        invocation=a.mode,
        launch=identity(a),
        rehearsal=None if a.task == "check" else confirmation(a),
    )
    if a.mode == "eval":
        ev.forecast(a, proc, device, catalog, info)
    else:
        training.train(a, proc, device, catalog, info)


def dispatch(streams, cpus, launch, test=False, available=old.available_gib, pause=time.sleep):
    """Never wait on another architecture's result. Always reap children, including the last."""
    live, status, events = {}, {}, []
    queues_left = list(streams)
    pending = {cpu: [] for cpu in cpus}
    stalled = None
    while live or queues_left or any(pending.values()):
        for cpu, (task, proc) in list(live.items()):
            if proc.poll() is None:
                continue
            name = identifier(task)
            status[name] = proc.wait()
            events.append(dict(task=name, cpu=cpu, finished=runtime.utc(), status=status[name]))
            print("exit", name, status[name], runtime.utc(), flush=True)
            del live[cpu]
            if status[name] and (test or task[3] == "train"):
                status.update({identifier(item): "blocked" for item in pending[cpu]})
                pending[cpu] = []
        for cpu in cpus:
            if cpu in live:
                continue
            if not pending[cpu] and queues_left:
                pending[cpu] = queues_left.pop(0)
            if not pending[cpu]:
                continue
            free = available()
            needed = sum(9 if job[2] == "P" else 6 for job, _ in live.values())
            if free < 8 + needed + (9 if pending[cpu][0][2] == "P" else 6):
                continue
            job = pending[cpu].pop(0)
            name = identifier(job)
            events.append(dict(task=name, cpu=cpu, started=runtime.utc(), free_gib=free))
            try:
                live[cpu] = (job, launch(job, cpu))
            except OSError as error:
                print("launch error", name, error, flush=True)
                status[name] = "launch-error"
                status.update({identifier(item): "blocked" for item in pending[cpu]})
                pending[cpu] = []
        if live:
            stalled = None
        elif any(pending.values()) or queues_left:
            stalled = stalled or time.monotonic()
            if time.monotonic() - stalled > 300:
                for jobs in [*pending.values(), *queues_left]:
                    status.update({identifier(job): "memory" for job in jobs})
                break
        if live or any(pending.values()) or queues_left:
            pause(2)
    return status, events


def supervise(a):
    cpus = choose(os.sched_getaffinity(0), a.cpus, CORES[a.group], plan.prior.d11.physical)
    print("streams", a.group, [(c, plan.prior.d11.physical(c)) for c in cpus], queues(a.lanes), flush=True)
    data.checked(plan.prior.d11.TRANSFER / "tool/controls.tar", plan.prior.d11.CONTROLS)
    data.checked(plan.TP / extra.SUPPLEMENT, plan.EXTRA)
    for arm in pool.ARMS:
        plan.parent_files(arm)
    for k, row in a.index["shards"].items():
        verify((a.home / (k + ".zip")).stat().st_size == row["size"], "missing shard " + k)
    if a.task == "full":
        verify(confirmation(a) == os.environ["REPLICATE_READY"], "wrong preflight")
    run = str(time.time_ns())
    for lane in a.lanes:
        path = folder(a, lane)
        if a.resume:
            origin = json.loads((path / "start.json").read_bytes())
            verify(origin["identity"] == identity(a) and origin["lane"] == lane and origin["job"] != a.job, "resume")
        else:
            path.mkdir()
            with (path / "start.json").open("xb") as f:
                f.write(data.encoded(dict(identity=identity(a), lane=lane, job=a.job, started=runtime.utc())))

    def launch(job, cpu):
        seed, arm, key, mode = job
        path = folder(a, "check" if a.task == "check" else plan.lane(seed)) / f"{identifier(job)}-{run}.log"
        cmd = [
            "taskset",
            "-c",
            str(cpu),
            os.environ["REPLICATE_PY"],
            "-B",
            "-u",
            "-m",
            "research.monthly_coarse_graining.replicate_run",
            a.group,
            a.trial,
            "--mode",
            mode,
            "--arm",
            arm,
            "--init",
            str(seed),
            "--experiment",
            key,
            "--cpu",
            str(cpu),
        ]
        if a.task == "check":
            cmd.extend(("--cpus", *map(str, cpus)))
        print("launch", runtime.utc(), path, cmd, flush=True)
        with path.open("xb") as stream:
            return subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)

    status, events = dispatch(queues(a.lanes), cpus, launch, test=a.task == "check")
    verify(set(status) == {identifier(t) for t in sum(queues(a.lanes), [])}, "lost worker")
    for lane in a.lanes:
        with (folder(a, lane) / f"outcome-{run}.json").open("xb") as stream:
            stream.write(
                data.encoded(
                    dict(
                        identity=identity(a),
                        job=a.job,
                        cpus=cpus,
                        node=socket.gethostname(),
                        events=events,
                        status=status,
                        finished=runtime.utc(),
                    )
                )
            )
    print("outcome", status, flush=True)
    verify(not any(status.values()), "incomplete operation, keep committed receipts")
    if a.task == "check":
        with (a.check / "ready.json").open("xb") as f:
            f.write(data.encoded(checks(a)))
        print("rehearsal.checked", confirmation(a), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=CORES)
    p.add_argument("trial")
    p.add_argument("--mode", choices=("train", "restore", "eval"))
    p.add_argument("--init", choices=(*plan.SEEDS, pool.INIT), type=int)
    p.add_argument("--experiment", choices=plan.PARENT)
    p.add_argument("--cpus", type=int, nargs=2, default=[])
    p.add_argument("--arm", choices=pool.ARMS)
    p.add_argument("--cpu", type=int)
    args = p.parse_args()
    validate(args)
    (worker if args.mode else supervise)(args)
