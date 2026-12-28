"""D12. Two continuations and the independent controls share a single bounded Slurm step."""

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
from . import succession_plan as plan
from .delivery_capture import verify

SCRIPTS = (
    *plan.d11.SCRIPTS,
    "succession_run",
    "succession_plan",
    "succession_train",
    "succession_eval",
    "succession_score",
)


def choose(available, requested, identity):
    selected = {}
    n = 2 if requested else 3
    for cpu in requested or sorted(available):
        verify(cpu in available, "outside allocated cpuset")
        selected.setdefault(identity(cpu), cpu)
        if len(selected) == n:
            break
    verify(len(selected) == n, "not enough separate physical cores")
    return list(selected.values())


def validate(a):
    host = socket.gethostname().split(".")[0]
    test = a.task == "check"
    a.job = os.getenv("SLURM_JOB_ID")
    if test:
        verify(re.fullmatch("ibtest0[1-4]", host) and not a.job and len(a.cpus) == 2 and not a.resume, "test only")
    else:
        env = os.environ
        verify(
            env["SLURM_JOB_PARTITION"] == "cnall"
            and env["SLURM_CPUS_PER_TASK"] == "3"
            and env["SLURM_NTASKS"] == env["SLURM_JOB_NUM_NODES"] == "1"
            and a.job.isdigit()
            and env["SLURM_STEP_ID"].isdigit()
            and not a.cpus
            and not host.startswith(("cln", "ibcln", "ibtest", "gln")),
            "one paid Slurm step only",
        )
    verify(re.fullmatch(r"check-[0-9]{2}", a.trial), "rehearsal name")
    verify(Path.cwd() == plan.RT / "worktrees" / plan.TAG and pool.HERE.parents[1] == Path.cwd(), "execution checkout")
    for path in (plan.ROOT, plan.TP, plan.OUT, plan.HOME, plan.OLD, plan.TP / "fit"):
        verify(path.resolve() == path and path.is_dir(), "runtime layout " + str(path))
    plan.history()
    a.home, a.root = plan.HOME, plan.ROOT
    a.index = plan.inputs.catalogue(a.home, plan.d11.SHARDS)
    a.check = plan.OUT / a.trial
    a.output = a.check if test else plan.OUT / "run-01"
    verify(a.output.resolve() == a.output and a.check.resolve() == a.check, "alias")
    return test


def identity(a):
    return dict(
        commit=os.environ["ORCHIDEE_BENCH_GIT"],
        protocol=plan.PLAN,
        manifest=plan.PREVIOUS,
        script=pool.digest(pool.HERE / "succession.sh"),
        code=pool.source(*SCRIPTS, *runtime.METHOD),
        parents=plan.PARENT_TAR,
        controls=plan.d11.CONTROLS,
        shards=plan.d11.SHARDS,
        trial=a.trial,
    )


def checks(a):
    pins = {}
    for arm in pool.ARMS:
        for key, part in (
            ("F2", "fit/pause"),
            ("F2", "fit/resumed"),
            ("S", "fit/pause"),
            ("B", "fit/pause"),
            ("F1", "eval/release"),
        ):
            sub = arm + "-" + key + "/" + part
            folder = a.check / sub
            token = json.loads((folder / "complete.json").read_bytes())["report"]
            r = data.sealed(folder, token)
            verify(r["runtime"]["launch"] == identity(a), "changed preflight source")
            if key == "F1":
                verify(
                    r["binding"]["endpoint"] == plan.history()["run"]["arms"][arm]["fit"]
                    and r["success"] == dict(strict=1, signed=1)
                    and set(r["checks"]) == {"strict", "signed"},
                    "F1 replay",
                )
            elif part == "fit/resumed":
                verify(
                    r["parent"] == pins[arm + "-F2/fit/pause"]
                    and r["cursor"]["next_batch"] == 2
                    and r["trials"]["2"]["sites"] == r["cursor"]["next_sites"]
                    and r["trials"]["2"]["event"]["clock"] == 35040
                    and r["trials"]["91"]["sites"] == plan.schedule("F2")[2][-1]
                    and r["trials"]["91"]["event"]["end"] == 18250,
                    "resume test",
                )
            else:
                c = r["config"]
                verify(
                    c["experiment"] == key
                    and r["pilot"]
                    and r["summary"]["batches"] == 1
                    and r["cursor"]["adam"] == r["adam"] == c["initial"] + r["summary"]["step"]
                    and r["summary"]["seen"] == 4,
                    "unverified first batch",
                )
                if r["summary"]["step"]:
                    ev = json.loads((folder.parent / "batch-001.json").read_bytes())["records"][0]
                    verify(
                        ev["step_norm"] > 0 and ev["grad_norm"] > 0 and ev["clock"] == c["schedule"][0] * 17520,
                        "zero or incomplete update",
                    )
            pins[sub] = token
    return dict(identity=identity(a), passed=pins)


def confirmation(a):
    path = a.check / "ready.json"
    verify(json.loads(path.read_bytes()) == checks(a), "preflight drift")
    return pool.digest(path)


def worker(a):
    from . import succession_eval as ev
    from . import succession_train as train

    test = validate(a)
    verify(os.sched_getaffinity(0) == {a.cpu}, "affinity")
    verify(
        (a.arm, a.experiment, a.mode) in sum(queues(test), [])
        or (not test and (a.arm, a.experiment, a.mode) == ("m96", "F3", "score")),
        "unregistered task",
    )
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
    a.reader = plan.Reader(a.home, a.index, catalog)
    info.update(
        node=socket.gethostname(),
        job=a.job,
        invocation=a.mode,
        rehearsal=None if test else confirmation(a),
        launch=identity(a),
    )
    if a.mode in ("train", "resume-test"):
        train.train(a, proc, device, catalog, info)
    elif a.mode == "evaluate":
        ev.forecast(a, proc, device, catalog, info)
    else:
        ev.score(a, info)


def queues(test):
    if test:
        return [
            [
                (arm, k, mode)
                for k, mode in (
                    ("F2", "train"),
                    ("F2", "resume-test"),
                    ("S", "train"),
                    ("B", "train"),
                    ("F1", "evaluate"),
                )
            ]
            for arm in pool.ARMS
        ]
    pairs = [[(arm, key) for key in ("F2", "F3", "S")] for arm in pool.ARMS]
    pairs.append([(arm, "B") for arm in pool.ARMS])
    return [[(arm, k, mode) for arm, k in stream for mode in ("train", "evaluate")] for stream in pairs]


def identifier(job):
    return "-".join(job)


def blocked(job, status, test):
    arm, key, mode = job
    if test:
        return any(rc != 0 for name, rc in status.items() if name.startswith(arm + "-"))
    if mode == "evaluate":
        return status[identifier((arm, key, "train"))] != 0
    return key == "F3" and status[identifier((arm, "F2", "train"))] != 0


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    raise ValueError("MemAvailable")


def dispatch(test, cpus, launch, available=available_gib, pause=time.sleep):
    pending = dict(zip(cpus, queues(test), strict=True))
    status, live, events = {}, {}, []
    stalled = None
    while live or any(pending.values()):
        for cpu, (name, proc) in list(live.items()):
            rc = proc.poll()
            if rc is None:
                continue
            status[name] = proc.wait()
            events.append(dict(task=name, cpu=cpu, finished=runtime.utc(), status=rc))
            print("exit", name, rc, runtime.utc(), flush=True)
            del live[cpu]
        for cpu, jobs in pending.items():
            if cpu in live:
                continue
            while jobs and blocked(jobs[0], status, test):
                status[identifier(jobs.pop(0))] = "blocked"
            if not jobs:
                continue
            free = available()
            if free < 8 + 6 * (len(live) + 1):
                continue
            job = jobs.pop(0)
            name = identifier(job)
            events.append(dict(task=name, cpu=cpu, started=runtime.utc(), free_gib=free))
            try:
                live[cpu] = (name, launch(job, cpu))
            except OSError as error:
                print("launch error", name, error, flush=True)
                status[name] = "launch-error"
        if live:
            stalled = None
        elif any(pending.values()):
            stalled = stalled or time.monotonic()
            if time.monotonic() - stalled > 300:
                for jobs in pending.values():
                    status.update({identifier(job): "memory" for job in jobs})
                break
        if live or any(pending.values()):
            pause(2)
    return status, events


def supervise(a):
    test = validate(a)
    cpus = choose(os.sched_getaffinity(0), a.cpus, plan.d11.physical)
    print("roles", a.task, [(c, plan.d11.physical(c)) for c in cpus], queues(test), flush=True)
    data.checked(plan.d11.TRANSFER / "tool/controls.tar", plan.d11.CONTROLS)
    data.checked(plan.TP / "parents.tar", plan.PARENT_TAR)
    for arm in pool.ARMS:
        for key in ("P", "J", "F1"):
            plan.parent_files(arm, key)
    for k, row in a.index["shards"].items():
        verify((a.home / (k + ".zip")).stat().st_size == row["size"], "shard " + k)
    if not test:
        verify(confirmation(a) == os.environ["SUCCESSION_READY"], "wrong run identity")
    if a.resume:
        verify(
            a.output.is_dir() and json.loads((a.output / "start.json").read_bytes())["identity"] == identity(a),
            "resume must point at registered run",
        )
    else:
        a.output.mkdir()
        with (a.output / "start.json").open("xb") as f:
            f.write(data.encoded(dict(identity=identity(a), job=a.job, started=runtime.utc())))
    run = str(time.time_ns())

    def launch(job, cpu):
        arm, key, mode = job
        path = a.output / f"{identifier(job)}-{run}.log"
        cmd = [
            "taskset",
            "-c",
            str(cpu),
            os.environ["SUCCESSION_PY"],
            "-B",
            "-u",
            "-m",
            "research.monthly_coarse_graining.succession_run",
            a.task,
            a.trial,
            "--mode",
            mode,
            "--arm",
            arm,
            "--experiment",
            key,
            "--cpu",
            str(cpu),
        ]
        if test:
            cmd.extend(("--cpus", *map(str, cpus)))
        if a.resume:
            cmd.append("--resume")
        print("launch", runtime.utc(), path, cmd, flush=True)
        with path.open("xb") as stream:
            return subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)

    status, events = dispatch(test, cpus, launch)
    if test and not any(status.values()):
        with (a.check / "ready.json").open("xb") as f:
            f.write(data.encoded(checks(a)))
        print("rehearsal.checked", confirmation(a), flush=True)
    if not test:
        status["score"] = launch(("m96", "F3", "score"), cpus[0]).wait() if available_gib() >= 10 else "memory"
    with (a.output / f"outcome-{run}.json").open("xb") as stream:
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("check", "full"))
    p.add_argument("trial")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mode", choices=("train", "resume-test", "evaluate", "score"))
    p.add_argument("--experiment", choices=("F1", *plan.EPOCH))
    p.add_argument("--cpus", type=int, nargs=2, default=[])
    p.add_argument("--arm", choices=pool.ARMS)
    p.add_argument("--cpu", type=int)
    args = p.parse_args()
    (worker if args.mode else supervise)(args)
