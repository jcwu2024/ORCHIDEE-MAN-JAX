"""One top-level Explore1000 operation. Each arm has its own process, checkpoints and outcome."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

from . import canopy_data as data
from . import canopy_inputs as inputs
from . import forge_pool as pool
from .delivery_capture import verify

SCRIPTS = (
    "canopy_data",
    "canopy_inputs",
    "canopy_run",
    "canopy_eval",
    "canopy_train",
    "forge_train",
    "forge_checkpoint",
    "forge_eval",
    "forge_score",
    "forge_forecast",
    "large_eval_core",
    "large_eval",
    "large_eval_report",
    "joint_scores",
    "atlas_score",
    "training_timing",
)
SHARDS = "d3ee7efd2da283492d9e22d8cd789531b1cd96e8548dcc153143890469d4b06a"
CONTROLS = "22806cef3864fe0b321122f223851203000988b0a193ccb77a4bde259e47c6e1"
RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TRANSFER = RT / "transfer" / data.TAG
RESULT = RT / "outputs/research" / data.TAG


def physical(cpu):
    d = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple(int((d / k).read_text()) for k in ("physical_package_id", "core_id"))


def choose(available, requested, identity):
    cpus = []
    for cpu in requested or sorted(available):
        verify(cpu in available, "outside granted CPU set")
        if all(identity(cpu) != identity(prev) for prev in cpus):
            cpus.append(cpu)
        if len(cpus) == 2:
            break
    verify(len(cpus) == 2, "need two separate physical cores")
    return cpus


def validate(a):
    hostname = socket.gethostname().split(".")[0]
    test = a.task == "check"
    if test:
        verify(re.fullmatch(r"ibtest0[1-4]", hostname) and not os.getenv("SLURM_JOB_ID"), "test nodes only")
        verify(len(a.cpus) == 2, "two test cores")
    else:
        verify(
            os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_CPUS_PER_TASK"] == "2"
            and os.environ["SLURM_NTASKS"] == os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ["SLURM_JOB_ID"].isdigit()
            and os.environ["SLURM_STEP_ID"].isdigit()
            and not a.cpus
            and not hostname.startswith(("cln", "ibtest", "gln")),
            "single paid step only",
        )
    verify(re.fullmatch(r"check-[0-9]{2}", a.trial), "invalid rehearsal")
    verify(Path.cwd() == RT / "worktrees" / (data.TAG + "-r2") and pool.HERE.parents[1] == Path.cwd(), "checkout")
    for folder in (RESULT, TRANSFER, TRANSFER / "tool", TRANSFER / "data", TRANSFER / "evidence"):
        verify(folder.is_dir() and folder.resolve() == folder, "aliased runtime")
    a.shards = SHARDS
    a.home = TRANSFER / "data"
    a.root = TRANSFER / "evidence"
    a.index = inputs.catalogue(TRANSFER / "tool", SHARDS)
    a.check = RESULT / a.trial
    a.output = a.check if test else RESULT / "epoch-01"
    verify(a.output.resolve() == a.output and a.check.resolve() == a.check, "aliased attempt")
    return test


def identity(a):
    return dict(
        commit=os.environ["ORCHIDEE_BENCH_GIT"],
        protocol=pool.PROTOCOL,
        manifest=data.D10,
        script=pool.digest(pool.HERE / "canopy.sh"),
        code=pool.source(*SCRIPTS, *("forge_pool", "forge_runtime", "forge_method", "forge_steps")),
        controls=CONTROLS,
        shards=SHARDS,
        trial=a.trial,
    )


def confirmation(a):
    path = a.check / "ready.json"
    proof = json.loads(path.read_bytes())
    verify(proof["identity"] == identity(a) and set(proof["passed"]) == set(pool.ARMS), "preflight mismatch")
    for arm, checks in proof["passed"].items():
        for subdir, pin in checks.items():
            data.sealed(a.check / arm / subdir, pin)
    return pool.digest(path)


def worker(a):
    from . import canopy_eval, canopy_train
    from . import forge_runtime as runtime

    test = validate(a)
    verify(test == (a.mode in ("first", "resume", "replay")), "wrong execution context")
    verify(os.sched_getaffinity(0) == {a.cpu}, "unbound worker")
    a.cpus = [a.cpu]
    a.platform = "cpu"
    proc, device, catalog, info = runtime.start(a, *SCRIPTS)
    verify(
        info["dataset"] == a.index["dataset"]
        and info["jax"] == info["jaxlib"] == "0.10.1"
        and info["optax"] == "0.2.8"
        and info["version"] == "3.11.15"
        and info["numpy"] == "2.2.6",
        "runtime",
    )
    info.update(
        node=socket.gethostname(),
        job=os.getenv("SLURM_JOB_ID"),
        invocation=a.mode,
        rehearsal=None if test else confirmation(a),
        launch=identity(a),
    )
    if a.mode in ("first", "resume", "fit"):
        canopy_train.train(a, proc, device, catalog, info)
    elif a.mode in ("replay", "evaluate"):
        canopy_eval.forecast(a, proc, device, catalog, info)
    else:
        verify(a.mode == "score" and not test, "production scoring only")
        canopy_eval.score(a, info)


def ready(a):
    passed = {}
    for arm in pool.ARMS:
        d = a.check / arm
        result = passed[arm] = {}
        for part in ("fit/pause", "tail-only", "eval"):
            folder = d / part
            token = json.loads((folder / "complete.json").read_bytes())["report"]
            r = data.sealed(folder, token)
            verify(r["runtime"]["launch"] == identity(a), "mixed preflight runs")
            if part == "eval":
                verify(r["success"] == dict(strict=1, signed=1) and r["binding"]["stage"] == "J", "J control failed")
            elif part == "tail-only":
                verify(
                    r["pause"] == result["fit/pause"]
                    and r["tail_clock"] == 35040
                    and r["cursor"]["next_batch"] == 2
                    and r["tail_sites"] == pool.groups("F")[1][-1],
                    "unproven cursor",
                )
            else:
                verify(r["summary"]["step"] == 1 and r["summary"]["station_days"] == 73000, "first batch")
            result[part] = token
    with (a.check / "ready.json").open("xb") as f:
        f.write(data.encoded(dict(identity=identity(a), passed=passed)))
    print("rehearsal.checked", confirmation(a), flush=True)


def supervise(a):
    test = validate(a)
    cpus = choose(os.sched_getaffinity(0), a.cpus, physical)
    print("roles", a.task, [(arm, c, physical(c)) for arm, c in zip(pool.ARMS, cpus, strict=True)], flush=True)
    a.output.mkdir(exist_ok=not test)
    data.checked(TRANSFER / "tool/controls.tar", CONTROLS)
    if not test:
        token = confirmation(a)
        verify(token == os.environ["CANOPY_READY"], "different preflight")
        data.checked(a.home / "shards.json", SHARDS)
        for k, row in a.index["shards"].items():
            verify((a.home / (k + ".zip")).stat().st_size == row["size"], "missing input " + k)
    run = str(time.time_ns())

    def launch(mode, arm, cpu):
        path = a.output / f"{arm}-{mode}-{run}.log"
        cmd = [
            "taskset",
            "-c",
            str(cpu),
            os.environ["CANOPY_PY"],
            "-B",
            "-u",
            "-m",
            "research.monthly_coarse_graining.canopy_run",
            a.task,
            a.trial,
            "--mode",
            mode,
            "--arm",
            arm,
            "--cpu",
            str(cpu),
        ]
        if test:
            cmd.extend(("--cpus", *map(str, cpus)))
        print("launch", path, cmd, flush=True)
        with path.open("xb") as f:
            return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)

    todo = list(("first", "resume", "replay") if test else ("fit", "evaluate"))
    live, outcome = {}, {}
    for arm, cpu in zip(pool.ARMS, cpus, strict=True):
        live[arm] = (cpu, 0, launch(todo[0], arm, cpu))
    while live:
        for arm, (cpu, i, proc) in list(live.items()):
            rc = proc.poll()
            if rc is None:
                continue
            print("exit", arm, todo[i], rc, flush=True)
            if not rc and i + 1 < len(todo):
                live[arm] = (cpu, i + 1, launch(todo[i + 1], arm, cpu))
            else:
                outcome[arm] = rc
                del live[arm]
        if live:
            time.sleep(2)
    if test and not any(outcome.values()):
        ready(a)
    if not test and 0 in outcome.values():
        outcome["score"] = launch("score", "m96", cpus[0]).wait()
    with (a.output / f"outcome-{run}.json").open("xb") as f:
        f.write(data.encoded(dict(identity=identity(a), cpus=cpus, job=os.getenv("SLURM_JOB_ID"), status=outcome)))
    print("outcome", outcome, flush=True)
    verify(not any(outcome.values()), "one or more processes failed; retain successful receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("check", "full"))
    parser.add_argument("trial")
    parser.add_argument("--mode", choices=("first", "resume", "fit", "replay", "evaluate", "score"))
    parser.add_argument("--cpus", type=int, nargs=2, default=[])
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--arm", choices=pool.ARMS)
    args = parser.parse_args()
    if args.mode:
        worker(args)
    else:
        supervise(args)
