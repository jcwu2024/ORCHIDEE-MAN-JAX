"""A bounded, non-promotable device comparison using the real five-year optimizer.

The full workload uses 64 authenticated windows, independent first-step
proposals and one cold compile per process. Candidate states are used as
evidence only. There is no import path from formal training to these weights.
"""

import argparse
import os
import re
import resource
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, time

import jax
import numpy as np

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from ..d16.epoch import atomic, state_id
from ..forge_pool import digest
from . import device, engine, isolation, objective, plan, route, source, speed, train, workflow
from .split import require, sha

OLD = route.OUT / "gpu-17837197-16"
STEPS = ("weights", "first", "second", "step")


def allocator():
    data = jax.devices()[0].memory_stats() or {}
    return {k: int(v) for k, v in data.items() if isinstance(v, (int, float))}


def available():
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )


def read(db, keys):
    examples, row = workflow.read_batch(db, keys)
    require(row["attempted"] == row["supported"] and len(examples) == len(keys), "unsupported input in fixed panel")
    return examples, row


def save_vectors(home, steps, rows):
    # Only after the timed loop. No momentum or updated weights cross batch boundaries.
    arrays = {}
    aggregate = 0.0
    count = 0
    host = jax.device_get(steps)
    for i, (step, row) in enumerate(zip(host, rows, strict=True)):
        n = row["effective"]
        aggregate = aggregate + speed.gradient(step.first, row) * n
        count += n
        for k, v in step._asdict().items():
            arrays[f"{i}_{k}"] = v
    require(count > 0, "empty probe")
    arrays["weighted_gradient"] = aggregate / count
    path = home / "proof.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    with np.load(path, allow_pickle=False) as z:
        require(
            set(z.files) == set(arrays) and all(np.array_equal(a, z[k]) for k, a in arrays.items()), "vector readback"
        )
    return digest(path)


def compare_control(control, info, step, row):
    prior = speed.read_trial(control)
    require(
        prior["config"] == "cpu" and prior["work"] == sha(route.encode(speed.CPU)) and prior["code"] == info["code"],
        "CPU match",
    )
    require(
        prior["initial"] == info["initial"] and prior["stats"] == info["stats"] and prior["jax"] == info["jax"],
        "CPU conditions",
    )
    cpu_row = prior["rows"][0]
    with np.load(control / "proof.npz", allow_pickle=False) as z:
        ref = {k: z["0_" + k] for k in STEPS}
    diffs = speed.compare_steps(ref, cpu_row, jax.device_get(step)._asdict(), row)
    return {**speed.rows_equal(cpu_row, row), **diffs}


def control_pair(db, runner, info, control):
    """Verify the extreme leaf case independently before counting any full GPU windows."""
    examples, row = read(db, speed.CPU)
    arrays, io = runner.transfer(examples)
    proposal, details = runner.run(runner.initial, arrays, 2, speed.RATE)
    row.update(io, **details)
    info["gate"] = row
    require(row["accepted"] and row["step"] == 1 and all(row["member_ok"]), "edge reproduction")
    row["updated"] = row["supported"]
    info["agreement"] = compare_control(control, info, proposal, row)
    print("217/311", info["agreement"], flush=True)


def measure(db, runner, keys, info, home):
    blocks = [keys[i : i + runner.size] for i in range(0, len(keys), runner.size)]
    proposals = []
    rows = info["rows"]
    seen = bad = 0
    t = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as loader:
        job = loader.submit(read, db, blocks[0])
        for i, block in enumerate(blocks):
            wait = perf_counter()
            examples, row = job.result()
            row["wait_s"] = perf_counter() - wait
            if i + 1 < len(blocks):
                job = loader.submit(read, db, blocks[i + 1])
            rows.append(row)
            proposal = isolation.attempt(runner, runner.initial, examples, row, speed.RATE, seen=seen, previous=bad)
            failed = isolation.confirm(row, bad, seen)
            seen += len(block)
            bad += failed
            require(row["step"] == 1 and row["effective"] == len(block) - failed, "per-batch proposal")
            proposals.append(proposal)
            print(
                "probe",
                i,
                len(block),
                row["effective"],
                row["read_s"],
                row["wait_s"],
                isolation.elapsed(row, "compute_s"),
                row["failed"],
                flush=True,
            )
            del examples
    info["timing"] = speed.timed(rows, perf_counter() - t)
    info["memory"] = allocator()
    require(state_id(runner.initial) == info["initial"], "pilot contaminated optimizer")
    info["proof"] = save_vectors(home, proposals, rows)
    return proposals


def check_previous(info, prior, proposals):
    require(digest(OLD / "epoch-01.npz") == speed.OLD_STEP, "old successful control")
    for r, p in zip(info["rows"][:2], prior["batch_rows"], strict=True):
        require([k["receipt"] for k in r["teacher"]] == [k["receipt"] for k in p["teacher"]], "input provenance")
    r = info["rows"][1]
    p = prior["batch_rows"][1]
    # The earlier failed batch committed no update. Its successor is a fresh first step.
    require(p["accepted"] and p["step"] == 1, "old comparison")
    info["r05"] = {
        k: speed.maximum(r[k], p[k]) for k in ("prediction", "components", "loss", "gradient", "initial_gradient")
    }
    require(r["events"] == p["events"] and r["clock"] == p["clock"], "B16 discrete control")
    with np.load(OLD / "epoch-01.npz", allow_pickle=False) as old:
        info["r05"].update(speed.compare_steps(old, p, jax.device_get(proposals[1])._asdict(), r))
    require(max(info["r05"].values()) <= speed.TOL, "B16 regression")


def run(a, info):
    check = a.config == "check"
    cpu = a.config == "cpu"
    chip = jax.devices()[0]
    require(len(jax.devices()) == 1 and chip.platform == ("cpu" if cpu or check else "gpu"), "one device")
    if not (cpu or check):
        require("V100" in chip.device_kind and a.control is not None, "one V100 and CPU reference")
    t = perf_counter()
    db = source.Source("train", readers=2)
    baseline, norm = device.control()
    keys, prior = speed.cases(OLD)
    require(
        db.keys == plan.population() and objective.WEIGHTS == (0.2,) * 5 and set(speed.CPU) <= set(db.keys),
        "fixed contract",
    )
    info.update(
        index_s=perf_counter() - t,
        device=chip.device_kind,
        stats=baseline["binding"]["stats"],
        control=device.CPU,
        readers=db.readers,
        work=speed.WORK,
        source=source.RELEASE,
        weights=objective.WEIGHTS,
    )
    if check:
        require(digest(OLD / "epoch-01.npz") == speed.OLD_STEP, "pilot checkpoint")
        if a.control:
            r = speed.read_trial(a.control)
            require(
                r["code"] == info["code"] and r["config"] == "cpu" and r["timing"]["accepted_edge"],
                "no matched CPU trial",
            )
        print("checked", speed.CONFIGS, speed.WORK, len(keys), len(set(s for s, y in keys)), a.control, flush=True)
        return
    if cpu:
        keys = speed.CPU
        size, replay = 2, "nested"
        info["work"] = sha(route.encode(keys))
    else:
        width, replay = a.config.split("-")
        size = int(width)
    runner = engine.Engine(norm, size, replay=replay)
    info.update(width=size, replay=replay, initial=state_id(runner.initial), lr=speed.RATE)
    require(info["initial"] == baseline["initial"], "initial mismatch")
    before = perf_counter()
    example, _ = db.sample(*speed.EDGE)
    info["shape_read_s"] = perf_counter() - before
    info["build"] = runner.compile_for(example)
    del example
    print("compiled", a.config, info["build"], flush=True)
    if not cpu:
        info["memory_guard"] = speed.memory_plan(info["build"], allocator(), available())
        print("headroom", info["memory_guard"], flush=True)
        if not info["memory_guard"]["allow"]:
            info["status"] = "memory-limit"
            return
        control_pair(db, runner, info, a.control)
        atomic(a.out / "progress.json", route.encode(info))
    proposals = measure(db, runner, keys, info, a.out)
    info["elapsed_primary_s"] = time() - a.started
    info["cold_effective_per_s"] = info["timing"]["updated"] / info["elapsed_primary_s"]
    print("primary", a.config, info["timing"], flush=True)
    if size == 16:
        check_previous(info, prior, proposals)
    require(info["timing"]["accepted_edge"], "217 did not participate")
    if size == 64 and a.until - time() > max(1.5 * info["timing"]["wall_s"] + 25, 100):
        # A second synchronized full step, excluded from the 64 distinct windows.
        start = perf_counter()
        batch, again = read(db, keys)
        again["wait_s"] = again["read_s"]
        trial = isolation.attempt(runner, runner.initial, batch, again, speed.RATE)
        info["repeat"] = dict(
            timing=speed.timed([again], perf_counter() - start),
            max_abs={
                **speed.rows_equal(again, info["rows"][0]),
                **speed.compare_steps(
                    jax.device_get(trial)._asdict(), again, jax.device_get(proposals[0])._asdict(), info["rows"][0]
                ),
            },
        )
        info["memory"] = allocator()
    info["status"] = "complete"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=("check", "cpu", *speed.CONFIGS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--control", type=Path)
    ap.add_argument("--started", type=float, required=True)
    ap.add_argument("--until", type=int, default=0)
    a = ap.parse_args()
    train.verify_environment(argparse.Namespace(batch=16, evaluation_batch=16, through_epoch=1))
    host = socket.gethostname().split(".")[0]
    if a.config in ("cpu", "check"):
        require(re.fullmatch(r"ibtest0[1-4]", host) and not os.getenv("SLURM_JOB_ID"), "free CPU")
    else:
        require(
            (host in ("ibc13b02n04", "gln01") and not os.getenv("SLURM_JOB_ID"))
            or (os.getenv("SLURM_JOB_ID") and os.getenv("SLURM_JOB_PARTITION") == "gnall"),
            "test or allocated GPU",
        )
    for path in (a.out, a.control):
        if path is not None:
            require(
                path.resolve() == path and path.parent == route.OUT and re.fullmatch(r"speed-[0-9a-z-]+", path.name),
                "diagnostic scope",
            )
    info = dict(
        config=a.config,
        rows=[],
        code=os.environ["ORCHIDEE_BENCH_GIT"],
        host=host,
        jax=jax.__version__,
        x64=bool(jax.config.jax_enable_x64),
        job=os.environ.get("SLURM_JOB_ID"),
        pilot=True,
        updates_kept=0,
        status="running",
    )
    if a.config == "check":
        run(a, info)
        return
    a.out.mkdir(exist_ok=False)
    try:
        run(a, info)
    except Exception as exc:
        info.update(status="stopped", reason=repr(exc))
        raise
    finally:
        info.update(rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, elapsed_s=time() - a.started)
        pin = route.write(a.out / "trial.json", route.encode(info))
        route.write(a.out / "trial.sha256", pin.encode())
        print("record", info["status"], pin, flush=True)


if __name__ == "__main__":
    main()
