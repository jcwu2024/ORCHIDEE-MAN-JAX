"""Real D17-C checks on free nodes. No prior weights, no evaluation data, no production output."""

import argparse
import json
import os
import re
import socket
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from ..d16.epoch import state_id
from . import (
    c_config,
    checkpoint,
    engine,
    plan,
    route,
    source,
    train,
    workflow,
)
from .split import require, sha

KEYS = (("103.0-115.0", 1961), ("223.0-107.0", 1961), ("319.0-089.0", 1966))
INPUT_PIN = "dc9aa3ee75395627e754cb59238354ca32a9de9ce75279ed09eb4aefbb23842e"
INITIAL = train.INITIAL


def roundtrip(home, db, runner, binding, schedule, state, rows, stop):
    new, progress = workflow.execute(db, runner, home, binding, schedule, state, rows, stop_after=stop)
    restored, sched, saved, head = checkpoint.restore(home, binding, runner.initial)
    require(sched == schedule and rows == saved and state_id(new) == state_id(restored), "resume changes state")
    require(head["cursor"] == len(rows) and head["final"] == (len(rows) == head_epoch_size(binding)), "cursor")
    step = rows[-1]
    require(step["accepted"] and step["gradient"] > 0 and step["step_l2"] > 0 and not step["failed"], "update")
    require(
        np.all(np.isfinite(step["initial_gradient"])) and all(x > 0 for x in step["initial_gradient"]),
        "origin gradient",
    )
    require(int(restored.step) == int(state.step) + 1, "single update")
    require(progress["counts"]["updated"]["windows"] == progress["group_loss"]["windows"], "loss denominators")
    return restored, saved, dict(audit=progress, head=head, row=step)


def head_epoch_size(binding):
    return plan.describe(KEYS, binding["batch"], 0)["batches"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("platform", choices=("cpu", "gpu"))
    args = ap.parse_args()
    host = socket.gethostname().split(".")[0]
    cpu = args.platform == "cpu"
    require(
        not os.environ.get("SLURM_JOB_ID") and re.fullmatch(r"ibtest0[1-4]" if cpu else "(ibc13b02n04|gln01)", host),
        "free test host only",
    )
    here = Path.cwd()
    home = args.out
    require(home == route.OUT / f"probe-c-{here.name}-{args.platform}" and home.resolve() == home, "test namespace")
    started = perf_counter()
    reg = json.loads((here / "registration.json").read_bytes())["release"]
    require(reg["loss_sha256"] == c_config.PIN and reg["overlay"] == os.environ["ORCHIDEE_BENCH_GIT"], "release")
    require(
        jax.__version__ == "0.4.38"
        and jax.config.jax_enable_x64
        and len(jax.devices()) == 1
        and jax.devices()[0].platform == args.platform,
        "platform",
    )
    home.mkdir(exist_ok=False)
    db = source.Source("train", readers=2)
    c_config.verify_training(route.read(route.OUT / "routes", "train", source.RELEASE), source.RELEASE)
    norm = workflow.normalization_file(home, db, KEYS)
    require(sha(route.encode(norm)) == INPUT_PIN, "training-only pilot normalization")
    runner = engine.Engine(norm["norm"], 2 if cpu else 32, replay="nested")
    require(state_id(runner.initial) == INITIAL and int(runner.initial.step) == 0, "random initialization")
    binding = workflow.identity(reg["overlay"], jax.devices()[0].device_kind, norm, KEYS, runner.size, True)
    require(binding["kind"] == "non-promotable" and binding["loss"] == c_config.binding(), "test isolation")
    train.sealed(home / "binding.json", binding)
    train.check_inactive(home, db, runner, binding)
    gate = train.recover(home / "device-gate.json")
    require(gate["applied_updates"] == 0 and state_id(runner.initial) == INITIAL, "discarded device probe")
    schedule = plan.start()
    after, rows, first = roundtrip(home, db, runner, binding, schedule, runner.initial, [], 1)
    try:
        checkpoint.restore(home, dict(binding, loss={"schema": "D17-A"}), runner.initial)
    except ValueError as exc:
        require(str(exc) == "identity", "expected a loss identity mismatch")
    else:
        raise ValueError("incompatible loss resumed")
    steps = [first]
    if not first["head"]["final"]:
        after, rows, tail = roundtrip(home, db, runner, binding, schedule, after, rows, None)
        steps.append(tail)
    require(
        steps[-1]["head"]["final"] and steps[-1]["audit"]["counts"]["updated"] == dict(stations=3, windows=3),
        "first pilot epoch",
    )
    endpoint = train.epoch_audit(home, binding, schedule, rows, steps[-1]["head"])
    require(
        endpoint["audit"]["group_loss"] == steps[-1]["audit"]["group_loss"]
        and train.epoch_audit(home, binding, schedule, rows, steps[-1]["head"]) == endpoint,
        "epoch summary recovery",
    )
    # A full validation decision is never inferred from a pilot. Carry the restored optimizer into a new order.
    next_schedule = plan.pilot_next(schedule, len(rows))
    last, _, following = roundtrip(home, db, runner, binding, next_schedule, after, [], 1)
    steps.append(following)
    require(int(last.step) == len(steps) and state_id(runner.initial) == INITIAL, "optimizer carry")
    stats = jax.devices()[0].memory_stats() or {}
    data = dict(
        pilot=True,
        code=reg["overlay"],
        host=host,
        device=args.platform,
        loss_pin=c_config.PIN,
        initial=INITIAL,
        steps=steps,
        rejected_incompatible=True,
        build=runner.build,
        discarded_gate=True,
        formal_updates=0,
        parameters=int(runner.initial.weights.size),
        peak_bytes=stats.get("peak_bytes_in_use"),
        seconds=perf_counter() - started,
    )
    train.sealed(home / "verified.json", data)
    print("D17-C-verified", args.platform, int(last.step), data["seconds"], c_config.PIN, flush=True)


if __name__ == "__main__":
    main()
