"""D17 production entry. Intended for a separately authorized Slurm allocation only."""

import argparse
import fcntl
import json
import os
import re
from pathlib import Path
from time import perf_counter

import jax

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from ..d16.epoch import atomic
from . import checkpoint, engine, evaluate, plan, route, source, workflow
from .split import require, sha


def sealed(path, row):
    payload = route.encode(row)
    atomic(path, route.encode(dict(payload=row, sha256=sha(payload))))
    require(recover(path) == row, "roundtrip")


def recover(path):
    parsed = json.loads(path.read_bytes())
    require(parsed["sha256"] == sha(route.encode(parsed["payload"])), "report seal")
    return parsed["payload"]


def judge(home, runner, forecast, validation, schedule, state, rows, meta):
    require(
        meta["final"] and int(state.step) == schedule["accepted"] + sum(int(r["accepted"]) for r in rows),
        "incomplete fit",
    )
    path = home / f"validation-{schedule['epoch'] + 1:02}.json"
    if path.exists():
        outcome = recover(path)
        require(outcome["weights"] == meta["sha256"], "evaluation mismatch")
        results = outcome["results"]
    else:
        results = evaluate.assess(validation, forecast, runner.unpack(state.weights))
        failed = {s: f for s, f in results["failures"].items() if f["category"] == "teacher_read"}
        if failed:
            sealed(home / f"integrity-{schedule['epoch'] + 1:02}.json", dict(weights=meta["sha256"], failures=failed))
            raise RuntimeError("validation source error, keep epoch frozen for a corrected read")
    require(not results["training_probe"] and set(results["rows"]) == set(validation.stations), "selection domain")
    new = plan.decide(schedule, int(state.step) - schedule["accepted"], results)
    if path.exists():
        require(outcome["next"] == new, "different scheduler decision")
    else:
        sealed(path, dict(weights=meta["sha256"], results=results, next=new))
    # Pointers are conveniences. Only the checkpoint + matching sealed evaluation advance the run.
    sealed(home / "selection.json", dict(best=new["best"], last=meta, stopped=new["stop"]))
    print(
        "validation",
        schedule["epoch"] + 1,
        results["passed"],
        results["strict"],
        results["score"],
        new["factor"],
        new["stale"],
        flush=True,
    )
    return new


def campaign(home, batch, evaluation_batch, until):
    require(
        1 <= until <= plan.MAX_EPOCHS and 1 <= evaluation_batch <= 64 and batch in (1, 2, 4, 8, 16, 32, 64), "geometry"
    )
    require(jax.config.jax_enable_x64 and len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu", "single GPU")
    train = source.Source("train")
    validation = source.Source("validation")
    require(train.keys == plan.population() and len(validation.stations) == 67, "membership")
    start = perf_counter()
    norm = workflow.normalization_file(home, train, train.keys)
    print("normalization", len(norm["keys"]), len(norm["unsupported"]), perf_counter() - start, flush=True)
    runner = engine.Engine(norm["norm"], batch)
    binding = workflow.identity(
        os.environ["ORCHIDEE_BENCH_GIT"], jax.devices()[0].device_kind, norm, train.keys, batch, False
    )
    binding["evaluation_batch"] = evaluation_batch
    manifest = home / "binding.json"
    if manifest.exists():
        require(recover(manifest) == binding, "different run, archive or hardware")
    else:
        sealed(manifest, binding)
    forecast = evaluate.Forecast(runner.norm, evaluation_batch)
    state, schedule, rows = runner.initial, plan.start(), []
    if (home / "head.json").exists():
        state, schedule, rows, meta = checkpoint.restore(home, binding, runner.initial)
        if meta["final"]:
            schedule = judge(home, runner, forecast, validation, schedule, state, rows, meta)
            rows = []
    while schedule["epoch"] < until and not schedule["stop"]:
        _, audit = workflow.execute(train, runner, home, binding, schedule, state, rows)
        state, schedule, rows, meta = checkpoint.restore(home, binding, runner.initial)
        sealed(
            home / f"fit-{schedule['epoch'] + 1:02}.json", dict(weights=meta["sha256"], audit=audit, build=runner.build)
        )
        schedule = judge(home, runner, forecast, validation, schedule, state, rows, meta)
        rows = []
    return schedule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("home", type=Path)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--evaluation-batch", type=int, required=True)
    ap.add_argument("--through-epoch", type=int, required=True)
    args = ap.parse_args()
    require(
        os.environ.get("SLURM_JOB_ID") and re.fullmatch(r"[0-9a-f]{40}", os.environ["ORCHIDEE_BENCH_GIT"]),
        "allocated, revision-pinned job required",
    )
    target = args.home
    require(target.parent.resolve() == route.OUT and re.fullmatch("fit-[0-9a-z-]+", target.name), "namespace")
    target.mkdir(exist_ok=True)
    require(target.resolve(strict=True) == target, "physical directory")
    with (target / "owner.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(campaign(target, args.batch, args.evaluation_batch, args.through_epoch), flush=True)


if __name__ == "__main__":
    main()
