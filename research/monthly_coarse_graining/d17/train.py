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
from . import checkpoint, engine, evaluate, objective, plan, route, source, split, workflow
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


def check_inactive(home, db, runner, binding):
    """One isolated guard before the first real epoch. Discard the candidate and both moments."""
    path = home / "device-gate.json"
    pin = sha(route.encode(binding))
    if path.exists():
        prior = recover(path)
        require(prior["run"] == pin and prior["row"]["accepted"], "unchecked device")
        return
    require(not (home / "head.json").exists(), "missing initial device check")
    keys = (("217.0-111.0", 1991), ("311.0-121.0", 2001))[: runner.size]
    examples, data = workflow.read_batch(db, keys)
    require(len(examples) == len(keys), "missing guard inputs")
    arrays, times = runner.transfer(examples)
    _, row = runner.run(
        runner.initial, arrays, len(examples), plan.rate(plan.start(), len(plan.order(db.keys, runner.size, 0)), 0)
    )
    status = dict(
        run=pin,
        keys=list(map(list, keys)),
        row=row,
        receipts=data["teacher"],
        io=times,
        build=runner.build,
        applied_updates=0,
    )
    sealed(path if row["accepted"] else home / "device-gate-failure.json", status)
    require(row["accepted"] and int(runner.initial.step) == 0, "device guard failed, no training performed")
    print("validated initial device update, discarded", row["compute_s"], flush=True)


def campaign(home, batch, evaluation_batch, until, readers=1, replay="nested"):
    require(
        1 <= until <= plan.MAX_EPOCHS and 1 <= evaluation_batch <= 64 and batch in (1, 2, 4, 8, 16, 32, 64), "geometry"
    )
    require(
        jax.config.jax_enable_x64
        and len(jax.devices()) == 1
        and jax.devices()[0].platform == "gpu"
        and "V100" in jax.devices()[0].device_kind,
        "one V100",
    )
    train = source.Source("train", readers=readers)
    validation = source.Source("validation", readers=readers)
    require(train.keys == plan.population() and len(validation.stations) == 67, "membership")
    start = perf_counter()
    norm = workflow.normalization_file(home, train, train.keys)
    scale_seconds = perf_counter() - start
    require(len(norm["keys"]) + len(norm["unsupported"]) == 5350, "incomplete train normalization")
    print("normalization", len(norm["keys"]), len(norm["unsupported"]), scale_seconds, flush=True)
    runner = engine.Engine(norm["norm"], batch, replay=replay)
    binding = workflow.identity(
        os.environ["ORCHIDEE_BENCH_GIT"], jax.devices()[0].device_kind, norm, train.keys, batch, False, replay=replay
    )
    binding["evaluation_batch"] = evaluation_batch
    binding["readers"] = readers
    manifest = home / "binding.json"
    if manifest.exists():
        require(recover(manifest) == binding, "different run, archive or hardware")
    else:
        sealed(manifest, binding)
    check_inactive(home, train, runner, binding)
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


def verify_environment(args):
    """Same imports and plan for the free dependency check and the actual allocation."""
    import sys

    import jaxlib

    import jax_orchidee

    require(
        Path(__file__).resolve().parent == Path.cwd() / "research/monthly_coarse_graining/d17"
        and Path(jax_orchidee.__file__).resolve().parents[1] == Path(os.environ["ORCHIDEE_REPO_ROOT"]),
        "deployed overlay or physical checkout",
    )
    require(jax.__version__ == jaxlib.__version__ == "0.4.38" and jax.config.jax_enable_x64, "D17 V100 stack")
    require(
        engine.SEED == 101
        and source.RELEASE == sha((route.OUT / "routes" / "receipt.json").read_bytes())
        and len(split.groups()["validation"]) == 67,
        "population or version",
    )
    require(
        args.batch in (1, 2, 4, 8, 16, 32, 64)
        and 1 <= args.evaluation_batch <= 64
        and 1 <= args.through_epoch <= plan.MAX_EPOCHS,
        "run geometry",
    )
    order = plan.describe(plan.population(), args.batch, 0)
    require(order["planned"] == 5350 and order["tail"] == (5350 % args.batch or args.batch), "incomplete schedule")
    require(re.fullmatch(r"[0-9a-f]{40}", os.environ["ORCHIDEE_BENCH_GIT"]), "unversioned release")
    print("pinned", sys.executable, __file__, jax.__version__, order, args, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("home", type=Path)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--evaluation-batch", type=int, required=True)
    ap.add_argument("--through-epoch", type=int, required=True)
    ap.add_argument("--readers", type=int, choices=(1, 2), default=1)
    ap.add_argument("--replay", choices=objective.REPLAY, default="nested")
    ap.add_argument("--check", action="store_true", help="verify imports and plan only, never run the model")
    args = ap.parse_args()
    verify_environment(args)
    target = args.home
    require(target.parent.resolve() == route.OUT and re.fullmatch("fit-[0-9a-z-]+", target.name), "namespace")
    if args.check:
        require(
            not os.environ.get("SLURM_JOB_ID") and os.environ.get("JAX_PLATFORMS") == "cpu",
            "free dependency check only",
        )
        return
    require(
        os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_JOB_PARTITION") == "gnall", "allocated job required"
    )
    target.mkdir(exist_ok=True)
    require(target.resolve(strict=True) == target, "physical directory")
    with (target / "owner.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            campaign(target, args.batch, args.evaluation_batch, args.through_epoch, args.readers, args.replay),
            flush=True,
        )


if __name__ == "__main__":
    main()
