"""Bounded one-batch prefetch, coverage and restart for the same fixed-width update."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import numpy as np

from ..d16 import windows
from . import checkpoint, engine, objective, plan, readers, route, source, split
from .split import require


def normalize(db, keys):
    require(db.group == "train" and set(keys) <= set(db.keys), "training permission")
    stream = source.Streaming({s for s, _ in keys})
    unsupported = []
    good = []
    for key in sorted(keys):
        try:
            ex, _ = db.sample(*key)
        except windows.OutsideDomain as err:
            unsupported.append([*key, str(err)])
            continue
        stream.add(key, ex)
        good.append(key)
    return dict(
        norm=stream.freeze(good),
        requested=len(keys),
        keys=good,
        unsupported=unsupported,
        schema="D17-1: Tair K, Pa, Qair kg/kg, v,u m/s, SW,LW W/m2, log1p(rain,snow mm/step), sin/cos time/day; q difference kg/kg; soil K",
        source=source.RELEASE,
        split=split.PIN,
        clock="1961-2010 noleap",
    )


def identity(code, device, norm, keys, size, pilot):
    require(
        norm["source"] == source.RELEASE
        and norm["split"] == split.PIN
        and set(map(tuple, norm["keys"])) <= set(map(tuple, keys))
        and len(keys) == len(set(map(tuple, keys))),
        "invalid normalization",
    )
    if not pilot:
        require(
            tuple(sorted(map(tuple, keys))) == plan.population()
            and len(norm["keys"]) + len(norm["unsupported"]) == len(keys),
            "full training membership",
        )
    return dict(
        code=code,
        kind="non-promotable" if pilot else "D17",
        platform=device,
        seed=engine.SEED,
        keys=[list(k) for k in keys],
        source=source.RELEASE,
        split=split.PIN,
        physical=route.BIND["physical"],
        stats=split.sha(route.encode(norm)),
        batch=size,
        names=list(objective.NAMES),
        weights=list(objective.WEIGHTS),
        shuffle=plan.SHUFFLE,
        lr=plan.LR,
        decay=engine.DECAY,
        jax=jax.__version__,
        x64=True,
    )


def read_batch(db, block):
    start = perf_counter()
    examples = []
    row = dict(
        attempted=[list(k) for k in block], readable=[], supported=[], valid=[], updated=[], unsupported=[], teacher=[]
    )
    row["water_notes"] = []
    for k, result in readers.pending(block, lambda key: db.sample(*key), db.readers):
        try:
            x, info = result()
        except windows.OutsideDomain as err:
            row["readable"].append(list(k))
            row["unsupported"].append([*k, str(err)])
            continue
        except Exception as err:
            # Authentication or technical failures must never silently shrink the fit pool.
            raise ValueError(f"teacher read/validation error {k}: {err}") from err
        examples.append(x)
        row["readable"].append(list(k))
        row["supported"].append(list(k))
        row["teacher"].append(dict(peak=info["teacher_ledger_mm"], flags=info["flags"], receipt=info["receipt"]))
        if info["incomplete_flux_days"] or info["water_events"]:
            row["water_notes"].append(
                dict(
                    key=list(k),
                    **{
                        name: info[name]
                        for name in (
                            "incomplete_flux_days",
                            "rain_ledger_mm",
                            "producer_water_peak",
                            "snow_residual_mm",
                            "water_events",
                        )
                    },
                )
            )
    row["read_s"] = perf_counter() - start
    return examples, row


def execute(db, runner, home, binding, schedule, state, rows, *, stride=16, stop_after=None):
    """Attempt windows once per epoch. On any invalid prediction reject that entire batch."""
    blocks = plan.order(binding["keys"], runner.size, schedule["epoch"])
    ok = plan.progress(schedule, blocks, rows)["actual_updates"]
    start = len(rows)
    stop = len(blocks) if stop_after is None else min(len(blocks), stop_after)
    require(0 <= start < stop and int(state.step) == schedule["accepted"] + ok, "resume")
    t0 = perf_counter()
    saved = []
    with ThreadPoolExecutor(max_workers=1) as loader:
        job = loader.submit(read_batch, db, blocks[start])
        for i in range(start, stop):
            wait = perf_counter()
            examples, row = job.result()
            row["wait_s"] = perf_counter() - wait
            if i + 1 < stop:
                job = loader.submit(read_batch, db, blocks[i + 1])
            lr = plan.rate(schedule, len(blocks), ok)
            if examples:
                device, clock = runner.transfer(examples)
                del examples
                row.update(clock)
                state, res = runner.run(state, device, len(row["supported"]), lr)
                row.update(res)
                row["valid"] = [
                    k
                    for k, error, v in zip(row["supported"], row["errors"], row["member_ok"], strict=True)
                    if error is None and v
                ]
                if row["accepted"]:
                    row["updated"] = row["valid"]
                    ok += 1
                del device
            else:
                row.update(accepted=False, lr=lr, step=ok + schedule["accepted"])
            rows.append(row)
            print(
                "epoch",
                schedule["epoch"] + 1,
                "batch",
                i + 1,
                "of",
                len(blocks),
                "step",
                row["step"],
                "loss",
                row.get("loss"),
                "norm",
                row.get("gradient"),
                "compute",
                row.get("compute_s"),
                "failure",
                row.get("errors") if not row["accepted"] else None,
                flush=True,
            )
            if i + 1 == stop or (i + 1) % stride == 0:
                t = perf_counter()
                meta = checkpoint.save(home, binding, schedule, rows, state, final=(i + 1 == len(blocks)))
                saved.append(dict(cursor=i + 1, s=perf_counter() - t, sha=meta["sha256"]))
    return state, dict(wall_s=perf_counter() - t0, saved=saved, **plan.progress(schedule, blocks, rows))


def normalization_file(home, db, keys):
    """Materialize streaming training-only moments once per run, not every epoch."""
    import json

    path = home / "normalization.json"
    seal = home / "normalization.sha256"
    keys = tuple(sorted(map(tuple, keys)))
    if not seal.exists():
        from ..d16.epoch import atomic
        from . import scales

        raw = route.encode(scales.scan(db, keys, home))
        if path.exists():
            require(path.read_bytes() == raw, "interrupted normalization")
        else:
            atomic(path, raw)
        atomic(seal, split.sha(raw).encode())
    raw = path.read_bytes()
    require(split.sha(raw) == seal.read_text().strip(), "normalization changed")
    stats = json.loads(raw)
    require(
        tuple(sorted(tuple(k) for k in stats["keys"] + [x[:2] for x in stats["unsupported"]])) == keys,
        "normalization membership",
    )
    return stats


def group_probe(db, runner, initial, keys, lr):
    """First-batch cotangents through the same executable. Never commit a diagnostic proposal."""
    examples, _ = read_batch(db, keys)
    device, _ = runner.transfer(examples)
    rc = {}
    for name, w in zip(objective.NAMES, np.eye(5, dtype=np.float64), strict=True):
        _, r = runner.run(initial, device, len(keys), lr, w)
        rc[name] = {k: r[k] for k in ("loss", "gradient", "initial_gradient", "compute_s", "accepted")}
        print("group", name, rc[name], flush=True)
    return rc
