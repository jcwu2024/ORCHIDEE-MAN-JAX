"""Disposable single-model probes. Control and throughput are separate measurements."""

import json
from time import perf_counter

import jax
import numpy as np

from ..d16.epoch import atomic, state_id
from ..forge_pool import digest
from . import checkpoint, engine, evaluate, plan, route, source, workflow
from .split import require

CPU = "ccb540cf9be20cc45c4a0bd8aae559c525725b66d61d795881608a1dde1d59e1"
ROOT = route.OUT / "cpu-01"


def control():
    require(digest(ROOT / "small.json") == CPU, "unsealed CPU sample")
    record = json.loads((ROOT / "small.json").read_bytes())
    manifest = record["binding"]
    require(
        record["passed"] == record["count"] == 6
        and manifest["kind"] == "non-promotable"
        and manifest["source"] == source.RELEASE
        and manifest["code"] == "eef2929ea7c51bb5d37659e743ececa761ae8b05",
        "CPU control",
    )
    require(digest(ROOT / "normalization.json") == manifest["stats"], "different input scales")
    norm = json.loads((ROOT / "normalization.json").read_bytes())
    return record, norm["norm"]


def forward(info):
    """Use the non-promotable CPU endpoint on one TRAINING case with a known teacher warning."""
    record, norm = control()
    runner = engine.Engine(norm, 2)
    state, _, _, meta = checkpoint.restore(ROOT, record["binding"], runner.initial)
    require(meta == record["restored"] and state_id(state) == record["last_state"], "wrong endpoint")
    db = source.Source("train", score_training=True)
    station = "311.0-121.0"
    result = evaluate.assess(db, evaluate.Forecast(runner.norm, 1), runner.unpack(state.weights), training_case=station)
    info.update(control=CPU, endpoint=meta, forecast=result, count=result["count"], passed=result["passed"])
    print("forecast", station, result["passed"], result["failures"], result["metrics"], flush=True)


def compare(cpu, step, trial):
    first = cpu["epochs"][0]["rows"][0]
    equal = {k: bool(np.array_equal(first[k], trial[k])) for k in ("clock", "events", "reference", "accepted", "lr")}
    deltas = {}

    def compare_arrays(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        require(a.shape == b.shape and np.isfinite(b).all(), name)
        deltas[name] = float(np.max(np.abs(a - b)))

    for k in ("prediction", "components", "initial_gradient", "loss", "gradient", "step_l2"):
        compare_arrays(k, first[k], trial[k])
    ref = ROOT / "slot-0.npz"
    require(digest(ref) == cpu["segments"][0]["saved"][0]["sha"], "first step reference")
    with np.load(ref, allow_pickle=False) as z:
        for k, v in jax.device_get(step)._asdict().items():
            compare_arrays(k, z[k], v)
        if first["gradient"] < 1 and trial["gradient"] < 1:
            compare_arrays("gradient_vector", z["first"] / 0.1, np.asarray(step.first) / 0.1)
    return dict(matched=all(equal.values()) and max(deltas.values()) <= 1e-8, exact=equal, max_abs=deltas)


def probe(db, info, home, t0, size=16):
    """One padded numerical control, then two full disjoint batches from the registered permutation."""
    require(size in (4, 8, 16, 32, 64), "device geometry")
    device = jax.devices()[0]
    require(device.platform == "gpu" and len(jax.devices()) == 1 and "V100" in device.device_kind, "isolated V100")
    cpu, norm = control()
    runner = engine.Engine(norm, size)
    require(state_id(runner.initial) == cpu["initial"], "initial mismatch")
    first = cpu["epochs"][0]["rows"][0]
    cases = list(map(tuple, first["attempted"]))
    examples, read = workflow.read_batch(db, cases)
    require(first["teacher"] == read["teacher"], "control inputs")
    device_batch, clocks = runner.transfer(examples)
    state, row = runner.run(runner.initial, device_batch, len(cases), first["lr"])
    info.update(
        width=size,
        control=CPU,
        device=device.device_kind,
        build=runner.build,
        pair=dict(cases=cases, padding=size - len(cases), read_s=read["read_s"], **clocks, **row),
        count=1,
        passed=0,
        normalization="same three training windows as CPU, diagnostic only",
    )

    def write():
        stats = device.memory_stats() or {}
        info["memory"] = {k: int(v) for k, v in stats.items() if isinstance(v, (int, float))}
        info["elapsed_s"] = perf_counter() - t0
        atomic(home / "progress.json", route.encode(info))

    write()
    require(row["accepted"], "GPU reference rejected")
    info["agreement"] = compare(cpu, state, row)
    write()
    print("paired", info["agreement"], flush=True)
    require(info["agreement"]["matched"], "update is not a matched reference")
    info["passed"] = 1
    del examples, device_batch, state
    fixed = list(map(tuple, cpu["binding"]["keys"]))
    keys = (fixed + [k for block in plan.order(db.keys, size, 0)[:3] for k in block if k not in fixed])[: 2 * size]
    if perf_counter() - t0 + 2 * row["compute_s"] + 35 > 440:
        info["limit"] = "free-node time, no throughput claim"
        return
    # Distinct windows, same network and independent initial Adam state relative to the paired check.
    # Keep pilot normalization fixed. These two updates do not constitute an epoch on the full pool.
    stats = json.loads((ROOT / "normalization.json").read_bytes())
    pilot = workflow.identity(info["code"], device.device_kind, stats, keys, size, True)
    pilot["pilot_stats_keys"] = stats["keys"]
    rows = []
    trained, progress = workflow.execute(db, runner, home, pilot, plan.start(), runner.initial, rows)
    restored, _, _, _ = checkpoint.restore(home, pilot, runner.initial)
    require(state_id(trained) == state_id(restored), "device checkpoint")
    info.update(batch_rows=rows, progress=progress, count=3, passed=1 + progress["actual_updates"])
    write()
