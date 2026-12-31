"""Disposable single-model probes. Control and throughput are separate measurements."""

import json
import os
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
    require(size in (2, 4, 8, 16, 32, 64), "device geometry")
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
    budget = int(os.environ.get("D17_PROBE_WALL", "440")) if os.getenv("SLURM_JOB_ID") else 440
    if perf_counter() - t0 + 2 * row["compute_s"] + 35 > budget:
        info["limit"] = "probe time, no throughput claim"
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


def edge_pair(db, info):
    """One control plus the inactive and snow/warning TRAIN windows. No reusable weights."""
    cpu, norm = control()
    runner = engine.Engine(norm, 2)
    require(state_id(runner.initial) == cpu["initial"], "initial mismatch")
    base = cpu["epochs"][0]["rows"][0]
    batch, data = workflow.read_batch(db, list(map(tuple, base["attempted"])))
    require(data["teacher"] == base["teacher"], "paired inputs changed")
    arrays, _ = runner.transfer(batch)
    step, ref = runner.run(runner.initial, arrays, 2, base["lr"])
    info["agreement"] = compare(cpu, step, ref)
    require(info["agreement"]["matched"], "update control")
    del arrays, batch, step
    cases = [("217.0-111.0", 1991), ("311.0-121.0", 2001)]
    batch, row = workflow.read_batch(db, cases)
    require(len(batch) == len(cases), "edge coverage")
    leaf = batch[0].initial.column.plant
    require(
        leaf.lai == leaf.vcmax == 0
        and 0 < leaf.carbon[0] < np.finfo(np.float64).tiny / 0.0153
        and np.sum(leaf.carbon[17:]) == 0,
        "expected inactive start",
    )
    arrays, transfer = runner.transfer(batch)
    state, report = runner.run(runner.initial, arrays, 2, base["lr"])
    row.update(transfer, **report)
    info.update(
        count=2,
        passed=sum(v and err is None for v, err in zip(report["member_ok"], report["errors"], strict=True)),
        build=runner.build,
        edge=row,
        step=int(state.step),
        initial_leaf=float(leaf.carbon[0]),
        control=CPU,
    )
    print("edge", row["attempted"], row["water_notes"], row["errors"], row["accepted"], row["gradient"], flush=True)
    require(report["accepted"] and info["step"] == 1 and report["gradient"] > 0, "edge update")


def relay(db, info, home):
    """Free CPU using the GPU Python build, two readers and the real production guard.

    No full-population statistics, validation target or GPU allocation here.
    """
    from . import train

    require(jax.default_backend() == "cpu" and jax.__version__ == "0.4.38" and db.readers == 2, "preflight host")
    cpu, _ = control()
    keys = list(map(tuple, cpu["binding"]["keys"]))
    start = perf_counter()
    norm = workflow.normalization_file(home, db, keys)
    scales_time = perf_counter() - start
    require(digest(home / "normalization.json") == cpu["binding"]["stats"], "different reductions")
    runner = engine.Engine(norm["norm"], 2)
    initial = state_id(runner.initial)
    require(initial == cpu["initial"], "fresh seed")
    binding = workflow.identity(
        info["code"], jax.devices()[0].device_kind, norm, keys + [("217.0-111.0", 1991), ("311.0-121.0", 2001)], 2, True
    )
    binding["readers"] = db.readers
    train.check_inactive(home, db, runner, binding)
    train.check_inactive(home, db, runner, binding)
    gate = train.recover(home / "device-gate.json")
    require(gate["applied_updates"] == 0 and state_id(runner.initial) == initial, "probe entered the optimizer")
    # Fixed, pre-existing training pair after the discarded guard.
    first = cpu["epochs"][0]["rows"][0]
    filtered = tuple(map(tuple, first["attempted"]))
    examples, io = workflow.read_batch(db, filtered)
    device, _ = runner.transfer(examples)
    step, trial = runner.run(runner.initial, device, len(filtered), first["lr"])
    agreement = compare(cpu, step, trial)
    require(agreement["matched"] and io["teacher"] == first["teacher"], "post-guard reference")
    score = source.Source("train", score_training=True, readers=2)
    ids = [s for s, y in keys if y == 1961]
    starts, failed, read = evaluate.prepare(score, ids, 1961, {})
    require(not failed and list(starts) == ids, "cold start read")
    follow, failed, later = evaluate.prepare(score, ids, 1966, {s: v[0] for s, v in starts.items()})
    require(not failed and list(follow) == ids and all(follow[s][0] is starts[s][0] for s in ids), "reinitialized")
    info.update(
        count=4,
        passed=4,
        normalization_s=scales_time,
        normalization_members=len(keys),
        guard=gate,
        initial=initial,
        agreement=agreement,
        paired_compute_s=trial["compute_s"],
        paired_read_s=io["read_s"],
        training_forecast_read_s=[read, later],
        training_cases=ids,
        readers=2,
        train_updates=0,
    )


def trace_shapes(db, info):
    """On a CPU test node use the exact GPU Python environment, with no CUDA and no update.

    Only the abstract array specifications are expanded to a width of 16.
    """
    from pathlib import Path

    import jaxlib

    import jax_orchidee

    from . import objective, train

    require(jax.default_backend() == "cpu" and not os.getenv("SLURM_JOB_ID"), "free CPU trace only")
    require((jax.__version__, jaxlib.__version__) == ("0.4.38", "0.4.38"), "V100 stack changed")
    require(
        Path(jax_orchidee.__file__).resolve().parents[1] == Path(os.environ["ORCHIDEE_REPO_ROOT"]),
        "pinned physical source",
    )
    require(Path(train.__file__).resolve().parent == Path(__file__).resolve().parent, "overlay")
    cpu, norm = control()
    size = 16
    runner = engine.Engine(norm, size)
    require(cpu["initial"] == state_id(runner.initial), "seed/precision")
    key = cpu["binding"]["keys"][0]
    example, _ = db.sample(*key)
    ex = example._replace(initial=engine.model.begin(example.initial))

    def dummy(x):
        return jax.ShapeDtypeStruct((size, *x.shape), x.dtype)

    shaped = jax.tree.map(dummy, ex)
    state, (_, summary) = jax.eval_shape(
        runner.fn,
        runner.initial,
        runner.norm,
        shaped,
        jax.ShapeDtypeStruct((size,), np.bool_),
        np.float64(plan.LR),
        np.asarray(objective.WEIGHTS),
    )
    require(
        summary["prediction"].shape == (size, 5, 2)
        and summary["components"].shape == (size, 5)
        and state.weights.shape == (cpu["parameters"],)
        and state.first.dtype == np.float64,
        "update trace",
    )
    _, (final, annual) = jax.eval_shape(
        evaluate.Forecast(runner.norm, size).fn,
        runner.unpack(runner.initial.weights),
        runner.norm,
        shaped.site,
        shaped.initial,
        shaped.params,
        shaped.seed,
        shaped.days,
    )
    require(final.clock.shape == (size,) and annual[0].shape == (size, 5, 2), "forecast trace")
    info.update(
        mode="shape",
        matched_software=True,
        device_executed=False,
        example=key,
        width=size,
        completed_updates=0,
        parameter_shape=state.weights.shape,
        annual=annual[0].shape,
        components=summary["components"].shape,
        count=2,
        passed=2,
    )
