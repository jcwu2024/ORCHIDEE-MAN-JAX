"""Bounded, non-promotable D17 checks on authorized free compute nodes."""

import argparse
import os
import resource
import socket
import time
import traceback
from pathlib import Path

import jax

if not hasattr(jax, "enable_x64"):
    jax.enable_x64 = jax.experimental.enable_x64

from . import route, source
from .split import require

CASES = (("103.0-115.0", 1961), ("319.0-089.0", 1966), ("223.0-107.0", 1961), ("311.0-121.0", 2001))


def inputs(db):
    cases = []
    for site, first in CASES:
        start = time.perf_counter()
        try:
            ex, m = db.sample(site, first)
            m.update(
                size_bytes=sum(a.nbytes for a in jax.tree.leaves(ex)),
                read_s=time.perf_counter() - start,
                restart_shapes=[list(x.shape) for x in ex.initial[1:]],
            )
            cases.append(m)
            print(site, first, m["flags"], m["teacher_ledger_mm"], m["producer_water_peak"], m["swe_mm"], m["read_s"])
        except Exception as exc:
            traceback.print_exc()
            cases.append(dict(site=site, first=first, error=str(exc)))
    return dict(cases=cases, passed=sum("error" not in c for c in cases), count=len(cases))


def run_sample(db, info, home, t0):
    import numpy as np

    from ..d16.epoch import atomic, state_id
    from . import checkpoint, engine, plan, workflow

    def write_stage():
        info.update(elapsed_s=time.perf_counter() - t0, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        atomic(home / "progress.json", route.encode(info))

    device = jax.devices()[0]
    require(device.platform == info["mode"] and len(jax.devices()) == 1, "device")
    keys = CASES[:3]
    start = time.perf_counter()
    norm = workflow.normalization_file(home, db, keys)
    require(not norm["unsupported"], "sample coverage")
    info["normalization_s"] = time.perf_counter() - start
    size = 2
    runner = engine.Engine(norm["norm"], size)
    binding = workflow.identity(info["code"], device.device_kind, norm, keys, size, True)
    info.update(
        binding=binding,
        parameters=int(runner.initial.weights.size),
        initial=state_id(runner.initial),
        epochs=[],
        segments=[],
        count=6,
        passed=0,
    )
    write_stage()
    schedule = plan.start()
    state = runner.initial
    for epoch in range(2):
        rows = []
        for stop in (1, None) if not epoch else (None,):
            state, progress = workflow.execute(db, runner, home, binding, schedule, state, rows, stop_after=stop)
            resumed, restored, rr, meta = checkpoint.restore(home, binding, runner.initial)
            require(state_id(state) == state_id(resumed) and rr == rows and restored == schedule, "recovery")
            require(meta["final"] == (stop is None), "batch or epoch")
            state, schedule, rows = resumed, restored, rr
            info.update(build=runner.build, current=rows, restored=meta)
            info["segments"].append(progress)
            write_stage()
            require(all(r["accepted"] for r in rows), "sample rejected, see progress.json")
        info["epochs"].append(dict(schedule=schedule, rows=rows, progress=progress))
        info["passed"] += progress["counts"]["updated"]["windows"]
        schedule = plan.pilot_next(schedule, progress["actual_updates"])
        write_stage()
    require(int(state.step) == 4, "unexpected optimizer count")
    info["last_state"] = state_id(state)
    # The head is a numeric optimizer checkpoint, not a transferable pretrained model.
    first = info["epochs"][0]["rows"][0]
    info["first_mean"] = np.mean(first["components"], axis=0).tolist()
    remaining = 510 - (time.perf_counter() - t0)
    if remaining > 6 * max(r["compute_s"] for epoch in info["epochs"] for r in epoch["rows"]):
        info["first_groups"] = workflow.group_probe(
            db, runner, runner.initial, plan.order(keys, size, 0)[0], first["lr"]
        )
        write_stage()
    stats = device.memory_stats()
    if stats:
        info["device_peak"] = int(stats.get("peak_bytes_in_use", 0))
    info.pop("current", None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("input", "cpu", "gpu", "forward", "shape", "scale", "edge", "relay", "isolate", "segment", "transfer"),
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, choices=(2, 4, 8, 16, 32, 64), default=16)
    a = parser.parse_args()
    require(a.out.parent.resolve() == route.OUT and a.out.name not in ("", ".", ".."), "output")
    a.out.mkdir(exist_ok=False)
    info = dict(
        release=source.RELEASE,
        code=os.environ["ORCHIDEE_BENCH_GIT"],
        pilot=True,
        mode=a.mode,
        host=socket.gethostname(),
        jax=jax.__version__,
        x64=bool(jax.config.jax_enable_x64),
    )
    require(info["x64"], "precision")
    start = time.perf_counter()
    db = source.Source("train", readers=2 if a.mode in ("relay", "transfer") else 1)
    info["index_s"] = time.perf_counter() - start
    if a.mode == "input":
        info.update(inputs(db))
    elif a.mode == "scale":
        import json

        from . import device, scales, workflow
        from .split import sha

        cpu, _ = device.control()
        k = tuple(map(tuple, cpu["binding"]["keys"]))
        t = time.perf_counter()
        require(scales.scan(db, k, a.out, stride=1, stop=1) is None, "short stats prefix")
        cutoff = time.perf_counter()
        norm = workflow.normalization_file(a.out, db, k)
        mark = time.perf_counter()
        require(norm == workflow.normalization_file(a.out, db, k), "scale replay")
        require(sha(route.encode(norm)) == cpu["binding"]["stats"], "training normalization changed")
        # Same already-approved warning window, kept out of the 3-window calibration control.
        check = a.out / "warning"
        check.mkdir()
        old = workflow.normalize(db, CASES[3:])
        cost = time.perf_counter()
        fast = scales.scan(db, CASES[3:], check)
        require(route.encode(old) == route.encode(fast), "signed control normalization")
        info.update(
            count=4,
            passed=4,
            source_key=cpu["binding"]["stats"],
            prefix_s=cutoff - t,
            suffix_s=mark - cutoff,
            warning_full_s=cost - mark,
            warning_narrow_s=time.perf_counter() - cost,
            keys=k,
            trace=json.loads((a.out / "moments.json").read_bytes())["digest"],
            updates=0,
        )
    elif a.mode == "cpu":
        run_sample(db, info, a.out, start)
    else:
        from . import device

        if a.mode == "transfer":
            from . import transactions

            transactions.transfer_check(db, info, a.out)
        elif a.mode in ("isolate", "segment"):
            from . import transactions

            transactions.control(db, info, a.out, replay="nested" if a.mode == "isolate" else "segment73")
        elif a.mode == "forward":
            require(jax.default_backend() == "cpu", "single CPU check")
            device.forward(info)
        elif a.mode == "relay":
            device.relay(db, info, a.out)
        elif a.mode == "edge":
            require(jax.default_backend() == "cpu", "one free CPU")
            device.edge_pair(db, info)
        elif a.mode == "shape":
            device.trace_shapes(db, info)
        else:
            device.probe(db, info, a.out, start, a.width)
    info.update(wall_s=time.perf_counter() - start, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("sealed", route.write(a.out / "small.json", route.encode(info)))
    require(info["count"] == info["passed"], "incomplete check")


if __name__ == "__main__":
    main()
