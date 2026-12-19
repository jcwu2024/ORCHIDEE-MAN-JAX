"""Alternate two isolated public-driver processes on one CPU, outside compilation."""

import argparse
import json
import multiprocessing as mp
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, process_time

from .coupled_bare import installed, trained
from .delivery_capture import digest_state, prepare, read_inputs, sha, transition, verify
from .fit_water import scripts
from .memory_inputs import runtime


def worker(args, name, pipe):
    proc, ident = runtime(args)
    import jax

    path = args.trials / ("response-" + name) / "run.json"
    ref = json.loads(path.read_bytes())
    verify(ref["runtime"] == ident and ref["cpu"] == args.cpu, "runtime")
    initial, receipt, deck, _ = read_inputs(args.root, "359", ident)
    verify(receipt["checkpoint_sha256"] == ref["restart"] and receipt["forcing_sha256"] == ref["forcing"], "inputs")
    d = args.output / name
    d.mkdir()
    cfg, ctx, checks = prepare(args.root, d, receipt, deck, 1.0)
    baseline = ref["runs"]["100"]
    verify(all(v == baseline[k] for k, v in checks.items()), "deck")
    manifest = json.loads(Path(__file__).with_name("DECODER_EVIDENCE.json").read_bytes())
    fit = args.root / manifest["root"] / "bare"
    hook = installed(trained(fit, ref["variant"], ref["weights"])) if name == "learned" else nullcontext()
    with hook:
        first = transition(cfg, ctx, initial, 1963, 1)
        ctx = first.prepared_context
        verify(
            first.ready_for_day_end_state and digest_state(first.day_end_state) == baseline["rows"][0]["state_sha256"],
            "first day",
        )

        def trial():
            state = first.day_end_state
            start, cpu = perf_counter(), process_time()
            for day in range(2, 8):
                result = transition(cfg, ctx, state, 1963, day)
                verify(result.ready_for_day_end_state, day)
                state = result.day_end_state
            jax.block_until_ready((state.fields_by_component, result.daily_modelout.modelout.GPP_model))
            elapsed = (perf_counter() - start) * 1000, (process_time() - cpu) * 1000
            verify(digest_state(state) == baseline["rows"][-1]["state_sha256"], "end state")
            return elapsed

        trial()
        pipe.send(dict(source=sha(path.read_bytes()), warm_cpu_s=process_time()))
        while pipe.recv():
            pipe.send(trial())
        pipe.send(dict(cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20))


def run(args):
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    workers = {}
    records = {}
    try:
        for name in ("control", "learned"):
            local, remote = ctx.Pipe()
            p = ctx.Process(target=worker, args=(args, name, remote))
            p.start()
            remote.close()
            workers[name] = (p, local)
            records[name] = dict(**local.recv(), wall_ms=[], cpu_ms=[])
            print(name, "warm", records[name]["warm_cpu_s"], flush=True)
        for i in range(12):
            for name in list(workers)[:: 1 if i % 2 == 0 else -1]:
                conn = workers[name][1]
                conn.send(True)
                wall, cpu = conn.recv()
                records[name]["wall_ms"].append(wall)
                records[name]["cpu_ms"].append(cpu)
            print(i + 1, [round(v["wall_ms"][-1], 2) for v in records.values()], flush=True)
        for name, (p, conn) in workers.items():
            conn.send(False)
            records[name].update(conn.recv())
            p.join()
            verify(p.exitcode == 0, name)
    finally:
        for p, conn in workers.values():
            conn.close()
            if p.is_alive():
                p.terminate()
                p.join()

    import numpy as np

    stats = {}
    for key in ("wall_ms", "cpu_ms"):
        a, b = (np.array(r[key]) for r in records.values())
        stats[key] = {
            k: np.percentile(v, [10, 50, 90]).tolist()
            for k, v in (("control", a), ("learned", b), ("paired_speedup", a / b))
        }
    report = dict(
        command=sys.argv,
        cpu=args.cpu,
        records=records,
        p10_50_90=stats,
        wall_s=perf_counter() - start,
        cpu_s=sum(r["cpu_s"] for r in records.values()) + process_time(),
        peak_mib=max(r["peak_mib"] for r in records.values()),
        scripts=scripts(["coupled_timing", "coupled_bare", "delivery_capture", "bare_trial"]),
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "trials", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
