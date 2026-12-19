"""Paired timing of the original block and matched-boundary diagnostics."""

import argparse
import json
import pickle
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .delivery_capture import digest_state, prepare, read_inputs, sha, transition, verify
from .memory_inputs import runtime
from .paired_cost import paired
from .retained_joint import block, installed, state_comparison, summarize

VARIANTS = {
    "ordinary": (),
    "wrapper": (),
    "water_replay": ("water",),
    "water_heat_replay": ("water", "heat"),
    "water_exchange_energy_replay": ("water", "exchange", "energy"),
    "water_exchange_replay": ("water", "exchange"),
}


def run(args):
    start = time.perf_counter()
    proc, identity = runtime(args)
    import jax

    from jax_orchidee.driver import orchestration as d

    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.capture.read_bytes()
    tapes = pickle.loads(raw)
    report = json.loads(args.capture.with_name("run.json").read_bytes())
    initial, receipt, deck, reference = read_inputs(args.root, "359", identity)
    verify(report["forcing"] == receipt["forcing_sha256"] and report["checkpoint"] == receipt["checkpoint_sha256"],
           "tape provenance")
    verify(report["runtime"]["source_sha256"] == identity["source_sha256"], "physical source")
    verify(report["days"] == args.days, "tape length")
    cfg, context, checks = prepare(args.root, args.output, receipt, deck, 1.0)
    verify(checks == report["deck"], "tape deck")
    year = receipt["year"]
    result = transition(cfg, context, initial, year, 1)
    verify(result.ready_for_day_end_state, "day one")
    state = result.day_end_state
    first_hash = digest_state(state)
    verify(first_hash == digest_state(reference[1]) == report["first_state"], "tape start state")
    print("day-one verified", round(time.perf_counter() - start, 1), flush=True)
    ctx = result.prepared_context
    d.release_driver_jit_caches(year=year, boundary="joint comparison")
    inputs, options = block(cfg, ctx, state, year, args.days)
    jax.block_until_ready(inputs)
    calls = {}
    summaries = {}
    timings = {}
    base = None
    for name in args.variants:
        stages = VARIANTS[name]
        context = nullcontext() if name == "ordinary" else installed(tape=tapes, stages=stages)
        with context:
            t = time.perf_counter()
            exe, _ = d._paper_compiled_later_day_block_executable(cfg, **options)
            compile_s = time.perf_counter() - t
            calls[name] = lambda exe=exe: exe(*inputs)
            result = jax.block_until_ready(calls[name]())
            summary = summarize(result)
            state_path = args.output / (name + ".pkl")
            state_path.write_bytes(pickle.dumps(result[0], protocol=5))
            if name == "ordinary":
                base = result[0]
                capture_state = pickle.loads(args.capture.with_name("state.pkl").read_bytes())
                comparison = state_comparison(result, capture_state)
            else:
                comparison = state_comparison(result, base)
            if name == "wrapper":
                verify(summary == summaries["ordinary"]["result"], "no-change wrapper")
            summaries[name] = dict(
                replay=stages, compile_s=compile_s, result=summary,
                state_comparison=comparison, state_file=sha(state_path.read_bytes()),
                process_peak_mib=proc.memory_info().peak_wset / 2**20,
            )
            print(name, "compiled", round(compile_s, 2), comparison, flush=True)
            verify(proc.memory_info().peak_wset / 2**20 < 10240, "10 GiB memory limit")
            del result
        d.release_driver_jit_caches(year=year, boundary="after " + name)
        # Preserve the already-compiled executable through its Python owner.
        jax.block_until_ready(calls[name]())
        timings = paired(calls, args.repeats)
        print({k: round(v["median_ms"], 3) for k, v in timings.items()}, flush=True)
        # Write independent checkpoints so validated earlier variants are
        # retained if an additional compilation hits a resource constraint.
        partial = dict(
            command=sys.argv, runtime=identity, first_state=first_hash, deck=checks,
            checkpoint=receipt["checkpoint_sha256"], forcing=receipt["forcing_sha256"],
            cpu=args.cpu, affinity=proc.cpu_affinity(), year=year, days=args.days,
            tape_sha256=sha(raw), capture_sha256=sha(args.capture.with_name("run.json").read_bytes()),
            summaries=summaries, timings=timings, completed=list(calls),
            seconds=time.perf_counter() - start, process_cpu_s=time.process_time(),
            peak_mib=proc.memory_info().peak_wset / 2**20,
            scripts={x.name: sha(x.read_bytes()) for x in
                     (Path(__file__), Path(__file__).with_name("retained_joint.py"))},
        )
        (args.output / (name + ".json")).write_text(json.dumps(partial, indent=2, allow_nan=False), encoding="utf8")
    (args.output / "run.json").write_text(json.dumps(partial, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output", "capture"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--cpu", default=8, type=int)
    p.add_argument("--days", default=6, type=int, choices=range(1, 7))
    p.add_argument("--repeats", default=7, type=int)
    p.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    a = p.parse_args()
    if a.variants[0] != "ordinary":
        p.error("first variant must be ordinary")
    run(a)
