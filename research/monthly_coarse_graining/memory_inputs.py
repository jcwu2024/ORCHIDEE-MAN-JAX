"""Rebuild month boundaries and preserve verified packets for local interventions."""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

from .delivery_capture import prepare, read_inputs, row_for, sha, transition, verify
from .paired_cost import pin

HISTORY = (100, 110, 90)


def runtime(args):
    proc = pin(args.cpu)
    args.cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(ORCHIDEE_REPO_ROOT=str(args.root), JAX_COMPILATION_CACHE_DIR=str(args.cache.resolve()))
    from jax_orchidee.runners.run_identity import runtime_identity

    ident = runtime_identity()
    verify(ident["backend"] == "cpu" and ident["x64"] and proc.cpu_affinity() == [args.cpu], "CPU")
    return proc, ident


def original(delivery, pct):
    path = delivery / "control" / "109" / str(pct)
    info = json.loads((path / "run.json").read_bytes())
    data = (path / "daily.jsonl").read_bytes()
    verify(sha(data) == info["daily_sha256"], "original ledger")
    return info, [json.loads(r) for r in data.splitlines()]


def run(args):
    start = time.perf_counter()
    proc, ident = runtime(args)
    initial, receipt, deck, _ = read_inputs(args.root, "109", ident)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(
        runtime=ident,
        command=sys.argv,
        checkpoint=receipt["checkpoint_sha256"],
        source=sha(Path(__file__).read_bytes()),
        arms={},
    )
    for pct in HISTORY:
        dest = args.output / str(pct)
        dest.mkdir()
        cfg, ctx, details = prepare(args.root, dest, receipt, deck, pct / 100)
        ref, rows = original(args.delivery, pct)
        verify(
            details["deck_sha256"] == ref["deck_sha256"] and receipt["checkpoint_sha256"] == ref["checkpoint_sha256"],
            "identity",
        )
        details.update(ledger=ref["daily_sha256"], packets={})
        state = initial
        for d in range(1, 91):
            result = transition(cfg, ctx, state, 1962, d)
            verify(result.ready_for_day_end_state and row_for(d, result, state) == rows[d - 1], (pct, d))
            if d == 1:
                ctx = result.prepared_context
            state = result.day_end_state
            if d in (1, 31, 59, 90):
                blob = pickle.dumps(state, protocol=5)
                (dest / f"d{d}.pkl").write_bytes(blob)
                details["packets"][d] = sha(blob)
                print(pct, d, round(time.process_time(), 2), flush=True)
        info["arms"][pct] = details
    info.update(
        cpu_s=time.process_time(), seconds=time.perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")


def parser():
    p = argparse.ArgumentParser()
    for key in ("root", "cache", "delivery", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=2)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
