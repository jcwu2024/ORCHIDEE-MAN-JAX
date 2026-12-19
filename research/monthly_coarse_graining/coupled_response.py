"""Uninstrumented paper driver response to VCMAX25 and repeated warm forward days."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, process_time

from .coupled_bare import installed, trained
from .delivery_capture import digest_state, prepare, read_inputs, row_for, sha, transition, verify
from .fit_water import scripts
from .memory_inputs import runtime


def benchmark(config, ctx, day1, target):
    """Repeat days 2-7, including public driver overhead and final synchronization."""
    import jax
    import numpy as np

    def trial():
        state = day1
        for day in range(2, 8):
            result = transition(config, ctx, state, 1963, day)
            verify(result.ready_for_day_end_state, day)
            state = result.day_end_state
        jax.block_until_ready((state.fields_by_component, result.daily_modelout.modelout.GPP_model))
        return state

    verify(digest_state(trial()) == target, "warm-up state")
    wall, cpu = [], []
    for _ in range(11):
        t, c = perf_counter(), process_time()
        final = trial()
        wall.append((perf_counter() - t) * 1000)
        cpu.append((process_time() - c) * 1000)
        verify(digest_state(final) == target, "repeated state")
    return dict(
        wall_ms=wall,
        cpu_ms=cpu,
        wall_p10_50_90=np.percentile(wall, [10, 50, 90]).tolist(),
        mean_cpu_ms=float(np.mean(cpu)),
    )


def run(args):
    start = perf_counter()
    proc, ident = runtime(args)
    import jax

    initial, receipt, deck, _ = read_inputs(args.root, "359", ident)
    evidence = json.loads(Path(__file__).with_name("DECODER_EVIDENCE.json").read_bytes())
    folder = args.root / evidence["root"] / "bare"
    meta = (folder / "run.json").read_bytes()
    verify(sha(meta) == next(r[3] for r in evidence["records"] if r[0] == "bare"), "training manifest")
    key = "paired_post_pen_17"
    digest = json.loads(meta)["records"][key]["checkpoint"] if args.learned else None
    hook = installed(trained(folder, key, digest)) if args.learned else nullcontext()
    report = dict(
        command=sys.argv,
        cpu=args.cpu,
        runtime=ident,
        weights=digest,
        variant=key if args.learned else "control",
        scripts=scripts(["coupled_response", "coupled_bare", "delivery_capture", "bare_trial"]),
        site=receipt["site"],
        year=receipt["year"],
        forcing=receipt["forcing_sha256"],
        restart=receipt["checkpoint_sha256"],
        runs={},
    )
    args.output.mkdir(exist_ok=False, parents=True)
    with hook:
        for pct in (100, 110, 90):
            path = args.output / str(pct)
            path.mkdir()
            cfg, ctx, checks = prepare(args.root, path, receipt, deck, pct / 100)
            source = args.root / "outputs/research/monthly_coarse_graining/delivery_20261217/control/359" / str(pct)
            ref = json.loads((source / "run.json").read_bytes())
            for k, v in checks.items():
                verify(v == ref[k], (pct, k))
            verify(
                ref["forcing_sha256"] == report["forcing"] and ref["checkpoint_sha256"] == report["restart"], "inputs"
            )
            blob = (source / "daily.jsonl").read_bytes()
            verify(sha(blob) == ref["daily_sha256"], "control hash")
            rows = [json.loads(x) for x in blob.splitlines()]
            state = initial
            daily = []
            for day in range(1, 8):
                result = transition(cfg, ctx, state, 1963, day)
                verify(result.ready_for_day_end_state, day)
                if day == 1:
                    ctx, day1 = result.prepared_context, result.day_end_state
                jax.block_until_ready(result.day_end_state.fields_by_component)
                row = row_for(day, result, state)
                verify(row["clock"] == receipt["initial_clock"] + day * 48, day)
                if not args.learned:
                    verify(row == rows[day - 1], ("control mismatch", pct, day))
                daily.append(row)
                state = result.day_end_state
            report["runs"][pct] = dict(**checks, reference=sha(blob), rows=daily)
            print(pct, "GPP", sum(r["GPP"] for r in daily), "CPU", process_time(), flush=True)
            if pct == 100:
                report["timing"] = benchmark(cfg, ctx, day1, daily[-1]["state_sha256"])
    report.update(cpu_s=process_time(), wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "cache", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--learned", action="store_true")
    run(parser.parse_args())
