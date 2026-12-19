"""Build an independent callback-free live window to validate multi-day compilation.

Only the first and last packets are saved. The first is the hybrid's own
day-one state. No reference trajectories are read during forward prediction.
The local pickle is for repeatable diagnostics from this trusted checkout,
not a portable checkpoint interchange format.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter, process_time

from .coupled_horizon import initial_inputs, restore_weights
from .delivery_capture import prepare, row_for, sha, transition, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

LIVE = (
    "coupled_horizon",
    "coupled_horizon_adapter",
    "delivery_capture",
    "water_decoder",
    "water_ledger",
    "network_cost",
    "flux_replay",
    "causal_water",
    "decoder_weather",
    "hybrid_window",
)


def weights(folder, name):
    info = json.loads((folder / "run.json").read_bytes())
    trial = info["trials"][name]
    arm, seed = info["arm"], trial["seed"]
    verify(arm in ("direct", "feedback") and name == f"{arm}_{seed}_{trial['group']}", name)
    verify(not trial["failed_at"] and trial["updates"] == info["updates"], "incomplete fit")
    path = folder / (name + ".npz")
    return restore_weights(path, trial["final"], arm == "feedback", seed=seed), trial["final"], info["physics"]


def run(args):
    start = perf_counter()
    proc, ident = runtime(args)
    import jax

    from .coupled_horizon_adapter import installed

    verify(2 <= args.days <= 365 and args.vcmax_scale > 0, "invalid run")
    state, receipt, deck, origin = initial_inputs(args.root, args.site, ident)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cfg, context, checks = prepare(args.root, output, receipt, deck, args.vcmax_scale)
    report = dict(
        **identity(args),
        **origin,
        **checks,
        runtime=ident,
        scripts=scripts(LIVE),
        site=args.site,
        checkpoint=receipt["checkpoint_sha256"],
        forcing_sha=receipt["forcing_sha256"],
        year=receipt["year"],
        clock=receipt["initial_clock"],
        fit=str(args.fit.resolve()) if args.fit else None,
        name=args.name,
        vcmax_scale=args.vcmax_scale,
        days=args.days,
    )
    if args.fit:
        (p, norm), report["weights"], physics = weights(args.fit, args.name)
        verify(physics == report["physics"], "training physics")
    else:
        verify(args.name == "control", "fit required")
        p = norm = None
    rows = []
    times = []
    with installed(p, norm), (output / "days.jsonl").open("x", encoding="utf8") as log:
        for day in range(1, args.days + 1):
            t, c = perf_counter(), process_time()
            result = transition(cfg, context, state, receipt["year"], day)
            verify(result.ready_for_day_end_state, day)
            jax.block_until_ready(result.day_end_state.fields_by_component)
            times.append([perf_counter() - t, process_time() - c])
            row = row_for(day, result, state)
            verify(row["clock"] == receipt["initial_clock"] + day * 48, day)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            state = result.day_end_state
            if day == 1:
                context, first = result.prepared_context, state
            print("live", args.name, day, row["GPP"], times[-1], flush=True)
    # Immutable local artifact. The later block starts at this hybrid state
    # and is compared with the full public trajectory, including the last packet.
    bundle = pickle.dumps((cfg, context, first, state), protocol=5)
    (output / "window.pkl").write_bytes(bundle)
    report.update(
        packet_sha=sha(bundle),
        daily=sha((output / "days.jsonl").read_bytes()),
        times=times,
        wall_s=perf_counter() - start,
        cpu_s=process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("window", len(bundle), sha(bundle), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "output", "cache"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--site", choices=("109", "359"), required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--name", default="control")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--vcmax-scale", type=float, default=1.0)
    run(parser.parse_args())
