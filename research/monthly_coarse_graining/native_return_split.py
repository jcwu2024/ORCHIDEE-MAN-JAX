"""One complete native return year per process, with a checked annual restart chain."""

import argparse
import os
import pickle
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .compact_audit import read_json, sha
from .delivery_capture import digest_state, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_run import SOURCES, read_start
from .memory_inputs import runtime
from .native_return import CASES, PHYSICS, reference_year, simulate, sources


def run(args):
    t, c = perf_counter(), process_time()
    source, bundle, manifest, _, fitted, deck, params = sources(args.root, args.site)
    first = manifest["start"]["year"]
    verify(first <= args.year < first + 6, "six-year experimental interval")
    native, _, baseline_dir = reference_year(source, args.site, args.year)
    native_flags = read_json(baseline_dir.parent / "run.json")["environment"]["XLA_FLAGS"]
    if native_flags is None:
        os.environ.pop("XLA_FLAGS", None)
    else:
        os.environ["XLA_FLAGS"] = native_flags
    proc, ident = runtime(args)
    current = identity(args)
    verify(current["physics"] == manifest["physics"] and ident["source_sha256"] == manifest["package"], "runtime")
    verify(sha(args.root / "configs/orchidee_man_250919.yaml") == manifest["config"], "configuration")
    arjv = native["arjv"]
    contract = dict(bundle=sha(bundle / "manifest.json"), physics=PHYSICS, params=params.tolist(), arjv=arjv)
    inverse = sha(source / "compact_20261219/daily/inverse/joint/Y3-s17-v2" / args.site / "run.json")
    file = args.output / "run.json"
    if args.year == first:
        state, _, clock, predecessor = read_start(bundle, manifest, None, contract)
        args.output.mkdir(parents=True, exist_ok=False)
        info = dict(
            **current,
            contract=contract,
            manifest=manifest,
            case=CASES[args.site],
            control=False,
            runtime=ident,
            environment={
                k: os.getenv(k)
                for k in ("PJRT_NPROC", "XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
            scripts=scripts((*SOURCES, "native_return", "fast_deck")),
            years={},
            inverse=inverse,
            inverse_archive=fitted["archive"],
            multipliers=fitted["diagnostics"]["q"],
            block=args.block,
            cpu_s=0.0,
            wall_s=0.0,
            peak_mib=0.0,
        )
    else:
        info = read_json(file)
        verify(
            not info.get("complete")
            and not info["control"]
            and info["contract"] == contract
            and info["manifest"] == manifest
            and info["inverse"] == inverse
            and info["inverse_archive"] == fitted["archive"]
            and info["block"] == args.block,
            "continuation contract",
        )
        verify(info["scripts"] == scripts((*SOURCES, "native_return", "fast_deck")), "simulation source")
        verify(list(info["years"]) == [str(y) for y in range(first, args.year)], "consecutive receipts")
        previous = args.output / str(args.year - 1)
        receipt = read_json(previous / "year.json", info["years"][str(args.year - 1)])
        verify(receipt["days"] == 365 and receipt["year"] == args.year - 1, "previous complete year")
        predecessor = sha(previous / "final.pkl")
        verify(predecessor == receipt["restart_sha256"], "restart file digest")
        # The original local run file is trusted. Verify its bytes before unpickling.
        state = pickle.loads((previous / "final.pkl").read_bytes())
        verify(digest_state(state) == receipt["last_state"], "restart state digest")
        clock = int(state.source_clock_runtime.last_applied_istp)
        verify(
            clock == receipt["last_clock"] == manifest["start"]["initial_clock"] + (args.year - first) * 365 * 48
            and int(state.tstep) == 17519,
            "restart clock",
        )
        for k in ("before_first_day", "after_first_day", "later_parameters"):
            np.testing.assert_array_equal(
                [receipt[k][name] for name in ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")], params
            )
            verify(receipt[k]["ARJV"] == arjv, "restart parameter readback")
    continuation = dict(
        command=sys.argv,
        python=sys.executable,
        source=sha(Path(__file__)),
        year=args.year,
        checkpoint=predecessor,
        state=digest_state(state),
        clock=clock,
        runtime=ident,
    )
    info.setdefault("annual_processes", []).append(continuation)
    write(file, info)
    _, row = simulate(args, source, manifest, params, deck, state, args.year, clock, predecessor, 365, arjv)
    info["years"][str(args.year)] = sha(args.output / str(args.year) / "year.json")
    continuation.update(
        receipt=info["years"][str(args.year)],
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    info["cpu_s"] += continuation["cpu_s"]
    info["wall_s"] += continuation["wall_s"]
    info["peak_mib"] = max(info["peak_mib"], continuation["peak_mib"])
    info["complete"] = args.year == first + 5
    write(file, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", choices=CASES, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--block", type=int, default=28)
    parser.set_defaults(control=False)
    run(parser.parse_args())
