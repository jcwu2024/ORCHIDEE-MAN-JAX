"""B9 evaluation using the unchanged B8b fixed-canopy rollout kernel."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
MODES = ("daily", "roll", "paired")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", choices=(43, 71), type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax

from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_soil_roll as roll
from . import bridge_soil_roll_fit as fit
from . import bridge_trace as trace
from . import root_replay as replay
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = e.require


def source_files():
    return tuple(dict.fromkeys((*e.source_files(), *fit.SOURCES, "bridge_soil_roll_eval")))


def sealed(folder):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["protocol"] == roll.PROTOCOL == sha(roll.PLAN) and r["source"] == scripts(source_files()),
        "B9 evaluation source",
    )
    require(
        r["mode"] in MODES
        and r["seed"] in e.SEEDS
        and tuple(r["conditions"]) == tuple(e.CONDITIONS)
        and tuple(r["arms"]) == e.ARMS,
        "B9 evaluation identity",
    )
    require(r["sites"] == list(r["receipts"]) and len(r["sites"]) == (1 if r["pilot"] else 58), "B9 evaluation roster")
    require(
        seal
        == dict(
            run=seal["run"],
            sites=len(r["sites"]),
            attempts=len(r["sites"]) * len(e.CONDITIONS) * len(e.ARMS),
            successes=r["successes"],
            failures=r["failures"],
        ),
        "B9 evaluation completion",
    )
    require(r["successes"] + r["failures"] == seal["attempts"], "B9 attempt denominator")
    return r, seal["run"]


def run(args):
    start, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(
        all(os.getenv(k) == v for k, v in ENV.items())
        and float(replay.PCENT) == e.PCENT
        and sha(e.day.PLAN) == e.PROTOCOL
        and sha(roll.PLAN) == roll.PROTOCOL,
        "B9 runtime/domain",
    )
    require(args.output.resolve().is_relative_to((args.root / fit.BASE).resolve()), "B9 output")
    record, digest = archive.sealed(args.archive)
    require(record["runtime"] == ident and tuple(record["arms"]) == e.ARMS, "archive identity")
    mapped = archive.arrays(args.archive, record)
    for value in mapped.values():
        value._mmap.close()
    del mapped
    archive_time = process_time() - start
    stamps = {k: (args.archive / v["file"]).stat().st_mtime_ns for k, v in record["files"].items()}
    path = args.root / fit.BASE / "fit" / args.mode / str(args.seed)
    meta, fit_digest = fit.verified(args.root, args.mode, args.seed)
    require(
        meta["archive"] == digest
        and meta["runtime"] == ident
        and meta["sites"] == record["sites"]
        and meta["arms"] == record["arms"],
        "fit/archive identity",
    )
    p, norm = jax.device_put((fit.restore(path, meta), e.day.normalization(record)))
    sites = [e.PILOT_SITE] if args.pilot else record["sites"]
    builds = {}
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=scripts(source_files()),
        protocol=roll.PROTOCOL,
        mode=args.mode,
        seed=args.seed,
        pilot=args.pilot,
        archive=digest,
        archive_folder=str(args.archive),
        checkpoint=dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
        sites=sites,
        arms=list(e.ARMS),
        conditions=list(e.CONDITIONS),
        builds=builds,
        archive_check_cpu_s=archive_time,
        receipts={},
        successes=0,
        failures=0,
    )
    encoder = e.Kernel(e.net.encode, "weather", builds)
    model = e.Kernel(e.rollout, "daily_scan", builds)
    one = e.Kernel(e.single, "single_day", builds)
    args.output.mkdir(parents=True, exist_ok=False)
    for site in sites:
        c, wall = process_time(), perf_counter()
        folder = args.output / site
        folder.mkdir()
        ref = record["receipts"][site]
        try:
            payload = e.read_site(args.archive, record, record["sites"].index(site))
            prediction = e.new_site(p, norm, payload, folder, True, encoder, model, one)
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            prediction = dict(
                conditions={k: {arm: dict(status="failed", reason=repr(exc)) for arm in e.ARMS} for k in e.CONDITIONS},
                pairs=[],
            )
            print("failed site", site, repr(exc), flush=True)
        ticket = dict(
            site=site,
            case=ref["case"],
            teacher=ref["report"],
            reference=ref["reference"],
            **prediction,
            cpu_s=process_time() - c,
            wall_s=perf_counter() - wall,
        )
        for condition in e.CONDITIONS:
            require(tuple(ticket["conditions"][condition]) == e.ARMS, "arm attempts")
            for attempt in ticket["conditions"][condition].values():
                result["successes" if attempt["status"] == "ok" else "failures"] += 1
        write(folder / "site.json", ticket)
        result["receipts"][site] = sha(folder / "site.json")
        result.update(
            cpu_s=process_time() - start, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        require(proc.cpu_affinity() == [args.cpu], "CPU affinity")
        write(args.output / "run.json", result)
        print(
            args.mode,
            args.seed,
            len(result["receipts"]),
            site,
            result["successes"],
            result["failures"],
            round(ticket["cpu_s"], 2),
            round(result["cpu_s"], 2),
            flush=True,
        )
    require(
        scripts(source_files()) == result["source"]
        and sha(path / "run.json") == fit_digest
        and sha(args.archive / "run.json") == digest
        and all((args.archive / record["files"][k]["file"]).stat().st_mtime_ns == stamp for k, stamp in stamps.items()),
        "B9 input/source changed",
    )
    write(
        args.output / "complete.json",
        dict(
            run=sha(args.output / "run.json"),
            sites=len(sites),
            attempts=len(sites) * len(e.CONDITIONS) * len(e.ARMS),
            successes=result["successes"],
            failures=result["failures"],
        ),
    )
    print("complete", sealed(args.output)[1], result["cpu_s"], result["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
