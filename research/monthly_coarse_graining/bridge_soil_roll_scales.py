"""Apply the unchanged B8 response time reducer to the sealed B9 free rollouts."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
CPUS = (16, 18)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=CPUS, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_soil_archive as archive
from . import bridge_soil_roll_eval as roll_eval
from . import bridge_soil_roll_report as roll_report
from . import bridge_soil_scales as common
from . import bridge_trace as trace
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys(
        (
            *roll_eval.source_files(),
            "bridge_soil_report",
            "bridge_soil_roll_report",
            "bridge_humidity",
            "bridge_soil_scales",
            "bridge_soil_roll_scales",
        )
    )
)


def read_jobs(args, ident):
    physical, digest = archive.sealed(args.archive)
    verify(physical["runtime"] == ident, "B9 physical runtime")
    mapped = archive.arrays(args.archive, physical)
    for value in mapped.values():
        archive.close_mapping(value)
    inputs = args.root / archive.BASE / "roll/eval"
    jobs = roll_report.read_jobs(SimpleNamespace(root=args.root, input=inputs), physical, digest)
    verify(
        len(physical["sites"]) == archive.N_SITES
        and set(jobs) == {(mode, seed) for mode in roll_eval.MODES for seed in common.e.SEEDS},
        "B9 frozen evaluation grid",
    )
    return physical, digest, jobs


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.cpu in CPUS
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and args.archive.resolve() == (args.root / archive.BASE / "archive").resolve()
        and args.output.resolve() == (args.root / archive.BASE / "scales/b9").resolve(),
        "local read-only B9 analysis",
    )
    args.stage = "b9"
    physical, archive_sha, jobs = read_jobs(args, ident)
    code = scripts(SOURCES)
    stamps = {k: (args.archive / p["file"]).stat().st_mtime_ns for k, p in physical["files"].items()}
    result = dict(
        **ids,
        source=code,
        runtime=ident,
        stage=args.stage,
        protocol={f"{m}/{s}": r["protocol"] for (m, s), (_, r, _) in jobs.items()},
        archive=archive_sha,
        jobs={f"{m}/{s}": d for (m, s), (_, _, d) in jobs.items()},
        groups={k: list(v) for k, v in common.GROUPS.items()},
        segments={k: [v.start, v.stop] for k, v in common.SEGMENTS.items()},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    entries, attempts = [], []
    try:
        for index, site in enumerate(physical["sites"]):
            part, work = common.site_rows(args, index, physical, jobs)
            entries.extend(part)
            attempts.extend(work)
            if (index + 1) % 10 == 0 or index + 1 == len(physical["sites"]):
                print(args.stage, index + 1, site, round(process_time() - c, 2), flush=True)
        verify(
            len(attempts) == archive.N_SITES * len(jobs) * len(common.e.ARMS)
            and len({(r["mode"], r["seed"], r["site"], r["arm"]) for r in attempts}) == len(attempts),
            "all frozen B9 free attempts",
        )
        stations, summaries = common.summarize(entries)
        result["report_crosscheck"] = common.crosscheck_report(
            args.root / archive.BASE / "roll/report", entries, summaries, archive_sha, result["jobs"]
        )
        files = {}
        for name, rows in (
            ("attempts", attempts),
            ("entries", entries),
            ("stations", stations),
            ("summary", summaries),
        ):
            if rows:
                file = f"BRIDGE_SOIL_ROLL_SCALES_{name.upper()}.tsv"
                files[name] = dict(file=file, **common.audit.save(args.output / file, rows))
        verify(
            code == scripts(SOURCES)
            and sha(args.archive / "run.json") == archive_sha
            and all((args.archive / physical["files"][k]["file"]).stat().st_mtime_ns == v for k, v in stamps.items())
            and all(sha(folder / "run.json") == digest for folder, _, digest in jobs.values())
            and proc.cpu_affinity() == [args.cpu],
            "frozen B9 input or source changed",
        )
        result.update(
            files=files,
            checked_lit_arm_windows=len(entries) // len(common.SCALES),
            planned_attempts=len(attempts),
            failed_attempts=sum(r["status"] == "failed" for r in attempts),
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(args.output / "run.json", result)
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), **result))
        raise
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(args.stage, "complete", sha(args.output / "run.json"), result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(cli)
