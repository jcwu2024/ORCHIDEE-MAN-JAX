"""B20 original-window controls and the six matched rain training costs."""

import argparse
import os
from math import fsum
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


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_lag_cost as ledger
from . import bridge_rain_fit as fit
from . import bridge_report
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
SOURCES = tuple(
    dict.fromkeys((*fit.SOURCES, "bridge_report", "bridge_stage_cost", "bridge_lag_cost", "bridge_rain_cost"))
)
WINDOWS = ledger.WINDOWS


def names(row):
    """B17 and B20 are paired runs with the same epochs, compilation phases and resume format."""
    return {key.replace("lag_", "rain_"): value for key, value in row.items()}


def checks(control, mode, seed):
    segment = control["segment"]
    adapted = dict(control, segment=dict(segment, lag_norm=segment["rain_norm"]))
    rows = [names(r) for r in ledger.checks(adapted, mode, seed)]
    rows[0].update(segment_input_error=segment["input_error"], segment_steps=segment["steps"])
    return rows


def collect(root, ident):
    data, proof, processes = dict(runs=[], epochs=[], checks=[]), {}, {}
    for seed in fit.SEEDS:
        models = []
        for mode in fit.MODES:
            path = fit.location(root, "fit", mode, seed)
            record = fit.verify_fit(root, path)
            receipt = sha(path / "run.json")
            contract = record["contract"]
            control_stamp = contract["control_report"]
            control_path = fit.location(root, "control", mode, seed)
            control = read_json(control_path / "run.json", control_stamp)
            checkpoint = control["checkpoints"]["0"]
            verify(
                read_json(path / "complete.json") == dict(run=receipt, updates=232)
                and read_json(control_path / "complete.json") == dict(run=control_stamp)
                and not (control_path / "failure.json").exists()
                and control["control"] is True
                and record["control"] is False
                and record["feedback"] == control["feedback"] == mode
                and record["contract"]["seed"] == control["contract"]["seed"] == seed
                and control["runtime"] == record["runtime"] == ident
                and control["source"] == record["source"]
                and control["network"] == record["network"]
                and control["parameters"] == record["parameters"] == 37704
                and control["starting"] == record["starting"]
                and control["contract"]["protocol"] == contract["protocol"] == fit.PLAN_SHA
                and control["contract"]["joint"] == contract["joint"] == fit.JOINT[seed]
                and dict(sha=checkpoint["sha"], optimizer_sha=checkpoint["optimizer_sha"]) == record["initial"],
                "B20 control and final continuation identity",
            )
            ledger.proof_path(proof, root / fit.pair.BASE / "fit/joint" / str(seed) / "run.json", contract["joint"])
            ledger.add_run(
                data, proof, processes, control_path, control, control_stamp, "control", mode, seed, control_stamp
            )
            ledger.add_run(data, proof, processes, path, record, receipt, "fit", mode, seed, control_stamp)
            data["checks"].extend(checks(control, mode, seed))
            models.append(record)
        verify(len(models) == 3, "B20 three modes")
        first = models[0]
        for other in models[1:]:
            verify(
                all(first[k] == other[k] for k in ("roster", "starting", "initial", "arms", "rate", "batch", "epochs"))
                and all(
                    first["contract"][k] == other["contract"][k]
                    for k in ("schedule", "years", "inputs", "coefficients", "joint", "total_years")
                ),
                "B20 matched rain training and initial weights",
            )
    verify(tuple(map(len, data.values())) == (12, 24, 12), "B20 complete cost grid")
    data["runs"] = [names(r) for r in data["runs"]]
    return data, proof, {k: [names(r) for r in rows] for k, rows in processes.items()}


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == (args.root / fit.BASE / "cost").resolve()
        and not args.output.exists()
        and sha(fit.PLAN) == fit.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B20 cost scope or numeric environment",
    )
    source = scripts(SOURCES)
    rows, proof, processes = collect(args.root, ident)
    verify(
        scripts(SOURCES) == source and all(sha(Path(p)) == digest for p, digest in proof.items()),
        "B20 cost source or saved receipt changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        key: bridge_report.save(args.output / f"BRIDGE_RAIN_COST_{key.upper()}.tsv", values)
        for key, values in rows.items()
    }
    totals = {}
    for phase in ("control", "fit"):
        values = [r for r in rows["runs"] if r["phase"] == phase]
        totals[phase] = dict(
            runs=len(values),
            steps=sum(r["steps"] for r in values),
            days=sum(r["days"] for r in values),
            cpu_s=fsum(r["cpu_s"] for r in values),
            wall_s=fsum(r["wall_s"] for r in values),
            peak_mib=max(r["peak_mib"] for r in values),
            build_cpu_s=fsum(r["build_cpu_s"] for r in values),
        )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=fit.PLAN_SHA,
        inputs=proof,
        processes=processes,
        totals=totals,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(totals, files, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
