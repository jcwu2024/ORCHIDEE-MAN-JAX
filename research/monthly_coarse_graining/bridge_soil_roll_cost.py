"""Verify the six matched B9 schedules, pilots and per-window optimization histories."""

import argparse
from math import fsum
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    opts = options()
    psutil.Process().cpu_affinity([opts.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_report
from . import bridge_soil_roll_fit as train
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = train.SOURCES + ("bridge_report", "bridge_soil_roll_cost")


def matched(runs):
    verify(tuple(r["mode"] for r in runs) == train.roll.MODES, "incomplete or misordered group")
    for k in (
        "seed",
        "initial",
        "parent",
        "archive",
        "runtime",
        "source",
        "protocol",
        "pilot",
        "learning_rate",
        "sites",
        "arms",
        "fields",
    ):
        verify(all(r[k] == runs[0][k] for r in runs), ("unmatched B9", k))
    for group in zip(*(r["epochs"] for r in runs), strict=True):
        for k in ("epoch", "length", "steps", "daily_exposures", "order"):
            verify(all(e[k] == group[0][k] for e in group), ("different sample schedule", k))


def cost(r, digest):
    duration = fsum(e["cpu_s"] for e in r["epochs"])
    wall = fsum(e["wall_s"] for e in r["epochs"])
    days = sum(e["daily_exposures"] for e in r["epochs"])
    clipped = sum(e["stats"]["clipped"] for e in r["epochs"])
    verify(
        0 <= duration <= r["cpu_s"] and 0 <= wall <= r["wall_s"] and 0 <= clipped <= r["completed"], "cost denominator"
    )
    return dict(
        mode=r["mode"],
        seed=r["seed"],
        cpu=r["cpu"],
        cpu_s=r["cpu_s"],
        wall_s=r["wall_s"],
        epochs_cpu_s=duration,
        epochs_wall_s=wall,
        compile_cpu_s=fsum(b["compile"]["cpu_s"] for b in r["builds"]),
        peak_mib=r["peak_mib"],
        private_mib=r["private_mib"],
        steps=r["completed"],
        days=days,
        clipped=clipped,
        days_per_epoch_cpu_s=days / duration if duration else None,
        parent=r["parent"],
        initial_state=r["initial"],
        report=digest,
    )


def quantiles(values):
    verify(values.ndim == 1 and values.size and np.isfinite(values).all() and values.min() >= 0, "invalid gradient")
    return dict(
        zip(("grad_median", "grad_p95", "grad_p99"), np.quantile(values, [0.5, 0.95, 0.99]).tolist(), strict=True)
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    train.fit.archive.trace.batch_parents.check_runtime(args, ids)
    path = args.root / train.BASE
    sources = scripts(SOURCES)
    tables = dict(runs=[], epochs=[], trials=[])
    for seed in train.fit.day.SEEDS:
        pilot, proof = train.sealed(path / "pilot" / str(seed), "pilot", seed)
        verify(pilot["runtime"] == ident, "different runtime")
        tables["runs"].append(cost(pilot, proof))
        for t in pilot["trials"]:
            tables["trials"].append(
                dict(
                    seed=seed,
                    mode=t["mode"],
                    length=t["length"],
                    warm_cpu_s=t["warm"]["cpu_s"],
                    warm_wall_s=t["warm"]["wall_s"],
                    grad_norm=t["stats"]["grad_norm"],
                    **t["receipt"],
                )
            )
        records = []
        for mode in train.roll.MODES:
            r, digest = train.verified(args.root, mode, seed)
            records.append(r)
            tables["runs"].append(cost(r, digest))
            folder = path / "fit" / mode / str(seed)
            for e in r["epochs"]:
                a = train.fit.compact_package.read_npz(folder / f"updates{e['epoch']:02d}.npz", e["history"])["values"]
                tables["epochs"].append(
                    dict(
                        seed=seed,
                        mode=mode,
                        **{k: v for k, v in e.items() if k not in ("history", "stats", "checkpoint")},
                        **e["stats"],
                        **quantiles(a[:, -2]),
                        weights=e["checkpoint"]["weights"],
                    )
                )
        matched(records)
    verify(tuple(map(len, tables.values())) == (8, 48, 12) and sources == scripts(SOURCES), "incomplete readback")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        k: bridge_report.save(args.output / f"BRIDGE_SOIL_ROLL_TRAIN_{k.upper()}.tsv", rows)
        for k, rows in tables.items()
    }
    r = dict(
        **ids,
        runtime=ident,
        protocol=train.roll.PROTOCOL,
        source=sources,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(files, r["cpu_s"], r["wall_s"], r["peak_mib"])


if __name__ == "__main__":
    run(opts)
