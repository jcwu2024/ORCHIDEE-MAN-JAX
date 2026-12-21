"""B12 audit of equal exposure, actual optimizer and control cost."""

import argparse
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_budget_fit as fit
from . import bridge_stage_cost as cost
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

b = fit.b


def check_group(rows):
    verify(tuple(r["mode"] for r in rows) == tuple(b.MODES), "B12 comparison roster")
    for k in (*fit.TIED, "pilot", "fields", "parameters", "learning_rate", "seed", "physics"):
        verify(all(r[k] == rows[0][k] for r in rows), ("B12 training mismatch", k))
    for match in zip(*(r["epochs"] for r in rows), strict=True):
        for k in ("epoch", "order", "length", "steps", "daily_exposures"):
            verify(all(x[k] == match[0][k] for x in match), ("B12 order mismatch", k))
    for r in rows:
        verify(
            len(r["epochs"]) == b.EPOCHS
            and sum(x["steps"] for x in r["epochs"]) == b.STEPS
            and sum(x["daily_exposures"] for x in r["epochs"]) == b.DAYS,
            "B12 exposure",
        )


def training_epoch(row):
    info = row["stats"]
    return dict(
        **{
            k: row[k]
            for k in ("epoch", "length", "steps", "cpu_s", "wall_s", "extraction_wall_s", "update_wall_s", "order")
        },
        days=row["daily_exposures"],
        weights=row["checkpoint"]["weights"],
        **{k: v for k, v in info.items() if k != "worst"},
        **{"worst_" + k: v for k, v in info["worst"].items()},
    )


def pilot_checks(rows, r):
    checks = {x["length"]: x["clock"] for x in r["builds"]}
    for trial in r["trials"]:
        c = checks[trial["length"]]
        rows.append(
            dict(
                seed=r["seed"],
                mode=trial["mode"],
                length=trial["length"],
                cpu_s=trial["warm"]["cpu_s"],
                wall_s=trial["warm"]["wall_s"],
                initial_norm=trial["stats"]["grad_norm"],
                previous=max(r["control"]["previous"].values()),
                first=max(r["control"]["first"].values()),
                mc_change=r["control"]["mc_difference"],
                annual_resets=c["resets"],
                roots=max(c["roots"].values()),
                ledger=c["balance"]["budget"],
                projection=c["balance"]["reference_max"],
                three_day_ad=r["gradient"]["ad"],
                three_day_max_error=max(x["abs_error"] for x in r["gradient"]["differences"]),
                **trial["receipt"],
            )
        )


def collect(root, ident):
    path = root / b.BASE
    rows = dict(runs=[], epochs=[], checks=[])
    for seed in b.SEEDS:
        pilot, pilot_sha = fit.sealed(path / "pilot" / str(seed), "pilot", seed)
        cost.append_run(rows, pilot, "pilot", seed, pilot_sha)
        rows["runs"][-1].update(peak_commit_mib=pilot["peak_commit_mib"])
        pilot_checks(rows["checks"], pilot)
        group = []
        for mode in b.MODES:
            r, digest = fit.verified(root, mode, seed)
            verify(r["runtime"] == ident and r["pilot"] == pilot_sha, "B12 fit and control")
            epochs = [dict(mode=mode, seed=seed, **training_epoch(row)) for row in r["epochs"]]
            cost.add_epochs(rows, r, mode, seed, digest, epochs)
            rows["runs"][-1].update(peak_commit_mib=r["peak_commit_mib"])
            group.append(r)
        check_group(group)
    verify(tuple(map(len, rows.values())) == (8, 72, 24), "B12 coverage")
    return rows


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    names = (*fit.SOURCES, "bridge_report", "bridge_stage_cost", "bridge_budget_cost")
    sources = scripts(names)
    rows = collect(args.root, ident)
    verify(proc.cpu_affinity() == [args.cpu] and sources == scripts(names), "changed B12 reader")
    verify(args.output.resolve().is_relative_to((args.root / b.BASE).resolve()), "B12 costs path")
    args.output.mkdir(exist_ok=False, parents=True)
    files = {
        k: cost.bridge_report.save(args.output / f"BRIDGE_BUDGET_COST_{k.upper()}.tsv", v) for k, v in rows.items()
    }
    record = dict(
        **ids,
        experiment="budget",
        runtime=ident,
        source=sources,
        protocol=b.PROTOCOL,
        files=files,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(files, record["cpu_s"], record["wall_s"], record["peak_mib"])


if __name__ == "__main__":
    run(cli)
