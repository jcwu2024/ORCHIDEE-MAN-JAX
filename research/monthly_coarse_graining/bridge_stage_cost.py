"""Verify inputs, schedules and compute costs for B10 and B11, separately."""

import argparse
from math import fsum
from pathlib import Path
from statistics import fmean, median
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--experiment", choices=("pair", "conductance"), required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    args = options()
    psutil.Process().cpu_affinity([args.cpu])

# ruff: noqa: E402
from . import bridge_report
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def match(runs, fields):
    verify(len(runs) == 4, "four matched treatments")
    for k in (*fields, "runtime", "physics", "source", "initial", "arms"):
        verify(all(r[k] == runs[0][k] for r in runs), ("unmatched treatments", k))


def accumulated(r):
    """Account for interrupted, authenticated prefixes once per run."""
    total = [r["cpu_s"]]
    elapsed = [r["wall_s"]]
    peak = r["peak_mib"]
    history = set()
    while r.get("resume"):
        link = r["resume"]
        verify(link["report" if "report" in link else "run"] not in history, "cyclic resume")
        path = Path(link.get("folder", link.get("path")))
        digest = link.get("report", link.get("run"))
        history.add(digest)
        before = read_json(path / "run.json", digest)
        verify(
            not (path / "complete.json").exists()
            and not (path / "failure.json").exists()
            and before["cpu_s"] == link["cpu_s"]
            and before["wall_s"] == link["wall_s"]
            and before["completed"] < r["completed"]
            and before["source"] == r["source"]
            and before["initial"] == r["initial"],
            "invalid partial fit",
        )
        total.append(before["cpu_s"])
        elapsed.append(before["wall_s"])
        peak = max(peak, before["peak_mib"])
        r = before
    verify(min(total) >= 0 and min(elapsed) >= 0 and peak > 0, "invalid times")
    return dict(cpu_s=fsum(total), wall_s=fsum(elapsed), peak_mib=peak, resumed=len(history))


def append_run(rows, r, mode, seed, receipt, *, steps=0, days=0, work=0.0, clipped=0):
    totals = accumulated(r)
    verify(0 <= clipped <= steps and 0 <= work <= totals["cpu_s"], "work exceeds total")
    rows["runs"].append(
        dict(
            mode=mode,
            seed=seed,
            cpu=r["cpu"],
            **totals,
            steps=steps,
            days=days,
            updates_cpu_s=work,
            days_per_update_cpu_s=days / work if work else None,
            clipped=clipped,
            report=receipt,
        )
    )


def pair_epoch(entries, epoch, mode, seed):
    rows = [r for r in entries if r["epoch"] == epoch]
    verify(len(rows) == 58 and len({r["examples"][0]["key"][0] for r in rows}) == 58, "one update per station")
    years = sum(x["years"] for r in rows for x in r["examples"])
    verify(years == 2460, "one complete B10 epoch")
    return dict(
        mode=mode,
        seed=seed,
        epoch=epoch,
        steps=len(rows),
        days=365 * years,
        **{k: fmean(r[k] for r in rows) for k in ("loss", "original", "smooth_B", "smooth_D", "A", "B", "D", "update")},
        grad_median=median(r["norm"] for r in rows),
        max_gradient=max(r["norm"] for r in rows),
        clipped=sum(r["norm"] > 1 for r in rows),
        max_repeat=max(r["base_repeat"] for r in rows),
        max_balance=max(x["stats"][7] for r in rows for x in r["examples"]),
        reference_norm=fmean(r["cotangent_norm"] for r in rows),
        cpu_s=fsum(r["cpu_s"] for r in rows),
        wall_s=fsum(r["wall_s"] for r in rows),
        extra_forward_cpu_s=fsum(r["extra_forward"]["cpu_s"] for r in rows),
    )


def add_epochs(rows, r, mode, seed, receipt, epochs):
    verify(sum(e["steps"] for e in epochs) == r["completed"], "steps")
    append_run(
        rows,
        r,
        mode,
        seed,
        receipt,
        steps=r["completed"],
        days=sum(e["days"] for e in epochs),
        work=fsum(e["cpu_s"] for e in epochs),
        clipped=sum(e["clipped"] for e in epochs),
    )
    rows["epochs"].extend(epochs)


def pairs(root, mod, rows, ident):
    path = root / mod.BASE
    for seed in mod.SEEDS:
        records = []
        for mode in mod.MODES:
            folder = path / "fit" / mode / str(seed)
            r = mod.verify_fit(root, folder)
            verify(r["objective"] == mode and r["contract"]["seed"] == seed and r["runtime"] == ident, "B10 identity")
            add_epochs(
                rows,
                r,
                mode,
                seed,
                sha(folder / "run.json"),
                [pair_epoch(r["history"], i, mode, seed) for i in range(1, 5)],
            )
            records.append(r)
        match(records, ("network", "starting", "roster", "summary", "components"))
        common = records[0]["contract"]
        for key in ("years", "inputs", "schedule", "protocol", "control_report", "total_years", "rate", "batch"):
            verify(all(r["contract"][key] == common[key] for r in records), ("unmatched contract", key))
        for role in ("pilot", "control") if seed == 43 else ("control",):
            folder = path / role / str(seed)
            mark = read_json(folder / "complete.json")["run"]
            control = read_json(folder / "run.json", mark)
            verify(
                control["starting"] == records[0]["starting"]
                and control["source"] == records[0]["source"]
                and control["runtime"] == ident
                and (role == "pilot" or mark == common["control_report"]),
                "B10 control",
            )
            append_run(rows, control, role, seed, mark)
            for n, v in control["checks"].items():
                rows["checks"].append(
                    dict(
                        mode=role,
                        seed=seed,
                        years=n,
                        site=v["site"],
                        grouped_cpu_s=v["grouped"]["cpu_s"],
                        joint_cpu_s=v["joint"]["cpu_s"],
                        gradient=v["gradient"],
                        adam=v["adam"],
                        cotangent_norm=v["cotangent_norm"],
                        base_repeat=v["base_repeat"],
                        **{
                            "max_" + k: max(t[k] for t in v["arms"])
                            for k in ("daily", "loss", "parts", "stats", "gradient")
                        },
                        **{"delta_" + k: x for k, x in v["paired_errors"].items()},
                    )
                )
    verify(tuple(map(len, rows.values())) == (11, 32, 6), "B10 cost coverage")


def corrections(root, mod, rows, ident):
    path = root / mod.BASE
    cache, digest = mod.cache.sealed(path / "cache")
    append_run(rows, cache, "cache", None, digest)
    for seed in mod.b.SEEDS:
        pilot, stamp = mod.sealed(path / "pilot" / str(seed), "pilot", seed)
        append_run(rows, pilot, "pilot", seed, stamp)
        rows["checks"].extend(
            dict(
                mode=v["mode"],
                seed=seed,
                length=v["length"],
                cold_cpu_s=v["cold"]["cpu_s"],
                warm_cpu_s=v["warm"]["cpu_s"],
                grad_norm=v["stats"]["grad_norm"],
                **v["receipt"],
            )
            for v in pilot["trials"]
        )
        records = []
        for mode in mod.b.MODES:
            r, receipt = mod.verified(root, mode, seed)
            verify(r["runtime"] == ident and r["proposal"] == digest and r["pilot"] == stamp, "B11 identity")
            epochs = [
                dict(
                    mode=mode,
                    seed=seed,
                    **{k: v for k, v in e.items() if k not in ("checkpoint", "history", "stats")},
                    weights=e["checkpoint"]["weights"],
                    **e["stats"],
                )
                for e in r["epochs"]
            ]
            add_epochs(rows, r, mode, seed, receipt, epochs)
            records.append(r)
        match(records, ("protocol", "proposal", "pilot", "archive", "sites", "fields"))
        for group in zip(*(r["epochs"] for r in records), strict=True):
            for k in ("epoch", "order", "steps", "days", "length", "rate"):
                verify(all(e[k] == group[0][k] for e in group), ("changed B11 order", k))
    verify(tuple(map(len, rows.values())) == (11, 128, 10), "B11 cost coverage")


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    if args.experiment == "pair":
        from . import bridge_pair_fit as mod

        collect = pairs
        protocol = mod.PLAN_SHA
    else:
        from . import bridge_conductance_fit as mod

        collect = corrections
        protocol = mod.b.PROTOCOL
    names = (*mod.SOURCES, "bridge_report", "bridge_stage_cost")
    sources = scripts(names)
    rows = dict(runs=[], epochs=[], checks=[])
    collect(args.root, mod, rows, ident)
    verify(scripts(names) == sources and proc.cpu_affinity() == [args.cpu], "reader or processor changed")
    args.output.mkdir(exist_ok=False, parents=True)
    files = {
        k: bridge_report.save(args.output / f"BRIDGE_{args.experiment.upper()}_COST_{k.upper()}.tsv", v)
        for k, v in rows.items()
    }
    r = dict(
        **ids,
        experiment=args.experiment,
        runtime=ident,
        source=sources,
        protocol=protocol,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(files, r["cpu_s"], r["wall_s"], r["peak_mib"])


if __name__ == "__main__":
    run(args)
