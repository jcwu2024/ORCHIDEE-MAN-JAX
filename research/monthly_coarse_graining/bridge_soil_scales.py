"""Post hoc time aggregation of fixed-canopy water-supply parameter responses."""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
CPU = 20


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--stage", choices=("b8", "b9"), required=True)
    parser.add_argument("--cpu", type=int, choices=(CPU,), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_humidity as time_scale
from . import bridge_report as audit
from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_soil_report as report
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEGMENTS = {"early": e.WINDOWS["early"], "late": e.WINDOWS["late"]}
SCALES = ("step", "day", "month", "year", "period")
FIELDS = time_scale.MOMENTS
GROUPS = dict(
    all=e.ARMS[1:],
    vcmax=("vc90", "vc110"),
    slow=("slow_minus", "slow_plus"),
    **{arm: (arm,) for arm in e.ARMS[1:]},
)


def arm_rows(key, target, pred, target_base, pred_base, light):
    """Use the historical emitting-step mask and the established time reducer."""
    verify(
        all(x.shape == (e.DAYS, 48) for x in (target, pred, target_base, pred_base, light)) and light.dtype == bool,
        "six-year step-end response coordinates",
    )
    observed = target - target_base
    simulated = pred - pred_base
    reference = {
        row["window"]: row
        for row in e.change_rows(key, target, pred, target_base, pred_base, light)
        if row["period"] == "lit" and row["window"] in SEGMENTS
    }
    result = []
    for name, cut in SEGMENTS.items():
        base = dict(**key, segment=name)
        mask = light[cut]
        if mask.any():
            part = time_scale.multiscale(base, "supply", observed[cut], simulated[cut], mask)
        else:
            part = [
                dict(**base, variable="supply", window=scale, steps=0, windows=0, **{k: None for k in FIELDS})
                for scale in SCALES
            ]
        verify(tuple(x["window"] for x in part) == SCALES, "five temporal aggregations")
        step = part[0]
        verify(step["steps"] == step["windows"] == reference[name]["count"], "original lit denominator")
        for field in FIELDS:
            audit.close(step[field], reference[name][field], (key, name, field))
        result.extend(part)
    return result


def summarize(entries):
    """Each admitted response arm gets equal weight inside its station."""
    per_site = defaultdict(dict)
    dimensions = ("stage", "mode", "seed", "segment", "window")
    for row in entries:
        key = tuple(row[k] for k in (*dimensions, "site"))
        verify(row["arm"] not in per_site[key], "duplicate response arm")
        per_site[key][row["arm"]] = row
    stations = []
    for key, arms in per_site.items():
        for name, selected in GROUPS.items():
            if any(arm not in arms or not arms[arm]["steps"] for arm in selected):
                continue
            rows = [arms[arm] for arm in selected]
            verify(len({r["steps"] for r in rows}) == len({r["windows"] for r in rows}) == 1, "paired weather")
            values = {k: mean(r[k] for r in rows) for k in FIELDS}
            direction = [bool(np.sign(r["physical"]) == np.sign(r["predicted"])) for r in rows]
            stations.append(
                dict(
                    zip((*dimensions, "site"), key, strict=True),
                    group=name,
                    arms=len(rows),
                    steps=sum(r["steps"] for r in rows),
                    windows=sum(r["windows"] for r in rows),
                    **values,
                    same_mean_direction=sum(direction),
                    better_zero=int(values["error_abs"] < values["physical_abs"]),
                    worse_zero=int(values["error_abs"] > values["physical_abs"]),
                    tied_zero=int(values["error_abs"] == values["physical_abs"]),
                )
            )
    grouped = defaultdict(list)
    for row in stations:
        grouped[tuple(row[k] for k in (*dimensions, "group"))].append(row)
    summaries = []
    for key, rows in grouped.items():
        values = {k: mean(r[k] for r in rows) for k in FIELDS}
        counts = {
            k: sum(r[k] for r in rows)
            for k in (
                "arms",
                "steps",
                "windows",
                "same_mean_direction",
                "better_zero",
                "worse_zero",
                "tied_zero",
            )
        }
        verify(counts["better_zero"] + counts["worse_zero"] + counts["tied_zero"] == len(rows), "zero baseline count")
        summaries.append(
            dict(
                zip((*dimensions, "group"), key, strict=True),
                planned_sites=archive.N_SITES,
                sites=len(rows),
                **counts,
                **values,
                error_over_zero=values["error_abs"] / values["physical_abs"] if values["physical_abs"] else None,
            )
        )
    order = {k: i for i, k in enumerate(GROUPS)}
    summaries.sort(
        key=lambda r: (r["stage"], r["mode"], r["seed"], r["segment"], SCALES.index(r["window"]), order[r["group"]])
    )
    return stations, summaries


def crosscheck_report(path, entries, summaries, archive_sha, jobs):
    """Independently match the archived evaluation's half-hour and station primary scores."""
    marker = read_json(path / "complete.json")
    previous = read_json(path / "run.json", marker["run"])
    verify(
        previous["archive"] == archive_sha
        and {k: v["report"] for k, v in previous["jobs"].items()} == jobs
        and previous["source"] == scripts(tuple(previous["source"])),
        "sealed report input or source",
    )

    def read_table(file, key):
        proof = previous["files"][key]
        audit.checked(file, proof["sha"])
        with file.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        verify(len(rows) == proof["count"], (key, "report table count"))
        return rows

    response = read_table(path / "response_entries.tsv", "response_entries")
    old = {
        (r["mode"], int(r["seed"]), r["site"], r["arm"], r["window"]): r
        for r in response
        if r["condition"] == "free" and r["period"] == "lit" and r["window"] in SEGMENTS
    }
    step = {(r["mode"], r["seed"], r["site"], r["arm"], r["segment"]): r for r in entries if r["window"] == "step"}
    verify(set(step) == set(old), "archived response denominator")
    max_delta = 0.0
    for k, row in step.items():
        saved = old[k]
        verify(row["steps"] == int(saved["count"]), (k, "report lit count"))
        for field in FIELDS:
            v = float(saved[field]) if saved[field] else None
            audit.close(row[field], v, (k, field))
            if v is not None:
                max_delta = max(max_delta, abs(row[field] - v))
    (pairs_file,) = sorted(path.glob("*_PAIRS.tsv"))
    pairs = read_table(pairs_file, "pairs")
    references = {
        (r["mode"], int(r["seed"]), r["window"]): r
        for r in pairs
        if r["condition"] == "free"
        and r["reference"] == "zero_response"
        and r["metric"] == "response"
        and r["window"] in SEGMENTS
    }
    current = {
        (r["mode"], r["seed"], r["segment"]): r for r in summaries if r["group"] == "all" and r["window"] == "step"
    }
    verify(set(current) == set(references), "station primary denominator")
    for k, row in current.items():
        saved = references[k]
        audit.close(row["error_abs"], float(saved["estimate"]), (k, "station MAE"))
        audit.close(row["physical_abs"], float(saved["baseline"]), (k, "zero MAE"))
        verify(
            (row["sites"], row["better_zero"], row["worse_zero"], row["tied_zero"])
            == tuple(int(saved[k]) for k in ("common", "lower", "higher", "equal")),
            (k, "station zero comparison"),
        )
    return dict(
        report=marker["run"],
        response_entries=previous["files"]["response_entries"]["sha"],
        pairs=previous["files"]["pairs"]["sha"],
        arm_windows=len(step),
        station_primary=len(current),
        max_abs_table_difference=max_delta,
    )


def stage_jobs(args):
    """Bind the already admitted evaluation jobs. No model is run here."""
    if args.stage == "b8":
        inputs = args.root / archive.BASE / "eval"
        physical, digest, jobs = report.read_jobs(args.root, args.archive, inputs)
        source_files = e.source_files() + ("bridge_soil_report",)
    else:
        from . import bridge_soil_roll_report as roll_report

        inputs = args.root / archive.BASE / "roll/eval"
        physical, digest, jobs = roll_report.read_jobs(args.root, args.archive, inputs)
        source_files = (*e.source_files(), "bridge_soil_roll_eval", "bridge_soil_roll_report")
    return physical, digest, jobs, tuple(dict.fromkeys((*source_files, "bridge_humidity", "bridge_soil_scales")))


def site_rows(args, index, physical, jobs):
    site = physical["sites"][index]
    original = physical["receipts"][site]
    payload = e.read_site(args.archive, physical, index)
    # Apply the optical lag on the continuous six-year sequence, before either
    # calendar slice. In particular 1966-12-31 still sees 1967-01-01.
    light = e.next_light(payload["swdown"])
    entries, attempts = [], []
    for (mode, seed), (folder, run, _) in jobs.items():
        ticket = read_json(folder / site / "site.json", run["receipts"][site])
        verify(
            ticket["site"] == site
            and ticket["case"] == original["case"]
            and ticket["teacher"] == original["report"]
            and ticket["reference"] == original["reference"]
            and tuple(ticket["conditions"]) == tuple(run["conditions"])
            and tuple(ticket["conditions"]["free"]) == e.ARMS,
            (mode, seed, site, "free provenance"),
        )
        base = None
        for i, arm in enumerate(e.ARMS):
            attempt = ticket["conditions"]["free"][arm]
            key = dict(stage=args.stage, mode=mode, seed=seed, site=site, arm=arm)
            attempts.append(dict(**key, status=attempt["status"], reason=attempt.get("reason")))
            if attempt["status"] == "failed":
                verify(attempt["reason"], (key, "missing failure reason"))
                continue
            verify(attempt["status"] == "ok" and attempt["raw"]["file"] == f"free-{arm}.npz", "free attempt")
            report.validate_control(attempt["checks"])
            target = e.site_target(payload, i)
            predicted = report.checked_payload(folder / site, attempt["raw"], target, old=mode == "old")
            if arm == "base":
                base = predicted["h"]
            elif base is not None:
                entries.extend(arm_rows(key, target.h, predicted["h"], payload["h"][0], base, light))
    return entries, attempts


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.cpu == CPU
        and proc.cpu_affinity() == [CPU]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and args.archive.resolve() == (args.root / archive.BASE / "archive").resolve()
        and args.output.resolve() == (args.root / archive.BASE / "scales" / args.stage).resolve(),
        "local read-only B8/B9 analysis",
    )
    physical, archive_sha, jobs, sources = stage_jobs(args)
    code = scripts(sources)
    verify(len(physical["sites"]) == archive.N_SITES and len(jobs) == 6, "evaluation grid")
    stamps = {k: (args.archive / p["file"]).stat().st_mtime_ns for k, p in physical["files"].items()}
    result = dict(
        **ids,
        source=code,
        runtime=ident,
        stage=args.stage,
        protocol={f"{m}/{s}": r["protocol"] for (m, s), (_, r, _) in jobs.items()},
        archive=archive_sha,
        jobs={f"{m}/{s}": d for (m, s), (_, _, d) in jobs.items()},
        groups={k: list(v) for k, v in GROUPS.items()},
        segments={k: [v.start, v.stop] for k, v in SEGMENTS.items()},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    entries, attempts = [], []
    try:
        for i, site in enumerate(physical["sites"]):
            part, work = site_rows(args, i, physical, jobs)
            entries.extend(part)
            attempts.extend(work)
            if (i + 1) % 10 == 0 or i + 1 == len(physical["sites"]):
                print(args.stage, i + 1, site, round(process_time() - c, 2), flush=True)
        verify(
            len(attempts) == archive.N_SITES * len(jobs) * len(e.ARMS)
            and len({(r["mode"], r["seed"], r["site"], r["arm"]) for r in attempts}) == len(attempts),
            "all frozen free attempts",
        )
        stations, summaries = summarize(entries)
        previous_path = args.root / archive.BASE / ("report" if args.stage == "b8" else "roll/report")
        result["report_crosscheck"] = crosscheck_report(previous_path, entries, summaries, archive_sha, result["jobs"])
        files = {}
        for name, rows in (
            ("attempts", attempts),
            ("entries", entries),
            ("stations", stations),
            ("summary", summaries),
        ):
            if rows:
                file = f"BRIDGE_SOIL_SCALES_{name.upper()}.tsv"
                files[name] = dict(file=file, **audit.save(args.output / file, rows))
        verify(
            code == scripts(sources)
            and sha(args.archive / "run.json") == archive_sha
            and all((args.archive / physical["files"][k]["file"]).stat().st_mtime_ns == v for k, v in stamps.items())
            and all(sha(folder / "run.json") == digest for folder, _, digest in jobs.values())
            and proc.cpu_affinity() == [CPU],
            "frozen input or source changed",
        )
        result.update(
            files=files,
            checked_lit_arm_windows=len(entries) // len(SCALES),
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
