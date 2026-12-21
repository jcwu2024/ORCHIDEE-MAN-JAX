"""Independent B9 trace readback and pre-registered station-paired decisions."""

import argparse
import csv
import math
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


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "input", "reference", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_soil_report as b8
from . import bridge_soil_roll_eval as e
from . import bridge_soil_roll_fit as fit
from . import bridge_trace
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = b8.require
old = b8.e
REFERENCES = ("carry", "masked", "old")


def read_reference(folder, archive_digest, roster):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["archive"] == archive_digest
        and r["protocol"] == old.PROTOCOL
        and r["gate"]["teacher_replay"]
        and r["source"] == scripts((*old.source_files(), "bridge_soil_report")),
        "B8 reference provenance",
    )
    p = folder / "BRIDGE_SOIL_EVAL_SITES.tsv"
    receipt = r["files"]["sites"]
    b8.audit.checked(p, receipt["sha"])
    primary = {}
    with p.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row["mode"], int(row["seed"]), row["condition"], row["window"], row["site"])
            require(key not in primary, "duplicate B8 reference")
            primary[key] = {k: float(row[k]) for k in ("level", "response", "zero_response")}
    expected = {
        (m, s, c, w, site)
        for m in REFERENCES
        for s in old.SEEDS
        for c in (("free",) if m == "old" else old.CONDITIONS)
        for w in old.WINDOWS
        for site in roster
    }
    require(set(primary) == expected and len(primary) == receipt["count"], "B8 reference coverage")
    return primary, seal["run"]


def comparisons(primary, expected=58, minimum=30):
    rows = []
    for seed in old.SEEDS:
        for mode in e.MODES:
            refs = list(REFERENCES)
            if mode == "roll":
                refs.append("daily")
            if mode == "paired":
                refs.extend(("daily", "roll"))
            for window in old.WINDOWS:
                for condition in old.CONDITIONS:
                    for ref in refs:
                        if ref == "old" and condition != "free":
                            continue
                        for metric in ("level", "response"):
                            rows.append(
                                b8.pair(
                                    primary, mode, seed, condition, ref, condition, window, metric, expected, minimum
                                )
                            )
                    rows.append(
                        b8.pair(
                            primary,
                            mode,
                            seed,
                            condition,
                            "zero_response",
                            "none",
                            window,
                            "response",
                            expected,
                            minimum,
                        )
                    )
                    if condition != "day":
                        for metric in ("level", "response"):
                            rows.append(
                                b8.pair(primary, mode, seed, condition, mode, "day", window, metric, expected, minimum)
                            )
    return rows


def decisions(rows, expected=58):
    def match(mode, ref, metric):
        selected = [
            r
            for r in rows
            if (r["mode"], r["condition"], r["reference"], r["window"], r["metric"])
            == (mode, "free", ref, "late", metric)
        ]
        require(
            len(selected) == 2 and {r["seed"] for r in selected} == set(old.SEEDS), "missing registered B9 comparison"
        )
        return selected

    def favorable(mode, ref, metric):
        return all(r["passed"] for r in match(mode, ref, metric))

    eligible = {
        mode: all(favorable(mode, ref, metric) for ref in REFERENCES for metric in ("level", "response"))
        for mode in e.MODES
    }
    best = next((mode for mode in ("paired", "roll", "daily") if eligible[mode]), None)
    return dict(
        multiday=all(favorable("roll", "daily", metric) for metric in ("level", "response")),
        paired_response=favorable("paired", "roll", "response"),
        paired_level_nonincrease=all(
            r["common"] == expected and r["delta"] <= 0 for r in match("paired", "roll", "level")
        ),
        eligible=eligible,
        selected_for_carbon_feedback=best,
        above_zero_response={mode: favorable(mode, "zero_response", "response") for mode in e.MODES},
    )


LEVEL_FIELDS = (
    "bias",
    "mae",
    "rmse",
    "target_zero",
    "predicted_zero",
    "zero_switch",
    "root_support_miss",
    "root_missing",
    "root_extra",
    "root_tv",
    "target_below_wilt",
    "predicted_below_wilt",
    "wilt_node_switch",
    "predicted_outside_saturation",
)
LAYER_FIELDS = (
    "bias",
    "mae",
    "rmse",
    "target_zero",
    "predicted_zero",
    "zero_switch",
    "target_below_wilt",
    "predicted_below_wilt",
    "wilt_node_switch",
)
CHANGE_FIELDS = ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs")


def read_jobs(args, physical, digest):
    jobs = {}
    for mode in e.MODES:
        for seed in old.SEEDS:
            folder = args.input / mode / str(seed)
            r, report = e.sealed(folder)
            meta, fit_digest = fit.verified(args.root, mode, seed)
            require(
                (r["mode"], r["seed"]) == (mode, seed)
                and not r["pilot"]
                and r["archive"] == meta["archive"] == digest
                and r["sites"] == physical["sites"]
                and r["runtime"] == physical["runtime"]
                and r["checkpoint"] == dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
                "B9 job provenance",
            )
            jobs[mode, seed] = (folder, r, report)
    return jobs


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    bridge_trace.batch_parents.check_runtime(args, ids)
    sources = (*e.source_files(), "bridge_soil_report", "bridge_soil_roll_report")
    code = scripts(sources)
    require(all(os.getenv(k) == v for k, v in ENV.items()), "B9 report runtime")
    require(args.output.resolve().is_relative_to((args.root / fit.BASE).resolve()), "B9 report output")
    physical, digest = e.archive.sealed(args.archive)
    mapped = e.archive.arrays(args.archive, physical)
    for value in mapped.values():
        value._mmap.close()
    del mapped
    stamps = {k: (args.archive / v["file"]).stat().st_mtime_ns for k, v in physical["files"].items()}
    reference, reference_digest = read_reference(args.reference, digest, physical["sites"])
    jobs = read_jobs(args, physical, digest)
    attempts, controls, levels, layers, changes = [], [], [], [], []
    for i, site in enumerate(physical["sites"]):
        b8.read_site(site, i, physical, args.archive, jobs, attempts, controls, levels, layers, changes)
        if i % 10 == 9 or i == 57:
            print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    require(len(attempts) == 58 * 5 * 4 * 3 * 2, "all B9 attempts")
    for (m, s), (_, r, _) in jobs.items():
        subset = [a for a in attempts if (a["mode"], a["seed"]) == (m, s)]
        require(
            sum(x["status"] == "ok" for x in subset) == r["successes"]
            and sum(x["status"] == "failed" for x in subset) == r["failures"],
            "B9 attempt counts",
        )
    complete = b8.complete_sites(attempts)
    common = {s: set.intersection(*(v for k, v in complete.items() if k[1] == s)) for s in old.SEEDS}
    coverage = [
        dict(mode=m, seed=s, condition=c, planned=58, complete=len(v), common=len(common[s]))
        for (m, s, c), v in complete.items()
    ]
    primary = b8.station_primary(levels, changes, complete)
    for (_, seed, _, window, site), scores in primary.items():
        expected_zero = reference["carry", seed, "free", window, site]["zero_response"]
        require(
            math.isclose(scores["zero_response"], expected_zero, rel_tol=1e-11, abs_tol=1e-13),
            "B8/B9 physical response alignment",
        )
    site_scores = [
        dict(zip(("mode", "seed", "condition", "window", "site"), k, strict=True), **v) for k, v in primary.items()
    ]
    pairs = comparisons({**reference, **primary})
    gate = decisions(pairs)
    gate["paired_benefit"] = gate["paired_response"] and gate["paired_level_nonincrease"]
    teacher_checks = [r for r in controls if r["mode"] == "teacher"]
    gate["teacher_replay"] = len(teacher_checks) == 58 * 5 * 3 and all(r["status"] == "ok" for r in teacher_checks)
    require(gate["teacher_replay"], "teacher replay")
    files = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        levels=[],
        layers=[],
        responses=[],
        sites=site_scores,
        pairs=pairs,
    )
    same_coverage = all(sites == common[seed] for (_, seed, _), sites in complete.items())
    for scope in ("complete", "common"):
        for key, rows, dimensions, measures in (
            ("levels", levels, ("variable", "period"), LEVEL_FIELDS),
            ("layers", layers, ("variable", "layer"), LAYER_FIELDS),
            ("responses", changes, ("period",), CHANGE_FIELDS),
        ):
            if scope == "common" and same_coverage:
                files[key].extend([dict(row, scope="common") for row in files[key]])
                continue
            found = [
                r
                for r in rows
                if r["site"]
                in (complete[r["mode"], r["seed"], r["condition"]] if scope == "complete" else common[r["seed"]])
            ]
            summary = b8.group_rows(found, ("mode", "seed", "condition", "window", *dimensions), measures)
            files[key].extend(dict(scope=scope, **row) for row in summary)
    require(
        scripts(sources) == code
        and sha(args.archive / "run.json") == digest
        and sha(args.reference / "run.json") == reference_digest
        and all((args.archive / physical["files"][k]["file"]).stat().st_mtime_ns == d for k, d in stamps.items())
        and all(sha(folder / "run.json") == report for folder, _, report in jobs.values()),
        "B9 report input changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = {
        k: b8.audit.save(args.output / ("BRIDGE_SOIL_ROLL_EVAL_" + k.upper() + ".tsv"), rows)
        for k, rows in files.items()
        if rows
    }
    for k, data in (("level_entries", levels), ("layer_entries", layers), ("response_entries", changes)):
        if data:
            receipts[k] = b8.audit.save(args.output / (k + ".tsv"), data)
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=e.roll.PROTOCOL,
        archive=digest,
        reference=reference_digest,
        jobs={
            f"{m}/{s}": dict(report=report, cpu_s=r["cpu_s"], wall_s=r["wall_s"], peak_mib=r["peak_mib"])
            for (m, s), (_, r, report) in jobs.items()
        },
        common={str(k): sorted(v) for k, v in common.items()},
        gate=gate,
        files=receipts,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(gate, result["cpu_s"], result["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
