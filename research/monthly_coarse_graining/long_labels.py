"""Generate fixed 24-year training labels through the original physical readout.

Each arm starts at the genuine 1962 year-end state. Only the first 24 years
of the three already admitted physical cases are integrated. Failures are
retained and independent subsequent arms still run.
"""

import argparse
import os
import subprocess
import time
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import long_panel, long_shared

YEARS = 24
DAYS = YEARS * 365
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
SITES = ("021.0-111.0", "189.0-093.0", "313.0-079.0")
MIN_VIRTUAL_KIB = 8 * 1024**2


def wait_memory():
    while True:
        free = long_panel.free_virtual_kib()
        if free > MIN_VIRTUAL_KIB:
            return free
        print("waiting for at least 8 GiB free virtual memory", free, flush=True)
        time.sleep(60)


def compare_prefix(reference, candidate):
    """Use the established absolute parity and report the explicit source gates."""
    n = long_panel.PREFIX_YEARS * 365
    long_panel.require(set(reference) == set(candidate), "training label field set differs")
    fields = {}
    for key, old in reference.items():
        new = candidate[key]
        long_panel.require(len(old) == n and len(new) == DAYS, f"label day count: {key}")
        fields[key] = long_panel.field_report(old, new[:n], atol=long_panel.ATOL)
    gates = {}
    for key in (
        "active",
        "carbon.valid",
        "carbon.maintenance_uncut",
        "carbon.negative_half_hours",
        "ledger.water_available",
        "ledger.active_roots",
    ):
        if key in reference:
            gates[key] = long_panel.field_report(reference[key], candidate[key][:n], atol=0.0)
    for key in ("gpp", "humrel", "roots", "us"):
        if key in reference:
            a, b = reference[key], candidate[key][:n]
            gates[key + "_zero"] = long_panel.field_report(a == 0, b == 0, atol=0.0)
    gates["gpp_negative"] = long_panel.field_report(reference["gpp"] < 0, candidate["gpp"][:n] < 0, atol=0.0)
    gates["humrel_available"] = long_panel.field_report(
        reference["humrel"] > 1e-8, candidate["humrel"][:n] > 1e-8, atol=0.0
    )
    gates["daily_zero_gpp"] = long_panel.field_report(
        reference["obs"][:, 0] == 0, candidate["obs"][:n, 0] == 0, atol=0.0
    )
    report = long_panel.summarize_fields(fields)
    report.update(gates=long_panel.summarize_fields(gates))
    report["pass_all"] = report["pass_all"] and report["gates"]["pass_all"]
    return report


def compare_control_prefix(reference, labels):
    """The unchanged long base control is the full 24-year physical readout target."""
    fields = {}
    long_panel.require(set(reference).issubset(labels), "physical control daily field set")
    for name, values in reference.items():
        long_panel.require(len(values) >= DAYS and len(labels[name]) == DAYS, f"base daily count: {name}")
        fields[name] = long_panel.field_report(values[:DAYS], labels[name], atol=long_panel.ATOL)
    report = long_panel.summarize_fields(fields)
    report["zero_gpp"] = long_panel.field_report(reference["obs"][:DAYS, 0] == 0, labels["obs"][:, 0] == 0, atol=0.0)
    report["pass_all"] = report["pass_all"] and not report["zero_gpp"]["mismatch"]
    return report


def admitted(args):
    """Use only the fixed already completed 48-year physical admission."""
    site = args.site
    years, physical = long_shared.fixed_physics(args.physical, site)
    long_panel.require(
        site in SITES and years == 48, "24-year labels require a successful primary 48-year physical case"
    )
    weather, case, control, _ = long_panel.output_paths(args.physical, site, 48)
    primary = long_panel.read_json(args.physical / f"{site}-48-result.json")
    expected = primary["verification"]["control"]
    run = long_panel.read_json(control / "run.json")
    long_panel.require(
        long_panel.file_sha(control / "run.json") == expected["receipt"]
        and run["daily"] == expected["daily"]
        and run["contract"]["case"] == long_panel.file_sha(case / "case.json")
        and run["days"] == 48 * 365
        and run["multipliers"] == [1.0] * 4,
        "physical base lineage",
    )
    old_case = args.panel / "cases" / site
    old_labels = args.panel / "labels" / site
    old = long_panel.read_json(old_labels / "run.json")
    long_panel.require(
        old["origin"]["case"] == long_panel.file_sha(old_case / "case.json")
        and old["origin"]["mode"] == "control"
        and old["days"] == 2190
        and all(a in old["arms"] for a in ARMS),
        "original training labels",
    )
    long_panel.require(
        old["origin"]["bundle"] == long_panel.read_json(case / "case.json")["bundle"], "same initial native bundle"
    )
    return case, control, old_labels, old, physical


def manifest(args):
    """Keep the four-site and five-arm denominators even for physics or label failures."""
    sites = {}
    for site in long_panel.SITES:
        years, physical = long_shared.fixed_physics(args.physical, site)
        if years != 48:
            sites[site] = dict(
                status="physical_failed", physical=physical, arms={arm: dict(status="physical_failed") for arm in ARMS}
            )
            continue
        path = args.output / "labels" / site / "run.json"
        if not path.is_file():
            sites[site] = dict(status="pending", physical=physical, arms={arm: dict(status="pending") for arm in ARMS})
            continue
        source = long_panel.read_json(path)
        entries = {}
        for name in ARMS:
            status = source.get("arm_status", {}).get(name, dict(status="pending"))
            entries[name] = status
            if name in source["arms"]:
                entries[name] = {
                    **status,
                    "sha": source["arms"][name]["sha"],
                    "multipliers": source["arms"][name]["multipliers"],
                    "parameters": source["arms"][name]["parameters"],
                    "timing": source["arms"][name]["timing"],
                    "prefix": source["arms"][name]["prefix"],
                    "base_control": source["arms"][name].get("base_control"),
                    "readback": source["arms"][name]["readback"],
                }
        sites[site] = dict(
            status=source.get("status", "running"),
            physical=physical,
            case=source["origin"]["case"],
            run=long_panel.file_sha(path),
            days=source["days"],
            arms=entries,
            peak_mib=source.get("peak_mib"),
            cpu_s=source.get("cpu_s"),
            wall_s=source.get("wall_s"),
        )
    count = {}
    for row in sites.values():
        for arm in row["arms"].values():
            state = arm["status"]
            count[state] = count.get(state, 0) + 1
    record = dict(
        format=1,
        years=YEARS,
        days=DAYS,
        planned_sites=4,
        planned_arms=20,
        physical_admitted_sites=3,
        admitted_arms=15,
        status_counts=count,
        sites=sites,
        physics=long_panel.PHYSICS,
        physical_manifest=long_panel.file_sha(args.physical / "manifest.json"),
        method=long_panel.file_sha(Path(__file__)),
    )
    long_panel.save_json(args.output / "manifest.json", record)
    return record


def run(args):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    from . import compact_package as package
    from . import daily_fit, daily_labels
    from .compact_run import PARAMS, audit, compile_checked, execute, interval, read_case
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    t, c = perf_counter(), process_time()
    wait_memory()
    proc, ident = runtime(args)
    long_panel.require(proc.cpu_affinity() == [20], "CPU20 pin")
    record = identity(args)
    case, control, old_folder, old, physical = admitted(args)
    args.case = case
    args.learned = False
    data, met = read_case(args, ident, record)
    site, state, params, days, p, norm = data
    long_panel.require(p is None and norm is None, "physical-only case")
    part = interval(days, int(state.clock), 0, DAYS)
    prefix = interval(days, int(state.clock), 0, 2190)
    dest = args.output / "labels" / args.site
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        format=1,
        days=DAYS,
        arms={},
        arm_status={},
        parameter_axes=PARAMS,
        script=scripts(("daily_labels",)),
        physical=physical,
        status="running",
        old_labels=long_panel.file_sha(old_folder / "run.json"),
        method=long_panel.file_sha(Path(__file__)),
    )
    values = jax.block_until_ready(jax.device_put((site, state, params, part)))
    exe, record["build"] = compile_checked(daily_labels.simulate, *values)
    long_panel.save_json(dest / "run.json", record)
    manifest(args)
    for name in ARMS:
        start, cpu = perf_counter(), process_time()
        free = wait_memory()
        actual = params * np.asarray(daily_labels.ARMS[name])
        attempt = dict(multipliers=daily_labels.ARMS[name], parameters=actual.tolist(), free_virtual_kib=free)
        stage = "simulation"
        try:
            (end, (d, labels)), timing = execute(exe, values[0], values[1], actual, values[3])
            end, d, labels = jax.device_get((end, d, labels))
            stage = "audit"
            fields = package.flatten(d)
            metrics = audit(fields, state, end, 0, met["years"][0]["year"])
            long_panel.require(not (fields.keys() & labels.keys()), "daily/label field collision")
            fields.update(labels)
            checks = daily_labels.validate(fields, part.end_clock, state)
            attempt.update(timing=timing, closure=metrics["closure"], zero_days=checks["zero_days"])
            stage = "prefix"
            ref, proof = daily_fit.labels(old_folder, old["origin"], name, prefix)
            long_panel.require(np.array_equal(proof["parameters"], actual), "same-arm parameters")
            report = compare_prefix(ref, fields)
            del ref
            report.update(source=proof)
            attempt["prefix"] = report
            long_panel.require(report["pass_all"], "same-arm six-year prefix parity")
            extra = {"prefix": report}
            if name == "base":
                stage = "base-control"
                base_receipt = long_panel.read_json(control / "run.json")
                # Compare only the admitted first 24 years of the existing 48-year daily physical control.
                ref = package.read_npz(control / "daily.npz", base_receipt["daily"])
                report_control = compare_control_prefix(ref, fields)
                del ref
                attempt["base_control"] = report_control
                long_panel.require(report_control["pass_all"], "full 24-year base control parity")
                extra.update(
                    base_control=report_control, readout_control=daily_labels.compare_base(control, record, fields)
                )
            stage = "archive"
            digest = package.save_npz(dest / (name + ".npz"), fields)
            record["arms"][name] = dict(
                sha=digest,
                multipliers=daily_labels.ARMS[name],
                parameters=actual.tolist(),
                timing=timing,
                **metrics,
                **checks,
                **extra,
            )
            long_panel.save_json(dest / "run.json", record)
            stage = "public-readback"
            checked, proof = daily_fit.labels(dest, record["origin"], name, part)
            long_panel.require(
                set(checked) == set(fields)
                and all(
                    a.shape == checked[k].shape and a.dtype == checked[k].dtype and np.array_equal(a, checked[k])
                    for k, a in fields.items()
                ),
                "daily_fit.labels roundtrip",
            )
            del checked
            record["arms"][name]["readback"] = dict(fields=len(fields), all_exact=True, daily=proof["daily"])
            attempt.update(status="ok", sha=digest)
            del end, d, labels, fields
        except (JaxRuntimeError, FloatingPointError, ValueError, AssertionError, OSError, KeyError) as exc:
            record["arms"].pop(name, None)
            attempt.update(
                status="failed", stage=stage, reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
            )
        attempt.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        record["arm_status"][name] = attempt
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        long_panel.save_json(dest / "run.json", record)
        manifest(args)
        print(
            args.site,
            name,
            attempt["status"],
            attempt.get("reason", ""),
            attempt.get("timing"),
            attempt["peak_mib"],
            flush=True,
        )
    record["status"] = "ok" if len(record["arms"]) == len(ARMS) else "partial-or-failed"
    long_panel.require(
        record["source"] == scripts(package.SOURCES + ("compact_run",))
        and record["script"] == scripts(("daily_labels",)),
        "source changed",
    )
    long_panel.save_json(dest / "run.json", record)
    manifest(args)
    print(args.site, "complete", record["status"], len(record["arms"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "physical", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--cpu", type=int, default=20)
    args = parser.parse_args()
    long_panel.require(args.cpu == 20, "CPU20 required")
    long_panel.require(
        subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == long_panel.PHYSICS,
        "physics tree",
    )
    os.environ.update(long_panel.ENV)
    import psutil

    psutil.Process().cpu_affinity([20])
    run(args)


if __name__ == "__main__":
    main()
