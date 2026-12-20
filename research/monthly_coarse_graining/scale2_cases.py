"""Materialize verified 48-year base targets for the fixed resource-only benchmark."""

import argparse
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_labels, long_labels, long_panel, long_shared
from .compact_run import PARAMS, audit, compile_checked, execute, interval, read_case
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("021.0-111.0", "189.0-093.0")
YEARS = 48
DAYS = YEARS * 365
FIELDS = 54
CONTROL_FIELDS = 33
CPU = 8
PURPOSE = "resource-benchmark-only"
require = long_panel.require
read_json = long_panel.read_json
file_sha = long_panel.file_sha


def physical_admission(physical, code):
    require(code in SITES, "site outside resource benchmark")
    years, proof = long_shared.fixed_physics(physical, code)
    require(years == YEARS, "requires original admitted 48-year physical case")
    _, case, control, _ = long_panel.output_paths(physical, code, YEARS)
    primary = read_json(physical / f"{code}-48-result.json")["verification"]
    receipt = read_json(control / "run.json")
    expected = primary["control"]
    require(
        primary["case"]["case"]
        == file_sha(case / "case.json")
        == receipt["contract"]["case"]
        == receipt["origin"]["case"]
        and receipt["contract"]["mode"] == receipt["origin"]["mode"] == "control"
        and receipt["source"] == scripts(package.SOURCES + ("compact_run",))
        and expected["receipt"] == file_sha(control / "run.json")
        and receipt["daily"] == expected["daily"]
        and receipt["final"] == expected["final"]
        and expected["pass_all"]
        and receipt["days"] == DAYS
        and receipt["offset"] == 0
        and receipt["initial_clock"] == long_panel.CLOCK
        and receipt["last_clock"] == long_panel.CLOCK + 48 * DAYS
        and receipt["multipliers"] == [1.0] * 4,
        "physical base lineage",
    )
    return case, control, receipt, expected, proof


def sources(args, case, expected, physical_proof):
    """Bind only the base label and receipt of each fixed training site."""
    code = args.site
    old_folder = args.panel / "labels" / code
    old_meta = read_json(old_folder / "run.json")
    old_case = args.panel / "cases" / code / "case.json"
    original = read_json(args.panel / "label-receipts" / f"{code}.json")
    require(
        original["site"] == code
        and original["group"] == "train"
        and original["status"] == "admitted"
        and original["days"] == old_meta["days"] == 6 * 365
        and original["case_sha256"] == old_meta["origin"]["case"] == file_sha(old_case)
        and original["run_sha256"] == file_sha(old_folder / "run.json") == expected["label_receipt"]
        and original["arms"]["base"] == old_meta["arms"]["base"]["sha"] == expected["base"]
        and old_meta["origin"]["bundle"] == read_json(case / "case.json")["bundle"]
        and old_meta["origin"]["mode"] == "control",
        "original six-year base lineage",
    )
    manifest = read_json(args.labels / "manifest.json")
    item = manifest["sites"][code]
    prior = args.labels / "labels" / code
    meta = read_json(prior / "run.json")
    arm = meta["arms"]["base"]
    require(
        manifest["physics"] == long_panel.PHYSICS
        and manifest["physical_manifest"] == file_sha(args.physical / "manifest.json")
        and manifest["method"] == file_sha(long_labels.__file__) == meta["method"]
        and item["status"] == meta["status"] == "ok"
        and item["physical"] == physical_proof == meta["physical"]
        and item["run"] == file_sha(prior / "run.json")
        and item["case"] == meta["origin"]["case"] == file_sha(case / "case.json")
        and meta["old_labels"] == original["run_sha256"]
        and manifest["days"] == item["days"] == meta["days"] == long_labels.DAYS
        and item["arms"]["base"]["status"] == meta["arm_status"]["base"]["status"] == "ok"
        and item["arms"]["base"]["sha"] == arm["sha"]
        and arm["prefix"]["pass_all"]
        and arm["prefix"]["source"]["daily"] == original["arms"]["base"]
        and arm["base_control"]["pass_all"]
        and arm["readback"]["fields"] == FIELDS
        and arm["readback"]["all_exact"]
        and arm["multipliers"] == old_meta["arms"]["base"]["multipliers"] == [1.0] * 4,
        "admitted original 24-year base lineage",
    )
    provenance = dict(
        original_manifest=file_sha(args.labels / "manifest.json"),
        original_training_receipt=file_sha(args.panel / "label-receipts" / f"{code}.json"),
        six_year_case=original["case_sha256"],
        six_year_report=original["run_sha256"],
        six_year_base=original["arms"]["base"],
        twenty_four_year_report=item["run"],
        twenty_four_year_base=arm["sha"],
    )
    return old_folder, old_meta, prior, meta, provenance


def compare_prefix(reference, candidate, *, labels):
    """Match every reference value, all discrete fields, and the original explicit gates."""
    require(set(reference).issubset(candidate), "physical field set")
    if labels:
        require(set(reference) == set(candidate) and len(reference) == FIELDS, "label field set")
    else:
        require(len(reference) == CONTROL_FIELDS, "physical field count")
    n = len(reference["clock"])
    require(n and all(len(a) == n for a in reference.values()), "reference days")
    require(all(len(b) >= n for b in candidate.values()), "candidate days")
    fields = {k: long_panel.field_report(a, candidate[k][:n], atol=long_panel.ATOL) for k, a in reference.items()}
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
            gates[key + "_zero"] = long_panel.field_report(reference[key] == 0, candidate[key][:n] == 0, atol=0.0)
    if labels:
        gates["gpp_negative"] = long_panel.field_report(reference["gpp"] < 0, candidate["gpp"][:n] < 0, atol=0.0)
        gates["humrel_available"] = long_panel.field_report(
            reference["humrel"] > 1e-8, candidate["humrel"][:n] > 1e-8, atol=0.0
        )
    gates["daily_zero_gpp"] = long_panel.field_report(
        reference["obs"][:, 0] == 0, candidate["obs"][:n, 0] == 0, atol=0.0
    )
    report = long_panel.summarize_fields(fields)
    report.update(days=n, gates=long_panel.summarize_fields(gates))
    report["pass_all"] = report["pass_all"] and report["gates"]["pass_all"]
    return report


def compare_final(reference, end):
    values = package.flatten(dict(column=end))
    require(set(reference) == set(values), "final state field set")
    fields = {k: long_panel.field_report(a, values[k], atol=long_panel.ATOL) for k, a in reference.items()}
    return long_panel.summarize_fields(fields)


def manifest(folder):
    rows = {}
    for code in SITES:
        directory = folder / "labels" / code
        path = directory / "run.json"
        if not path.is_file():
            rows[code] = dict(status="pending")
            continue
        record = read_json(path)
        files = [p for p in directory.iterdir() if p.is_file()]
        rows[code] = dict(
            status=record["status"],
            receipt=file_sha(path),
            base=record["arms"].get("base", {}).get("sha"),
            bytes=sum(p.stat().st_size for p in files),
            entries=len(files),
        )
    result = dict(
        format=1,
        purpose=PURPOSE,
        physics=long_panel.PHYSICS,
        days=DAYS,
        method=file_sha(__file__),
        fixed_sites=list(SITES),
        sites=rows,
        status="ok" if all(r["status"] == "ok" for r in rows.values()) else "pending-or-failed",
    )
    long_panel.save_json(folder / "manifest.json", result)
    return result


def load_benchmark(folder, physical, site, ident):
    """Return the verified full base example in the same structure as long_fit.example."""
    require(site in SITES, "site outside resource benchmark")
    from . import long_fit
    from .shared_data import Case

    folder, physical = Path(folder), Path(physical)
    case_path, _, receipt, _, proof = physical_admission(physical, site)
    index = read_json(folder / "manifest.json")
    row = index["sites"][site]
    path = folder / "labels" / site / "run.json"
    record = read_json(path)
    require(
        index["purpose"] == record["purpose"] == PURPOSE
        and index["physics"] == record["physics"] == long_panel.PHYSICS
        and index["days"] == record["days"] == DAYS
        and index["method"] == record["method"] == file_sha(__file__)
        and index["fixed_sites"] == list(SITES)
        and row["status"] == record["status"] == "ok"
        and row["receipt"] == file_sha(path)
        and record["physical"] == proof
        and record["origin"]["case"] == file_sha(case_path / "case.json") == receipt["contract"]["case"]
        and set(record["arms"]) == {"base"},
        "resource benchmark admission",
    )
    arm = record["arms"]["base"]
    require(
        arm["sha"] == row["base"]
        and arm["multipliers"] == [1.0] * 4
        and arm["readback"]["all_exact"]
        and arm["readback"]["fields"] == FIELDS
        and all(arm[k]["pass_all"] for k in ("prefix6", "prefix24", "physical_control", "final_state")),
        "resource benchmark incomplete verification",
    )
    (static, state, params, days, p, norm), origin, met = package.load(case_path, ident, long_panel.PHYSICS)
    require(p is None and norm is None and origin == record["origin"], "benchmark case origin")
    require([y["year"] for y in met["years"]] == list(range(1963, 2011)), "benchmark forcing calendar")
    part = interval(days, int(state.clock), 0, DAYS)
    row = dict(site=site, arms={"base": arm["sha"]}, report=file_sha(path))
    return long_fit.example(folder, row, Case(static, state, params, part, origin), "base")


def run(args):
    import jax

    from . import daily_fit

    t, c = perf_counter(), process_time()
    free = long_labels.wait_memory()
    proc, ident = runtime(args)
    require(proc.cpu_affinity() == [CPU], "CPU8 pin")
    record = identity(args)
    case, control, receipt, expected, proof = physical_admission(args.physical, args.site)
    old6, meta6, old24, meta24, provenance = sources(args, case, expected, proof)
    args.case, args.learned = case, False
    data, met = read_case(args, ident, record)
    site, state, params, days, p, norm = data
    require(p is None and norm is None and int(state.clock) == long_panel.CLOCK, "physical-only restart")
    require([row["year"] for row in met["years"]] == list(range(1963, 2011)), "48 forcing years")
    part = interval(days, int(state.clock), 0, DAYS)
    np.testing.assert_array_equal(params, meta6["arms"]["base"]["parameters"])
    np.testing.assert_array_equal(params, meta24["arms"]["base"]["parameters"])
    require(receipt["contract"]["parameters"] == dict(zip(PARAMS, params.tolist(), strict=True)), "base parameters")
    dest = args.output / "labels" / args.site
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        format=1,
        purpose=PURPOSE,
        days=DAYS,
        status="running",
        arms={},
        parameter_axes=PARAMS,
        physical=proof,
        physical_manifest=file_sha(args.physical / "manifest.json"),
        method=file_sha(__file__),
        script=scripts(("daily_labels",)),
        inputs=provenance,
        free_virtual_kib=free,
    )
    long_panel.save_json(dest / "run.json", record)
    manifest(args.output)
    stage = "compile"
    try:
        values = jax.block_until_ready(jax.device_put((site, state, params, part)))
        exe, record["build"] = compile_checked(daily_labels.simulate, *values)
        long_panel.save_json(dest / "run.json", record)
        manifest(args.output)
        print(args.site, "compiled", record["build"], flush=True)
        stage = "integrate"
        (end, (daily, labels)), timing = execute(exe, *values)
        end, daily, labels = jax.device_get((end, daily, labels))
        record["timing"] = timing
        stage = "audit"
        fields = package.flatten(daily)
        metrics = audit(fields, state, end, 0, met["years"][0]["year"])
        require(len(fields) == CONTROL_FIELDS and not fields.keys() & labels.keys(), "daily field count or collision")
        fields.update(labels)
        require(len(fields) == FIELDS and all(len(v) == DAYS for v in fields.values()), "full label schema")
        checks = daily_labels.validate(fields, part.end_clock, state)
        reports = record["comparisons"] = {}
        for years, path, old in ((6, old6, meta6), (24, old24, meta24)):
            stage = f"prefix{years}"
            prefix = interval(days, int(state.clock), 0, years * 365)
            ref, source = daily_fit.labels(path, old["origin"], "base", prefix)
            np.testing.assert_array_equal(source["parameters"], params)
            report = compare_prefix(ref, fields, labels=True)
            del ref
            report["source"] = source
            reports[stage] = report
            require(report["pass_all"], stage)
        stage = "physical_control"
        reference = long_panel.read_checked(control / "daily.npz", receipt["daily"])
        reports[stage] = compare_prefix(reference, fields, labels=False)
        del reference
        require(reports[stage]["days"] == DAYS and reports[stage]["pass_all"], stage)
        stage = "final_state"
        reference = long_panel.read_checked(control / "final.npz", receipt["final"])
        reports[stage] = compare_final(reference, end)
        require(reports[stage]["pass_all"], stage)
        record["comparisons"] = reports
        stage = "archive"
        digest = package.save_npz(dest / "base.npz", fields)
        record["arms"]["base"] = dict(
            sha=digest, multipliers=[1.0] * 4, parameters=params.tolist(), timing=timing, **metrics, **checks, **reports
        )
        long_panel.save_json(dest / "run.json", record)
        stage = "public-readback"
        checked, result = daily_fit.labels(dest, record["origin"], "base", part)
        require(
            set(checked) == set(fields)
            and all(a.dtype == checked[k].dtype and np.array_equal(a, checked[k]) for k, a in fields.items()),
            "public label readback",
        )
        require(
            record["source"] == scripts(package.SOURCES + ("compact_run",))
            and record["script"] == scripts(("daily_labels",))
            and record["method"] == file_sha(__file__),
            "source changed",
        )
        record["arms"]["base"]["readback"] = dict(fields=len(fields), all_exact=True, daily=result["daily"])
        record.update(status="ok", archive_bytes=(dest / "base.npz").stat().st_size)
    except Exception as exc:
        record.update(
            status="failed", failed_stage=stage, reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
        raise
    finally:
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        long_panel.save_json(dest / "run.json", record)
        manifest(args.output)
    print(args.site, record["status"], record["timing"], record["peak_mib"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "physical", "labels", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--cpu", type=int, default=CPU)
    args = parser.parse_args()
    require(args.cpu == CPU, "CPU8 required")
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == long_panel.PHYSICS,
        "physics tree",
    )
    os.environ.update(long_panel.ENV)
    import psutil

    psutil.Process().cpu_affinity([CPU])
    run(args)


if __name__ == "__main__":
    main()
