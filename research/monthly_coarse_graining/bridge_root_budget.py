"""Exploratory algebraic carbon-budget readback of the sealed B21b forecasts."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

import numpy as np

from . import bridge_annual as annual
from . import bridge_report as audit
from . import bridge_root_long as forecast
from . import bridge_root_long_report as report
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE, SITES, SEEDS, BACKENDS, MODES = report.BASE, report.SITES, report.SEEDS, report.BACKENDS, report.MODES
YEARS, WINDOWS, ROW_KEY = report.YEARS, report.long.WINDOWS, report.ROW_KEY
CONVERSION = 0.02  # g C m-2 to Mg dry matter ha-1
DAILY_ATOL = 1e-8  # original live/NPP daily closure, g C m-2
CUMULATIVE_ATOL = 1e-6  # reconstructed biomass error, Mg dry matter ha-1
LIVE = "carbon.live_carbon"
DEATH = "carbon.death"
TURNOVER = "carbon.turnover"
FIELDS = (*annual.DAILY, LIVE, DEATH, TURNOVER, *("carbon." + k for k in annual.CARBON))
TERMS = ("opening_live", "GPP", "resp_maint", "resp_growth", "death", "turnover", "excluded_live_end")
CONTRIBUTIONS = tuple("abs_contribution_" + k for k in TERMS)
METRICS = (
    "AGB_error",
    "BGB_error",
    "combined_error",
    "combined_abs",
    "AGB_abs",
    "BGB_abs",
    "NPP",
    *TERMS,
    *CONTRIBUTIONS,
)


def source_files():
    return tuple(dict.fromkeys((*report.source_files(forecast), "bridge_annual", "bridge_root_budget")))


def read_table(folder, manifest, name, fields):
    proof = manifest["files"][name]
    path = audit.checked(folder / ("BRIDGE_ROOT_LONG_" + name + ".tsv"), proof["sha"])
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    verify(len(rows) == proof["count"], "B21b report row count")
    indexed = {tuple(int(r[k]) if k in ("seed", "period") else r[k] for k in fields): r for r in rows}
    verify(len(indexed) == len(rows), "B21b report unique rows")
    return indexed


def load_report(root, ident):
    folder = root / BASE / "report"
    seal = audit.read_json(folder / "complete.json")
    manifest = audit.read_json(folder / "run.json", seal["run"])
    verify(
        manifest["runtime"] == ident
        and manifest["protocol"] == forecast.PLAN_SHA
        and manifest["source"] == scripts(report.source_files(forecast))
        and tuple(manifest["sites"]) == SITES
        and manifest["windows"] == {k: list(v) for k, v in WINDOWS.items()},
        "B21b sealed exploratory report inputs",
    )
    records, originals = {}, {}
    for seed in SEEDS:
        record, stamp = forecast.sealed(root, seed)
        verify(
            manifest["evidence"][str(seed)]
            == dict(run=stamp, parent=record["parent"], probe=record["probe"], checkpoint=record["checkpoint"]),
            "B21b report run binding",
        )
        records[seed] = record
        path = root / forecast.assess.BASE / "assess" / "joint" / str(seed) / "long"
        originals[seed] = path, audit.read_json(path / "run.json", record["parent"])
    attempts = read_table(folder, manifest, "ATTEMPTS", ROW_KEY)
    years = read_table(folder, manifest, "ANNUAL", (*ROW_KEY, "period"))
    expected = set(product(BACKENDS, MODES, SEEDS, SITES))
    verify(set(attempts) == expected, "B21b registered forecast attempts")
    successful = {key for key, row in attempts.items() if row["status"] == "ok"}
    verify(set(years) == {(*key, year) for key in successful for year in YEARS}, "B21b complete successful annual rows")
    return records, originals, attempts, years, seal["run"], manifest["evidence"]


def native_paths(root, site, physical):
    """Locate the admitted 48-year physical packet without opening any new case."""
    if site in SITES[:3]:
        verify(physical["study"] == "original", "B21b original physical source")
        _, case, control, _ = report.long.long_panel.output_paths(root / report.long.OLD_LONG, site, 48)
        return case, control, physical["verification"]["initial"]
    verify(site in SITES[3:] and physical["study"] == "extension", "B21b extended physical source")
    folder = root / report.long.NEW_LONG
    teacher = report.long.scale2_teacher
    site_record, digest = teacher.load_sealed(folder / "sites" / site, "site")
    verify(
        digest == physical["site_receipt"]
        and site_record["site"] == site
        and site_record["status"] == "admitted"
        and site_record["physical_verified"],
        "B21b admitted physical extension",
    )
    terminal = site_record["attempts"][-1]
    verify(terminal["sha256"] == physical["trial"], "B21b physical attempt binding")
    attempt = teacher.attempt_path(folder, {"site": site}, terminal["attempt"])
    verified, stamp = teacher.load_sealed(attempt, "physical")
    verify(stamp == physical["physical"] and verified == physical["verification"], "B21b physical source receipt")
    return attempt / "cases" / site, attempt / "control" / site, verified["case"]


def read_budget(path, digest):
    data = annual.selected_npz(path, digest, FIELDS)
    obs = annual.checked_observations(data)
    for i, name in enumerate(annual.CARBON):
        np.testing.assert_array_equal(obs[:, i], data["carbon." + name])
    for name in (LIVE, DEATH, TURNOVER):
        verify(
            data[name].shape == (report.long.DAYS,) and np.isfinite(data[name]).all(),
            "complete live carbon and withdrawals",
        )
    return data


def native_reference(root, site, originals):
    entries = [originals[seed][1]["sites"][site] for seed in SEEDS]
    a, b = entries
    verify(a["physical"] == b["physical"] and a["parameters"] == b["parameters"], "B21b common physical source")
    physical = a["physical"]
    case, control, case_receipt = native_paths(root, site, physical)
    proof = physical["verification"]["control"]
    verify(
        case_receipt["pass_all"] and proof["pass_all"] and proof["last_clock"] == report.long.END_CLOCK,
        "B21b admitted physical controls",
    )
    audit.checked(case / "case.json", case_receipt["case"])
    initial = annual.selected_npz(
        case / "initial.npz", case_receipt["initial"], ("column.clock", "column.plant.carbon", "params")
    )
    carbon = initial["column.plant.carbon"]
    verify(
        int(initial["column.clock"].item()) == report.long.CLOCK
        and carbon.ndim == 1
        and len(carbon) >= 12
        and np.isfinite(carbon).all(),
        "B21b native common starting stock",
    )
    np.testing.assert_array_equal(initial["params"], a["parameters"])
    reference = read_budget(control / "daily.npz", proof["daily"])
    for seed, entry in zip(SEEDS, entries, strict=True):
        folder = originals[seed][0] / site
        report.check_reference(folder / "reference.npz", entry["reference"], reference)
    origin = dict(
        site=site,
        study=physical["study"],
        case=case_receipt["case"],
        initial=case_receipt["initial"],
        daily=proof["daily"],
        path=(control / "daily.npz").relative_to(root).as_posix(),
    )
    return reference, float(carbon[:12].sum()), origin


def check_daily(data, initial):
    obs = data["obs"]
    live = data[LIVE]
    npp_gap = obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]
    live_gap = np.diff(np.r_[initial, live]) - obs[:, 1] + data[DEATH] + data[TURNOVER]
    checks = dict(
        npp_gC=float(np.abs(npp_gap).max()), live_gC=float(np.abs(live_gap).max()), first_day_live_gC=float(live_gap[0])
    )
    verify(max(abs(x) for x in checks.values()) < DAILY_ATOL, "B21b daily live and NPP balance")
    return checks


def decomposition(reference, prediction, initial):
    """Return nested window-year contributions in Mg dry matter ha-1."""
    reference_checks = check_daily(reference, initial)
    prediction_checks = check_daily(prediction, initial)
    d = prediction["obs"] - reference["obs"]
    live = prediction[LIVE] - reference[LIVE]
    included = d[:, 2] + d[:, 3]
    excluded = live - included / CONVERSION
    rates = np.column_stack(
        (d[:, 0], -d[:, 4], -d[:, 5], reference[DEATH] - prediction[DEATH], reference[TURNOVER] - prediction[TURNOVER])
    )
    daily_gap = np.diff(np.r_[0.0, live]) - rates.sum(axis=1)
    verify(float(np.abs(daily_gap).max()) < 4 * DAILY_ATOL, "B21b daily predicted-minus-physical balance")
    checks = dict(
        max_difference_daily_gC=float(np.abs(daily_gap).max()),
        first_difference_daily_gC=float(daily_gap[0]),
        **{"reference_" + k: v for k, v in reference_checks.items()},
        **{"prediction_" + k: v for k, v in prediction_checks.items()},
    )
    rows = {}
    for window, (first, last) in WINDOWS.items():
        start, stop = (first - YEARS[0]) * 365, (last - YEARS[0] + 1) * 365
        opening = 0.0 if not start else live[start - 1]
        cumsum = np.cumsum(rates[start:stop], axis=0)
        npp = np.cumsum(d[start:stop, 1])
        components = CONVERSION * np.column_stack((np.full(stop - start, opening), cumsum, -excluded[start:stop]))
        reconstructed = components.sum(1)
        gap = included[start:stop] - reconstructed
        np.testing.assert_allclose(
            reconstructed,
            included[start:stop],
            rtol=0,
            atol=CUMULATIVE_ATOL,
            err_msg=f"B21b {window} cumulative carbon budget",
        )
        checks[window + "_max_closure"] = float(np.abs(gap).max())
        for year in range(first, last + 1):
            i = (year - first + 1) * 365 - 1
            index = start + i
            signed = components[i]
            contributions = np.sign(included[index]) * signed
            np.testing.assert_allclose(contributions.sum(), abs(included[index]), rtol=0, atol=CUMULATIVE_ATOL)
            rows[window, year] = dict(
                AGB_error=float(d[index, 2]),
                BGB_error=float(d[index, 3]),
                combined_error=float(included[index]),
                AGB_abs=float(abs(d[index, 2])),
                BGB_abs=float(abs(d[index, 3])),
                combined_abs=float(abs(included[index])),
                NPP=float(CONVERSION * npp[i]),
                closure_error=float(gap[i]),
                **dict(zip(TERMS, signed.tolist(), strict=True)),
                **dict(zip(CONTRIBUTIONS, contributions.tolist(), strict=True)),
            )
    return rows, checks


def window_means(rows):
    result = {}
    for window, (first, last) in WINDOWS.items():
        selected = [rows[window, year] for year in range(first, last + 1)]
        values = {name: mean(r[name] for r in selected) for name in METRICS}
        np.testing.assert_allclose(
            sum(values[k] for k in TERMS), values["combined_error"], rtol=0, atol=CUMULATIVE_ATOL
        )
        np.testing.assert_allclose(
            sum(values[k] for k in CONTRIBUTIONS), values["combined_abs"], rtol=0, atol=CUMULATIVE_ATOL
        )
        result[window] = dict(
            years=len(selected), **values, max_abs_closure=max(abs(r["closure_error"]) for r in selected)
        )
    return result


def check_annual(key, rows, stored):
    for year in YEARS:
        actual = rows["full", year]
        expected = stored[(*key, year)]
        for metric in ("AGB_error", "BGB_error", "AGB_abs", "BGB_abs"):
            audit.close(actual[metric], float(expected[metric]), ("B21b budget to annual report", key, year, metric))


def readback(root, records, originals, attempts, stored):
    site_windows, year_rows, checks, sources = {}, [], [], []
    for site in SITES:
        reference, initial, origin = native_reference(root, site, originals)
        sources.append(origin)
        for seed in SEEDS:
            record = records[seed]["sites"][site]
            verify(record["case"] == origin["case"], "B21b budget physical case")
            folder = root / BASE / str(seed) / site
            report.check_reference(folder / "reference.npz", record["reference"], reference)
            for backend, mode in product(BACKENDS, MODES):
                key = backend, mode, seed, site
                item = record["forecasts"][backend][mode]
                old = attempts[key]
                verify(
                    item["status"] == old["status"] and item.get("reason", "") == old["reason"],
                    "B21b stable attempt status",
                )
                if item["status"] == "failed":
                    continue
                daily = read_budget(folder / backend / (mode + ".npz"), item["daily"])
                rows, closure = decomposition(reference, daily, initial)
                check_annual(key, rows, stored)
                header = dict(zip(ROW_KEY, key, strict=True))
                year_rows.extend(dict(**header, window=w, year=y, **row) for (w, y), row in rows.items())
                checks.append(dict(**header, **closure))
                site_windows[key] = window_means(rows)
        print("budget readback", site, flush=True)
    return site_windows, year_rows, checks, sources


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    forecast.probe.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / BASE / "budget").resolve()
        and not args.output.exists()
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B21b budget output and runtime",
    )
    source = scripts(source_files())
    records, originals, attempts, stored, digest, evidence = load_report(root, ident)
    data, yearly, checks, sources = readback(root, records, originals, attempts, stored)
    complete = {key for key, row in attempts.items() if row["status"] == "ok"}
    verify(set(data) == complete and len(checks) == len(complete), "B21b budget successful denominator")
    means, pairs = report.group_tables(data, WINDOWS, METRICS)
    table = dict(
        ANNUAL=yearly,
        SITE_WINDOWS=report.site_rows(data),
        MEANS=means,
        PAIRS=pairs,
        DAILY_CHECKS=checks,
        SOURCES=sources,
        ATTEMPTS=list(attempts.values()),
        FAILURES=[row for row in attempts.values() if row["status"] != "ok"],
    )
    verify(
        scripts(source_files()) == source
        and sha(root / BASE / "report" / "run.json") == digest
        and all(
            sha(root / BASE / str(seed) / "run.json") == evidence[str(seed)]["run"]
            and sha(originals[seed][0] / "run.json") == evidence[str(seed)]["parent"]
            for seed in SEEDS
        )
        and proc.cpu_affinity() == [args.cpu],
        "B21b unchanged budget sources",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: report.save(
            args.output / ("BRIDGE_ROOT_BUDGET_" + name + ".tsv"),
            rows,
            (*ROW_KEY, "status", "reason") if name == "FAILURES" else (*ROW_KEY, "window", "year"),
        )
        for name, rows in table.items()
    }
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        report=digest,
        evidence=evidence,
        sites=SITES,
        windows=WINDOWS,
        conversion=CONVERSION,
        daily_atol=DAILY_ATOL,
        cumulative_atol=CUMULATIVE_ATOL,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", len(data), result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(args)
