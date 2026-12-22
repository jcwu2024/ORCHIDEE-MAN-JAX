"""Independent readback of B21b root interventions on the eight fixed 48-year sites."""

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

from . import bridge_report as audit
from . import bridge_root_probe as probe
from . import window_long as long
from .compact_audit import sha
from .delivery_capture import verify
from .expand_teacher import compare_metric
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = probe.BASE / "long"
MODES = probe.MODES
SEEDS = probe.SEEDS
BACKENDS = long.BACKENDS
CANDIDATES = ("both", "network", "uptake")
SITES = long.MAIN
YEARS = tuple(range(1963, 2011))
STOCKS = ("AGB", "BGB")
QUANTITIES = (*long.OBS, "Ra")
DAILY_FIELDS = ("clock", "obs", "roots", "carbon.valid")
ROW_KEY = ("backend", "mode", "seed", "site")
ANNUAL_METRICS = (
    "T",
    *(f"T_{v}" for v in long.OBS),
    *(f"{v}_{m}" for v in QUANTITIES for m in ("error", "abs")),
    "root_support_mismatch_rate",
)
WINDOW_METRICS = (
    "T",
    *(f"T_{v}" for v in long.OBS),
    *(
        f"{v}_{m}"
        for v in QUANTITIES
        for m in (
            "annual_mae",
            "annual_rmse",
            "annual_bias",
            "last_year_abs",
            "last_year_error",
            "period_abs",
            "period_error",
        )
    ),
    "root_support_mismatch_rate",
)


def source_files(forecast):
    return tuple(dict.fromkeys((*forecast.SOURCES, *long.SOURCES, "bridge_report", "bridge_root_long_report")))


def read_daily(path, digest):
    audit.checked(path, digest)
    with np.load(path, allow_pickle=False) as archive:
        verify(set(DAILY_FIELDS) <= set(archive.files), "B21b daily schema")
        data = {name: archive[name] for name in DAILY_FIELDS}
    verify(
        data["obs"].shape == (long.DAYS, len(long.OBS))
        and data["roots"].shape == (long.DAYS, 11)
        and data["carbon.valid"].shape == (long.DAYS,)
        and data["carbon.valid"].all()
        and np.isfinite(data["obs"]).all()
        and np.isfinite(data["roots"]).all()
        and (data["roots"] >= 0).all(),
        "B21b 48-year daily stocks, fluxes and root support",
    )
    np.testing.assert_array_equal(data["clock"], long.CLOCK + 48 * np.arange(1, long.DAYS + 1))
    return data


def check_reference(path, digest, reference):
    """Compare the copied physical carbon and clock with the original B10 packet."""
    audit.checked(path, digest)
    with np.load(path, allow_pickle=False) as archive:
        for name in ("clock", "obs", "carbon.valid"):
            np.testing.assert_array_equal(reference[name], archive[name], err_msg=f"B21b original B10 reference {name}")


def annual_quantities(obs):
    """Sum each year's fluxes and select its last-day stock."""
    verify(obs.shape == (long.DAYS, len(long.OBS)), "B21b annual calendar")
    blocks = obs.reshape(len(YEARS), 365, len(long.OBS))
    sums = blocks.sum(axis=1)
    result = {v: blocks[:, -1, j] if v in STOCKS else sums[:, j] for j, v in enumerate(long.OBS)}
    result["Ra"] = result["resp_maint"] + result["resp_growth"]
    return result


def t_values(period):
    return {"T": period["T"], **{f"T_{v}": period["components"][v] for v in long.OBS}}


def scores(reference, prediction, stored):
    """Audit the original T scores and independently calculate the annual physical errors."""
    ref, pred = reference["obs"], prediction["obs"]
    np.testing.assert_array_equal(prediction["clock"], reference["clock"])
    periods = long.periods(ref, pred)
    compare_metric(periods, stored, "B21b archived 48-year scores")
    a, b = annual_quantities(ref), annual_quantities(pred)
    days = ((reference["roots"] > 0) != (prediction["roots"] > 0)).any(axis=1).reshape(len(YEARS), 365).sum(1)
    annual = {}
    for i, year in enumerate(YEARS):
        row = t_values(periods["annual"][i])
        for v in QUANTITIES:
            delta = float(b[v][i] - a[v][i])
            row.update(
                {
                    f"{v}_physical": float(a[v][i]),
                    f"{v}_predicted": float(b[v][i]),
                    f"{v}_error": delta,
                    f"{v}_abs": abs(delta),
                }
            )
        row.update(root_support_mismatch_days=int(days[i]), root_support_mismatch_rate=float(days[i] / 365))
        annual[year] = row

    windows = {}
    for name, (first, last) in long.WINDOWS.items():
        section = slice(first - YEARS[0], last - YEARS[0] + 1)
        n = last - first + 1
        period = periods[name]
        row = t_values(period)
        for v in QUANTITIES:
            x, y = a[v][section], b[v][section]
            d = y - x
            physical, predicted = (x[-1], y[-1]) if v in STOCKS else (x.sum(), y.sum())
            row.update(
                {
                    f"{v}_annual_mae": float(np.abs(d).mean()),
                    f"{v}_annual_rmse": float(np.sqrt(np.square(d).mean())),
                    f"{v}_annual_bias": float(d.mean()),
                    f"{v}_last_year_physical": float(x[-1]),
                    f"{v}_last_year_predicted": float(y[-1]),
                    f"{v}_last_year_error": float(d[-1]),
                    f"{v}_last_year_abs": float(abs(d[-1])),
                    f"{v}_period_physical": float(physical),
                    f"{v}_period_predicted": float(predicted),
                    f"{v}_period_error": float(predicted - physical),
                    f"{v}_period_abs": float(abs(predicted - physical)),
                }
            )
        for v in long.OBS:
            for metric in ("scale", "raw_rmse", "daily_mae", "daily_rmse"):
                row[f"{v}_{metric}"] = period[metric][v]
        row.update({f"zero_{k}": value for k, value in period["zero"].items()})
        count = int(days[section].sum())
        row.update(root_support_mismatch_days=count, root_support_mismatch_rate=count / (n * 365))
        windows[name] = row
    return annual, windows


def record_attempt(key, item):
    control = item.get("control", {})
    return dict(
        **dict(zip(ROW_KEY, key, strict=True)),
        status=item["status"],
        reason=item.get("reason", ""),
        cpu_s=item["cpu_s"],
        wall_s=item["wall_s"],
        control_max_abs=control.get("max_abs"),
        control_gs_sum=control.get("gs_sum"),
        closure_live_gC=item.get("closure", {}).get("live_gC"),
        closure_npp_gC=item.get("closure", {}).get("npp_gC"),
    )


def readback(root, records, originals):
    """Process one site's two matching references and predictions at a time."""
    annual, windows, attempts, ref_rows, ref_checks = {}, {}, [], [], []
    for site in SITES:
        references = {}
        for seed in SEEDS:
            record = records[seed]["sites"][site]
            path = root / BASE / str(seed) / site
            reference = read_daily(path / "reference.npz", record["reference"])
            original_folder, parent = originals[seed]
            earlier = parent["sites"][site]
            verify(earlier["role"] == "main" and earlier["parameters"] == record["params"], "B21b original parameters")
            check_reference(original_folder / site / "reference.npz", earlier["reference"], reference)
            ref_checks.append(
                dict(
                    seed=seed,
                    site=site,
                    case=record["case"],
                    params=record["params"],
                    original=earlier["reference"],
                    reference=record["reference"],
                    passed=True,
                )
            )
            references[seed] = reference
        a, b = (records[seed]["sites"][site] for seed in SEEDS)
        verify(a["case"] == b["case"] and a["params"] == b["params"], "B21b same original physical case")
        for k in DAILY_FIELDS:
            np.testing.assert_array_equal(references[43][k], references[71][k], err_msg=f"{site} physical {k}")
        truth = annual_quantities(references[43]["obs"])
        ref_rows.extend(
            dict(site=site, year=year, **{v: float(truth[v][i]) for v in QUANTITIES}) for i, year in enumerate(YEARS)
        )
        for seed, backend, mode in product(SEEDS, BACKENDS, MODES):
            key = backend, mode, seed, site
            data = records[seed]["sites"][site]
            item = data["forecasts"][backend][mode]
            attempts.append(record_attempt(key, item))
            if item["status"] == "failed":
                verify(item["reason"], "B21b failed attempt recorded")
                continue
            verify(item["status"] == "ok" and item["control"]["pass_all"], "B21b successful forecast checks")
            path = root / BASE / str(seed) / site / backend
            audit.checked(path / (mode + "-end.npz"), item["final"])
            prediction = read_daily(path / (mode + ".npz"), item["daily"])
            annual[key], windows[key] = scores(references[seed], prediction, item["periods"])
        print("readback", site, flush=True)
    return annual, windows, attempts, ref_rows, ref_checks


def group_tables(data, labels, metrics, sites=SITES):
    """Complete seed intersections for absolute and same-site paired group means."""
    absolute, pairs = [], []
    for backend, seeds, label in product(BACKENDS, ((43,), (71,), SEEDS), labels):
        seed = "both" if len(seeds) == 2 else seeds[0]
        header = dict(backend=backend, seed=seed, period=label, expected=len(sites))
        available = {m: [s for s in sites if all((backend, m, i, s) in data for i in seeds)] for m in MODES}

        def values(mode, keep, metric):
            return [mean(data[backend, mode, i, s][label][metric] for i in seeds) for s in keep]

        for mode, keep in available.items():
            fields = next(iter(data.values()))[label] if data else {}
            absolute.append(
                dict(
                    **header,
                    mode=mode,
                    n=len(keep),
                    missing=",".join(s for s in sites if s not in keep),
                    **{m: mean(values(mode, keep, m)) if keep else None for m in fields},
                )
            )
        for candidate in CANDIDATES:
            keep = [s for s in available["free"] if s in available[candidate]]
            for metric in metrics:
                x, y = (values(m, keep, metric) for m in ("free", candidate))
                delta = [b - a for a, b in zip(x, y, strict=True)]
                pairs.append(
                    dict(
                        **header,
                        baseline="free",
                        candidate=candidate,
                        metric=metric,
                        n=len(keep),
                        free_complete=len(available["free"]),
                        candidate_complete=len(available[candidate]),
                        missing=",".join(s for s in sites if s not in keep),
                        free_mean=mean(x) if keep else None,
                        candidate_mean=mean(y) if keep else None,
                        delta=mean(delta) if keep else None,
                        lower=sum(d < 0 for d in delta),
                        higher=sum(d > 0 for d in delta),
                        equal=sum(d == 0 for d in delta),
                    )
                )
    return absolute, pairs


def stock_gates(pairs, expected=8, minimum=5):
    rows, result = [], {}
    selected = {
        (r["backend"], r["candidate"], r["seed"], r["metric"]): r
        for r in pairs
        if r["period"] == "future24"
        and r["seed"] in SEEDS
        and r["metric"] in {f"{v}_{m}" for v in STOCKS for m in ("annual_mae", "last_year_abs")}
    }
    for backend, candidate, v, seed in product(BACKENDS, CANDIDATES, STOCKS, SEEDS):
        mae = selected[backend, candidate, seed, f"{v}_annual_mae"]
        end = selected[backend, candidate, seed, f"{v}_last_year_abs"]
        verify(mae["n"] == end["n"] and mae["missing"] == end["missing"], "B21b equal stock denominators")
        passed = (
            mae["n"] == mae["expected"] == end["expected"] == expected
            and mae["delta"] < 0
            and mae["lower"] >= minimum
            and end["delta"] <= 0
        )
        key = backend, candidate, v, seed
        result[key] = passed
        rows.append(
            dict(
                backend=backend,
                candidate=candidate,
                stock=v,
                seed=seed,
                expected=expected,
                n=mae["n"],
                missing=mae["missing"],
                mae_free=mae["free_mean"],
                mae_intervention=mae["candidate_mean"],
                mae_delta=mae["delta"],
                mae_lower=mae["lower"],
                last_year_free=end["free_mean"],
                last_year_intervention=end["candidate_mean"],
                last_year_delta=end["delta"],
                passed=passed,
            )
        )
    for row in rows:
        signed = result["signed", row["candidate"], row["stock"], row["seed"]]
        row["signed_support"] = signed
        row["supported_pass"] = row["passed"] and signed
    stable = {}
    for candidate, v in product(CANDIDATES, STOCKS):
        by_backend = {b: all(result[b, candidate, v, s] for s in SEEDS) for b in BACKENDS}
        stable.setdefault(candidate, {})[v] = dict(
            **by_backend, strict_with_signed=by_backend["strict"] and by_backend["signed"]
        )
    return rows, stable


def site_rows(data):
    return [
        dict(**dict(zip(ROW_KEY, key, strict=True)), period=label, **values)
        for key, periods in data.items()
        for label, values in periods.items()
    ]


def save(path, rows, empty_fields):
    if rows:
        return audit.save(path, rows)
    with path.open("x", encoding="utf8", newline="") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerow(empty_fields)
    return dict(count=0, sha=sha(path))


def run(args):
    from . import bridge_root_long as forecast

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    probe.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / BASE / "report").resolve()
        and not args.output.exists()
        and BASE == forecast.BASE
        and forecast.MODES == MODES
        and forecast.BACKENDS == BACKENDS
        and forecast.SEEDS == SEEDS
        and sha(forecast.PLAN) == forecast.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered B21b report",
    )
    source = scripts(source_files(forecast))
    records, receipts, originals = {}, {}, {}
    for seed in SEEDS:
        record, stamp = forecast.sealed(root, seed)
        verify(
            record["phase"] == "long"
            and record["seed"] == seed
            and tuple(record["sites"]) == SITES
            and record["runtime"] == ident,
            "B21b frozen long roster and runtime",
        )
        records[seed], receipts[str(seed)] = (
            record,
            dict(run=stamp, parent=record["parent"], probe=record["probe"], checkpoint=record["checkpoint"]),
        )
        original = root / forecast.assess.BASE / "assess" / "joint" / str(seed) / "long"
        originals[seed] = original, audit.read_json(original / "run.json", record["parent"])
    annual, windows, attempts, reference, ref_checks = readback(root, records, originals)
    verify(len(attempts) == len(SEEDS) * len(BACKENDS) * len(MODES) * len(SITES), "B21b full registered attempts")
    year_means, year_pairs = group_tables(annual, YEARS, ANNUAL_METRICS)
    window_means, window_pairs = group_tables(windows, long.WINDOWS, WINDOW_METRICS)
    gates, stable = stock_gates(window_pairs)
    costs = [
        dict(seed=s, **{k: records[s][k] for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "private_mib", "git")})
        for s in SEEDS
    ]
    tables = dict(
        REFERENCE_ANNUAL=reference,
        REFERENCE_CHECKS=ref_checks,
        ANNUAL=site_rows(annual),
        ANNUAL_MEANS=year_means,
        ANNUAL_PAIRS=year_pairs,
        WINDOWS=site_rows(windows),
        WINDOW_MEANS=window_means,
        WINDOW_PAIRS=window_pairs,
        STOCK_GATES=gates,
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] == "failed"],
        COST=costs,
    )
    verify(
        scripts(source_files(forecast)) == source
        and sha(forecast.PLAN) == forecast.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(
            sha(root / BASE / str(seed) / "run.json") == receipts[str(seed)]["run"]
            and sha(originals[seed][0] / "run.json") == receipts[str(seed)]["parent"]
            for seed in SEEDS
        ),
        "B21b source or run receipt changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in tables.items():
        fallback = (*ROW_KEY, "status", "reason") if name == "FAILURES" else (*ROW_KEY, "period")
        files[name] = save(args.output / ("BRIDGE_ROOT_LONG_" + name + ".tsv"), rows, fallback)
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=forecast.PLAN_SHA,
        evidence=receipts,
        sites=SITES,
        windows=long.WINDOWS,
        stable=stable,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", stable, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(args)
