"""B22 annual independent readback of the neural CO2 exposure interventions."""

import argparse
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

from . import bridge_co2 as forecast
from . import bridge_report as audit
from . import bridge_root_long_report as parent
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = forecast.BASE
LONG = parent.long
MODES, CANDIDATES = tuple(forecast.SLOPES), ("hold", "half")
BACKENDS, SEEDS, SITES, YEARS, ROW_KEY = parent.BACKENDS, parent.SEEDS, parent.SITES, parent.YEARS, parent.ROW_KEY
WINDOWS = {**LONG.WINDOWS, "late10": (2001, 2010)}
SUPPLY = "h_mean_predicted"
ANNUAL_METRICS = (*parent.ANNUAL_METRICS, SUPPLY)
WINDOW_METRICS = (*parent.WINDOW_METRICS, SUPPLY)
GATE_METRICS = (
    "AGB_annual_mae",
    "BGB_annual_mae",
    "AGB_last_year_abs",
    "BGB_last_year_abs",
    "GPP_annual_mae",
    "NPP_annual_mae",
)


def source_files():
    return tuple(dict.fromkeys((*parent.source_files(forecast), "bridge_co2_report")))


def exposure_rows(key, source, item):
    """Recheck the annual receipt of the actual exposure proved by the predictor."""
    src = np.asarray(source, dtype=float)
    verify(src.shape == (len(YEARS),) and np.isfinite(src).all(), "B22 annual native CO2")
    np.testing.assert_allclose([src[:24].max(), src[-1]], [forecast.LIMIT, 387.99], rtol=0, atol=1e-7)
    verify((src[24:] > forecast.LIMIT).all(), "B22 future CO2 above the original training ceiling")
    mode = key[1]
    slope = forecast.SLOPES[mode]
    expected = src.copy()
    if mode != "full":
        expected[24:] = forecast.LIMIT + slope * (src[24:] - forecast.LIMIT)
    actual = None
    if item["status"] == "ok":
        actual = np.asarray(item["network_co2"], dtype=float)
        verify(actual.shape == src.shape and np.isfinite(actual).all(), "B22 actual network CO2 receipt")
        np.testing.assert_array_equal(actual[:24], src[:24])
        if mode == "full":
            np.testing.assert_array_equal(actual, src)
        else:
            np.testing.assert_allclose(actual[24:], expected[24:], rtol=0, atol=1e-10)
    header = dict(zip(ROW_KEY, key, strict=True))
    return [
        dict(
            **header,
            year=year,
            status=item["status"],
            slope=slope,
            physical_source_ppm=float(src[i]),
            expected_network_ppm=float(expected[i]),
            actual_network_ppm=float(actual[i]) if actual is not None else None,
            exposure_verified=actual is not None,
        )
        for i, year in enumerate(YEARS)
    ]


def extra_window(reference, prediction, annual):
    """The post-hoc 2001–2010 window retains the original score scaling and annual errors."""
    first, last = WINDOWS["late10"]
    start, stop = (first - YEARS[0]) * 365, (last - YEARS[0] + 1) * 365
    period = LONG.score_period(reference["obs"][start:stop], prediction["obs"][start:stop], first, last)
    row = parent.t_values(period)
    selected = [annual[y] for y in range(first, last + 1)]
    for v in parent.QUANTITIES:
        x = np.array([r[f"{v}_physical"] for r in selected])
        y = np.array([r[f"{v}_predicted"] for r in selected])
        d = y - x
        physical, predicted = (x[-1], y[-1]) if v in parent.STOCKS else (x.sum(), y.sum())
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
    for v in LONG.OBS:
        for metric in ("scale", "raw_rmse", "daily_mae", "daily_rmse"):
            row[f"{v}_{metric}"] = period[metric][v]
    row.update({f"zero_{k}": value for k, value in period["zero"].items()})
    count = sum(r["root_support_mismatch_days"] for r in selected)
    row.update(root_support_mismatch_days=count, root_support_mismatch_rate=count / (len(selected) * 365))
    return row


def scores(reference, prediction, saved):
    annual, windows = parent.scores(reference, prediction, saved)
    windows["late10"] = extra_window(reference, prediction, annual)
    supply = prediction["h_mean"]
    verify(supply.shape == (LONG.DAYS,) and np.isfinite(supply).all(), "B22 daily predicted supply")
    for year, value in zip(YEARS, supply.reshape(len(YEARS), 365).mean(1), strict=True):
        annual[year][SUPPLY] = float(value)
    for name, (first, last) in WINDOWS.items():
        windows[name][SUPPLY] = mean(annual[y][SUPPLY] for y in range(first, last + 1))
    return annual, windows


def read_forecast(path, item):
    result = parent.read_daily(path, item["daily"])
    with np.load(path, allow_pickle=False) as data:
        result["h_mean"] = data["h_mean"]
    return result


def readback(root, records, controls):
    annual, windows, exposure, attempts, ref_rows, ref_checks = {}, {}, [], [], [], []
    for site in SITES:
        references = {}
        for seed in SEEDS:
            entry = records[seed]["sites"][site]
            old = controls[seed]["sites"][site]
            verify(
                entry["site"] == site and all(entry[k] == old[k] for k in ("case", "params", "reference")),
                "B22 unchanged B21b physical inputs",
            )
            path = root / forecast.ref.BASE / str(seed) / site / "reference.npz"
            references[seed] = parent.read_daily(path, entry["reference"])
            ref_checks.append(
                dict(
                    seed=seed,
                    site=site,
                    case=entry["case"],
                    reference=entry["reference"],
                    params=entry["params"],
                    passed=True,
                )
            )
        for name in parent.DAILY_FIELDS:
            np.testing.assert_array_equal(
                references[43][name], references[71][name], err_msg=f"B22 {site} physical reference {name}"
            )
        left, right = (records[seed]["sites"][site] for seed in SEEDS)
        verify(
            left["case"] == right["case"] and left["params"] == right["params"],
            "B22 common original parameters and case",
        )
        np.testing.assert_array_equal(left["source_co2"], right["source_co2"])
        truth = parent.annual_quantities(references[43]["obs"])
        ref_rows.extend(
            dict(site=site, year=year, **{v: float(truth[v][i]) for v in parent.QUANTITIES})
            for i, year in enumerate(YEARS)
        )
        for seed, backend, mode in product(SEEDS, BACKENDS, MODES):
            key = backend, mode, seed, site
            entry = records[seed]["sites"][site]
            item = entry["forecasts"][backend][mode]
            control = item.get("control", {})
            attempts.append(
                dict(
                    **parent.record_attempt(key, item),
                    control_days=control.get("days"),
                    final_checked=control.get("final_checked"),
                    negative_days=item.get("negative_days"),
                )
            )
            exposure.extend(exposure_rows(key, entry["source_co2"], item))
            if item["status"] == "failed":
                verify(item["reason"], "B22 failure receipt")
                continue
            verify(
                item["status"] == "ok"
                and 0 <= control["max_abs"] <= 1e-8
                and control["days"] == (LONG.DAYS if mode == "full" else forecast.TRAIN)
                and control["final_checked"] == (mode == "full"),
                "B22 successful control receipt",
            )
            folder = root / BASE / str(seed) / site / backend
            prediction = read_forecast(folder / (mode + ".npz"), item)
            annual[key], windows[key] = scores(references[seed], prediction, item["periods"])
        print("CO2 readback", site, flush=True)
    return annual, windows, exposure, attempts, ref_rows, ref_checks


def group_tables(data, labels, metrics, *, sites=SITES, include_site_pairs=False):
    """Equal-site means and full-matched contrasts, with a common two-seed denominator."""
    absolute, pairs, site_pairs, direction = [], [], [], []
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
            keep = [s for s in available["full"] if s in available[candidate]]
            for metric in metrics:
                x, y = (values(m, keep, metric) for m in ("full", candidate))
                d = [b - a for a, b in zip(x, y, strict=True)]
                pairs.append(
                    dict(
                        **header,
                        baseline="full",
                        candidate=candidate,
                        metric=metric,
                        n=len(keep),
                        full_complete=len(available["full"]),
                        candidate_complete=len(available[candidate]),
                        missing=",".join(s for s in sites if s not in keep),
                        full_mean=mean(x) if keep else None,
                        candidate_mean=mean(y) if keep else None,
                        delta=mean(d) if keep else None,
                        lower=sum(z < 0 for z in d),
                        higher=sum(z > 0 for z in d),
                        equal=sum(z == 0 for z in d),
                    )
                )
                if include_site_pairs:
                    site_pairs.extend(
                        dict(**header, site=s, candidate=candidate, metric=metric, full=a, intervention=b, delta=z)
                        for s, a, b, z in zip(keep, x, y, d, strict=True)
                    )
        common = [s for s in sites if all(s in available[m] for m in MODES)]
        for metric in metrics:
            full, half, hold = (values(m, common, metric) for m in ("full", "half", "hold"))
            direction.append(
                dict(
                    **header,
                    metric=metric,
                    n=len(common),
                    missing=",".join(s for s in sites if s not in common),
                    full=mean(full) if common else None,
                    half=mean(half) if common else None,
                    hold=mean(hold) if common else None,
                    half_between=sum(min(a, c) <= b <= max(a, c) for a, b, c in zip(full, half, hold, strict=True)),
                    opposite_direction=sum((b - a) * (c - a) < 0 for a, b, c in zip(full, half, hold, strict=True)),
                )
            )
    return absolute, pairs, site_pairs, direction


def gains(pairs, expected=8, minimum=5):
    selected = {
        (r["backend"], r["candidate"], r["seed"], r["metric"]): r
        for r in pairs
        if r["period"] == "future24" and r["seed"] in SEEDS and r["metric"] in GATE_METRICS
    }
    outcome, rows = {}, []
    for backend, candidate, seed in product(BACKENDS, CANDIDATES, SEEDS):
        fields = {m: selected[backend, candidate, seed, m] for m in GATE_METRICS}
        first = fields[GATE_METRICS[0]]
        verify(
            all(
                row["n"] == first["n"] and row["missing"] == first["missing"] and row["expected"] == first["expected"]
                for row in fields.values()
            ),
            "B22 equal paired gate denominators",
        )
        complete = first["n"] == first["expected"] == expected
        stocks = {
            v: complete
            and fields[f"{v}_annual_mae"]["delta"] < 0
            and fields[f"{v}_annual_mae"]["lower"] >= minimum
            and fields[f"{v}_last_year_abs"]["delta"] <= 0
            for v in parent.STOCKS
        }
        flux = {v: complete and fields[f"{v}_annual_mae"]["delta"] <= 0 for v in ("GPP", "NPP")}
        passed = all((*stocks.values(), *flux.values()))
        outcome[backend, candidate, seed] = passed
        rows.append(
            dict(
                backend=backend,
                candidate=candidate,
                seed=seed,
                expected=expected,
                n=first["n"],
                missing=first["missing"],
                **{v + "_passed": p for v, p in {**stocks, **flux}.items()},
                **{f"{m}_delta": row["delta"] for m, row in fields.items()},
                **{f"{v}_annual_mae_lower": fields[f"{v}_annual_mae"]["lower"] for v in parent.STOCKS},
                passed=passed,
            )
        )
    for row in rows:
        row["signed_support"] = outcome["signed", row["candidate"], row["seed"]]
        row["supported_pass"] = row["passed"] and row["signed_support"]
    stable = {}
    for m in CANDIDATES:
        by_backend = {b: all(outcome[b, m, s] for s in SEEDS) for b in BACKENDS}
        stable[m] = dict(**by_backend, strict_with_signed=by_backend["strict"] and by_backend["signed"])
    return rows, stable


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    forecast.ref.probe.trace.batch_parents.check_runtime(args, ids)
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / BASE / "report").resolve()
        and not args.output.exists()
        and sha(forecast.PLAN) == forecast.PLAN_SHA
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B22 registered report",
    )
    source = scripts(source_files())
    records, controls, evidence = {}, {}, {}
    for seed in SEEDS:
        record, digest = forecast.sealed(root, seed)
        verify(
            record["seed"] == seed and record["runtime"] == ident and tuple(record["sites"]) == SITES,
            "B22 same fixed sites and runtime",
        )
        control = audit.read_json(root / forecast.ref.BASE / str(seed) / "run.json", record["control"])
        records[seed], controls[seed] = record, control
        evidence[str(seed)] = dict(
            run=digest, control=record["control"], parent=record["parent"], checkpoint=record["checkpoint"]
        )
    annual, windows, exposure, attempts, ref_rows, ref_checks = readback(root, records, controls)
    verify(
        len(attempts) == len(SEEDS) * len(BACKENDS) * len(MODES) * len(SITES)
        and len(exposure) == len(attempts) * len(YEARS),
        "B22 registered attempt and exposure count",
    )
    annual_means, annual_pairs, _, annual_direction = group_tables(annual, YEARS, ANNUAL_METRICS)
    window_means, window_pairs, site_pairs, window_direction = group_tables(
        windows, WINDOWS, WINDOW_METRICS, include_site_pairs=True
    )
    gates, stable = gains(window_pairs)
    cost = [
        dict(seed=s, **{k: records[s][k] for k in ("cpu", "cpu_s", "wall_s", "peak_mib", "private_mib", "git")})
        for s in SEEDS
    ]
    tables = dict(
        REFERENCE_ANNUAL=ref_rows,
        REFERENCE_CHECKS=ref_checks,
        ANNUAL=parent.site_rows(annual),
        ANNUAL_MEANS=annual_means,
        ANNUAL_PAIRS=annual_pairs,
        ANNUAL_DIRECTION=annual_direction,
        WINDOWS=parent.site_rows(windows),
        WINDOW_MEANS=window_means,
        WINDOW_PAIRS=window_pairs,
        WINDOW_SITE_PAIRS=site_pairs,
        WINDOW_DIRECTION=window_direction,
        GAINS=gates,
        EXPOSURE=exposure,
        ATTEMPTS=attempts,
        FAILURES=[r for r in attempts if r["status"] == "failed"],
        COST=cost,
    )
    verify(
        scripts(source_files()) == source
        and sha(forecast.PLAN) == forecast.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(
            sha(root / BASE / str(s) / "run.json") == evidence[str(s)]["run"]
            and sha(root / forecast.ref.BASE / str(s) / "run.json") == evidence[str(s)]["control"]
            for s in SEEDS
        ),
        "B22 unchanged inputs",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: parent.save(
            args.output / ("BRIDGE_CO2_REPORT_" + name + ".tsv"),
            rows,
            (*ROW_KEY, "status", "reason") if name == "FAILURES" else (*ROW_KEY, "period"),
        )
        for name, rows in tables.items()
    }
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=forecast.PLAN_SHA,
        evidence=evidence,
        sites=SITES,
        windows=WINDOWS,
        slopes=forecast.SLOPES,
        limit=forecast.LIMIT,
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
