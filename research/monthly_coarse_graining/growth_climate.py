"""Station-level associations from the frozen 1961–2010 P3-M96 evaluation."""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

# Set the command-line BLAS environment before importing NumPy or SciPy.
# ruff: noqa: E402
for thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    if __name__ == "__main__":
        os.environ[thread_var] = "1"

import numpy as np
from scipy.stats import rankdata

from . import (
    growth_plan,
    large_eval,
    large_eval_report,
    large_eval_score,
    large_results,
    large_run,
    teacher50_source,
    teacher50_store,
    teacher_bulk,
    teacher_bulk_inputs,
)
from .delivery_capture import sha, verify

HERE = Path(__file__).resolve().parent
ANNUAL_PIN = "a0067ce2be211258dfeb9e9cfc3939cc1a6321249c41e09321ad48934ed765a7"
MODES = {"strict": 66, "signed": 74}
PERIODS = {"1961-1970": slice(0, 10), "1971-1995": slice(10, 35), "1996-2010": slice(35, 50)}
LATE = "1996-2010"
STOCK = large_eval_score.STOCK
FLUX = large_eval_score.CARBON[2:]
PROCESS = large_eval_score.PROCESS
PARAMS = (*teacher_bulk.AXES, "ARJV")
WEATHER = ("temp_air", "precip_rain", "qair", "pb", "swdown")
MONTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
CLIMATE = (
    "air_temp_C",
    "air_temp_month_sd_K",
    "rain_mm_year",
    "rain_month_daily_cv",
    "air_q_g_kg",
    "vpd_kPa",
    "swdown_W_m2",
)


def climate(data):
    """Equal years on the model's noleap clock, with rain already in mm per half hour."""
    t, rain, q, pb, sw = (data[k] for k in WEATHER)
    verify(
        all(
            x.ndim == 2
            and x.shape == t.shape
            and x.shape[0] % 365 == 0
            and x.shape[0] > 0
            and x.shape[1] == 48
            and np.isfinite(x).all()
            for x in (t, rain, q, pb, sw)
        ),
        "meteorological values",
    )
    verify(t.min() > 273.15 and rain.min() >= 0 and q.min() >= 0 and pb.min() > 300, "meteorological units")
    tc = t - 273.15
    es = 0.6108 * np.exp(17.27 * tc / (tc + 237.3))
    e = (pb / 10.0) * q / (0.622 + 0.378 * q)
    vpd = np.maximum(es - e, 0)
    starts = np.r_[0, MONTHS.cumsum()[:-1]]

    def monthly_normal(daily):
        sums = np.add.reduceat(daily.reshape(-1, 365), starts, axis=1)
        return sums.mean(axis=0) / MONTHS

    mt = monthly_normal(t.mean(axis=1))
    mr = monthly_normal(rain.sum(axis=1))
    return dict(
        zip(
            CLIMATE,
            (
                tc.mean(),
                mt.std(),
                rain.sum() / (len(t) // 365),
                mr.std() / mr.mean() if mr.mean() else 0.0,
                q.mean() * 1000.0,
                vpd.mean(),
                sw.mean(),
            ),
            strict=True,
        )
    )


def weather_features(root, site, spec, row):
    """Match the configuration and clock first. Decompress climate variables one block at a time."""
    folder = teacher_bulk_inputs.inputs(root, site)
    if site in teacher50_store.SITES:
        receipt, pin = teacher50_store.receipt(folder, "input", site, teacher50_source.SOURCES, spec["inputs"])
    else:
        receipt, pin = teacher_bulk.receipt(folder, "input", site, teacher_bulk_inputs.SOURCES, spec["inputs"])
    verify(receipt["initial_clock"] == 0 and receipt["paper"]["site"] == site and pin == spec["inputs"], "input link")
    paper = receipt["paper"]
    params = (*paper["parameter_readback"], paper["arjv"])
    np.testing.assert_array_equal(params, (*row["params"], row["arjv"]))
    indices = np.asarray(receipt["forcing_indices"]).reshape(-1)
    verify(indices.shape == (2,), "forcing cell")
    verify(tuple(receipt["blocks"]) == tuple(map(str, teacher50_store.ENDS)), "half-hour block list")
    years = receipt["years"]
    verify(
        [(r["year"], r["first"], r["last"], r["days"]) for r in years]
        == [(y, 1 + i * 17520, (i + 1) * 17520, 365) for i, y in enumerate(range(1961, 2011))],
        "weather dates",
    )
    blocks = {k: np.empty((18250, 48), np.float64) for k in WEATHER}
    salinity = None
    for i, (end, block) in enumerate(receipt["blocks"].items()):
        first = int(end) - 4
        verify((block["first"], block["last"]) == (first, int(end)), "half-hour block interval")
        blob = teacher50_store.origin.verified(folder / f"half-{end}.npz", block["half"])
        nd = teacher50_store.DAYS
        seq = np.arange(i * nd * 48 + 1, (i + 1) * nd * 48 + 1).reshape(nd, 48)
        with np.load(io.BytesIO(blob), allow_pickle=False) as contents:
            np.testing.assert_array_equal(seq, contents["istp"])
            salt = contents["salinity"]
            verify(salt.shape == (1,) and np.isfinite(salt).all(), "salinity")
            if salinity is None:
                salinity = float(salt[0])
            verify(float(salt[0]) == salinity, "changing static salinity")
            for k in WEATHER:
                values = contents[k]
                verify(values.shape == (nd, 48) and values.dtype == np.float64, "half-hour field " + k)
                blocks[k][i * nd : (i + 1) * nd] = values
    return dict(
        forcing_i=int(indices[0]),
        forcing_j=int(indices[1]),
        salinity_native=salinity,
        **dict(zip(PARAMS, params, strict=True)),
        **climate(blocks),
        input_pin=pin,
    )


def period_metrics(physical, forecast, process, years):
    first, stop, _ = years.indices(len(physical))
    ref, pred = physical[years], forecast[years]
    err = pred - ref
    initial = np.zeros(2) if first == 0 else physical[first - 1, :2]
    initial_error = np.zeros(2) if first == 0 else forecast[first - 1, :2] - initial
    ref_growth = physical[stop - 1, :2] - initial
    bias = err.mean(axis=0)
    np.testing.assert_allclose(bias[3], bias[2] - bias[4] - bias[5], rtol=1e-9, atol=1e-8)
    verify(np.all(physical[-1, :2] > 0), "zero physical terminal stock")
    mae = np.abs(err).mean(axis=0)
    fields = {}
    for label, values, cols in (
        ("stock_ref", ref[:, :2].mean(axis=0), STOCK),
        ("stock_mae", mae[:2], STOCK),
        ("stock_mae_frac_terminal_ref", mae[:2] / physical[-1, :2], STOCK),
        ("stock_end_bias", err[-1, :2], STOCK),
        ("growth_ref", ref_growth, STOCK),
        ("growth_bias", err[-1, :2] - initial_error, STOCK),
        ("flux_ref", ref[:, 2:].mean(axis=0), FLUX),
        ("flux_bias", bias[2:], FLUX),
        ("flux_abs_bias", abs(bias[2:]), FLUX),
        ("flux_mae", mae[2:], FLUX),
        ("process_mae", process[years].mean(axis=0), PROCESS),
    ):
        fields.update((label + "_" + k, float(v)) for k, v in zip(cols, values, strict=True))
    return fields


def rank_cor(x, y, given=None):
    """Spearman association, optionally controlling ranked physical magnitude."""
    a, b = (rankdata(v).astype(float) for v in (x, y))
    a -= a.mean()
    b -= b.mean()
    if given is not None:
        c = rankdata(given).astype(float)
        c -= c.mean()
        norm = c @ c
        if norm:
            a -= c * (c @ a / norm)
            b -= c * (c @ b / norm)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return None if denom <= 1.0e-12 else float(np.clip((a @ b) / denom, -1, 1))


def association(rows, x, y, context, keep):
    a, b = (np.array([r[k] for r in rows]) for k in (x, y))
    lower, upper = np.quantile(a, [0.25, 0.75])
    low = a <= lower
    high = a >= upper
    # No artificial separation where tied predictor values occupy both tails.
    good_tails = lower < upper
    loo = [rank_cor(np.delete(a, i), np.delete(b, i)) for i in range(len(rows))]
    loo = [v for v in loo if v is not None]
    return dict(
        predictor=x,
        response=y,
        n=len(rows),
        rho=rank_cor(a, b),
        rho_loo_min=min(loo, default=None),
        rho_loo_max=max(loo, default=None),
        n_trimmed=int(keep.sum()),
        rho_trimmed=rank_cor(a[keep], b[keep]),
        context=context,
        rho_given_context=rank_cor(a, b, [r[context] for r in rows]) if context else None,
        q25_x=lower if good_tails else None,
        q75_x=upper if good_tails else None,
        median_y_at_low_x=float(np.median(b[low])) if good_tails else None,
        median_y_at_high_x=float(np.median(b[high])) if good_tails else None,
        n_low_x=int(low.sum()) if good_tails else None,
        n_high_x=int(high.sum()) if good_tails else None,
    )


def relationships(rows, trim):
    keep = np.array([r["site"] not in trim for r in rows])
    specs = []
    for stock in STOCK:
        for prefix, context in (
            ("stock_mae", "stock_ref"),
            ("stock_mae_frac_terminal_ref", ""),
            ("growth_bias", "growth_ref"),
            ("stock_end_bias", "stock_ref"),
        ):
            y = prefix + "_" + stock
            confound = context + "_" + stock if context else ""
            specs.extend(("climate", x, y, confound) for x in CLIMATE)
            specs.extend(("parameter", x, y, confound) for x in PARAMS)
        for process in PROCESS:
            x = "process_mae_" + process
            for prefix, context in (("stock_mae", "stock_ref"), ("growth_bias", "growth_ref")):
                specs.append(("process_stock", x, prefix + "_" + stock, context + "_" + stock))
        for flux in FLUX:
            specs.append(("carbon_growth", "flux_bias_" + flux, "growth_bias_" + stock, "growth_ref_" + stock))
    for process in PROCESS:
        x = "process_mae_" + process
        for flux in FLUX:
            for prefix in ("flux_bias", "flux_abs_bias"):
                specs.append(("process_carbon", x, prefix + "_" + flux, "flux_ref_" + flux))
    specs.extend(("climate_parameter", x, y, "") for x in CLIMATE for y in PARAMS)
    return [dict(family=family, **association(rows, x, y, ctx, keep)) for family, x, y, ctx in specs]


def stage_summary(rows, trim):
    fields = [key for key in rows[0] if key.startswith(("stock_", "growth_", "flux_", "process_"))]
    keep = np.array([r["site"] not in trim for r in rows])
    out = []
    for key in fields:
        x = np.array([r[key] for r in rows])
        q25, median, q75 = np.quantile(x, [0.25, 0.50, 0.75])
        out.append(
            dict(
                metric=key,
                n=len(x),
                mean=float(np.mean(x)),
                q25=q25,
                median=median,
                q75=q75,
                mean_trimmed=float(x[keep].mean()),
                median_trimmed=float(np.median(x[keep])),
            )
        )
    return out


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, output, proc):
    start = perf_counter()
    manifest = growth_plan.manifest()
    annual = json.loads(teacher50_store.origin.verified(HERE / "LARGE_ANNUAL_MANIFEST.json", ANNUAL_PIN))
    verify(annual["source"] == growth_plan.D3, "annual roster source")
    model = manifest["models"]["P3-m96"]
    folder, record, eval_pin = large_run.read(
        root, "P3", "m96", "eval", large_eval.SOURCES, pin=model["evaluation"]["report"]
    )
    ds = large_run.data.Dataset(root, "P3", manifest["release"])
    groups = large_results.admitted_groups(ds.roster)
    verify(
        record["fit"] == model["training"]["joint"]["final"]
        and record["release"] == manifest["release"]
        and record["roster"] == ds.roster
        and tuple(record["trained"]) == ds.sites
        and tuple(annual["eligible"]) == groups["long"]
        and len(groups["long"]) == 74,
        "training-side endpoint",
    )
    selected = annual["common"]
    for mode, count in MODES.items():
        verify(
            selected[mode] == [s for s in groups["long"] if s in selected[mode]] and len(selected[mode]) == count,
            "fixed common station list",
        )
    verify(selected["signed"] == annual["eligible"], "signed long coverage")
    feature_rows, station_rows, coverage, summary_rows, assoc_rows = [], [], [], [], []
    original = {}
    trim = {}
    for site in annual["eligible"]:
        own = large_eval_report.read_site(folder / site, site, ds.roster[site], record["sites"][site])
        feature = dict(
            site=site,
            training_expansion=next(k for k in ("initial", "second", "third") if site in groups[k]),
            **weather_features(root, site, ds.roster[site], own),
        )
        feature_rows.append(feature)
        for mode in MODES:
            call = own["modes"][mode]["calls"]["full"]
            accepted = site in selected[mode]
            coverage.append(
                dict(
                    site=site,
                    mode=mode,
                    in_fixed_common=accepted,
                    m96_status=call["status"],
                    first_failure_clock=call["first_failure_clock"],
                    negative_days=call["negative_days"],
                    reason=call.get("reason"),
                )
            )
            if not accepted:
                continue
            stock, process = own["series"][mode]
            verify(stock is not None and process is not None, "missing fixed complete trajectory")
            original[site, mode] = (own["target"], stock, process)
            for period, years in PERIODS.items():
                station_rows.append(
                    dict(site=site, mode=mode, period=period, **period_metrics(own["target"], stock, process, years))
                )
        verify(proc.memory_info().peak_wset < 3 * 2**30, "readback exceeded memory limit")
        print(site, flush=True)
    features = {r["site"]: r for r in feature_rows}
    for mode in MODES:
        ids = selected[mode]
        ref, pred, process = (np.stack(parts) for parts in zip(*(original[s, mode] for s in ids), strict=True))
        check_annual(mode, ref, pred, process, annual)
        trim[mode] = sorted(
            {ids[i] for k in range(2) for i in np.argsort(np.abs(pred[:, -1, k] - ref[:, -1, k]), kind="stable")[-3:]}
        )
        for period in PERIODS:
            rows = [
                dict(r, **{k: v for k, v in features[r["site"]].items() if k != "site"})
                for r in station_rows
                if (r["mode"], r["period"]) == (mode, period)
            ]
            verify([r["site"] for r in rows] == ids, "period station order")
            summary_rows.extend(dict(mode=mode, period=period, **r) for r in stage_summary(rows, trim[mode]))
            if period == LATE:
                assoc_rows.extend(dict(mode=mode, **r) for r in relationships(rows, trim[mode]))
    output.mkdir(parents=True, exist_ok=False)
    tables = dict(
        site_features=feature_rows,
        age_stations=station_rows,
        age_summary=summary_rows,
        associations=assoc_rows,
        coverage=coverage,
    )
    digests = {}
    for name, table in tables.items():
        path = output / (name + ".tsv")
        write_table(path, table)
        digests[path.name] = sha(path.read_bytes())
    import jax_orchidee

    receipt = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.executable,
        module=jax_orchidee.__file__,
        command=sys.argv,
        script=sha(Path(__file__).read_bytes()),
        evaluation=eval_pin,
        fit=model["training"]["joint"]["final"],
        release=manifest["release"],
        annual_manifest=ANNUAL_PIN,
        eligible=annual["eligible"],
        common=selected,
        trim_worst_three_absolute_2010_each_stock=trim,
        outputs=digests,
        affinity=proc.cpu_affinity(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - start,
    )
    encoded = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
    (output / "run.json").write_bytes(encoded)
    print("Complete", output, sha(encoded), flush=True)


def check_annual(mode, ref, pred, process, manifest):
    raw = teacher50_store.origin.verified(HERE / "LARGE_ANNUAL.tsv", manifest["annual"])
    table = csv.DictReader(io.StringIO(raw.decode()), delimiter="\t")
    rows = [r for r in table if r["model"] == "P3-m96" and r["mode"] == mode]
    verify([int(r["year"]) for r in rows] == list(range(1961, 2011)), "published annual coverage")
    verify(all(int(r["n"]) == len(ref) and int(r["eligible"]) == 74 for r in rows), "published denominator")
    err = pred - ref
    for prefix, values, cols in (
        ("ref", ref, large_eval_score.CARBON),
        ("mae", abs(err), large_eval_score.CARBON),
        ("bias", err, large_eval_score.CARBON),
        ("mae", process, PROCESS),
    ):
        expected = [[float(r[prefix + "_" + key]) for key in cols] for r in rows]
        np.testing.assert_allclose(values.mean(axis=0), expected, rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity([18])
    run(args.root, args.output, proc)
