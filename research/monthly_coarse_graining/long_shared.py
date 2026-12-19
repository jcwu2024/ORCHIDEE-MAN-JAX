"""Fixed training-only long-horizon evaluation of a completed shared predictor.

The physical evidence and trained model must already be frozen. Each admitted
case is rolled continuously from its original initial column using the public
assessment backend. Only compact period summaries and provenance are written.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import long_panel

OBS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
FLUX = (0, 1, 4, 5)
STOCK = (2, 3)


def backend_class(name):
    if name == "daily":
        from .shared_assess import Daily

        return Daily
    if name == "rooted":
        from .rooted_assess import Rooted

        return Rooted
    if name == "flux":
        from .flux_assess import Flux

        return Flux
    raise ValueError(f"unsupported shared evaluation backend: {name}")


def fixed_training_candidate(fit, training):
    """Bind only a completed training-report candidate, with the final checkpoint."""
    from . import shared_assess
    from .delivery_capture import sha, verify
    from .fit_water import scripts

    raw = (training / "run.json").read_bytes()
    report = json.loads(raw)
    complete = json.loads((training / "complete.json").read_bytes())
    verify(
        complete["run"] == sha(raw) and complete["group"] == report["roster"]["group"] == "train",
        "completed training assessment required",
    )
    verify(Path(report["fit_path"]).resolve() == fit.resolve(), "training assessment fit path")
    backend = backend_class(report["candidate"]["backend"])
    ck = shared_assess.provenance(fit, None, report["roster"])
    verify(ck == report["candidate"]["fit"], "assessment must use the completed final checkpoint")
    candidate = shared_assess.fingerprint(backend.name, ck, long_panel.PHYSICS, scripts(backend.sources))
    verify(candidate == report["candidate"], "assessment source, protocol or physics changed")
    rows = {row["site"]: row for row in report["roster"]["rows"]}
    verify(
        all(site in rows and rows[site]["status"] == "admitted" for site in long_panel.SITES),
        "fixed training cohort admission",
    )
    return backend, ck, candidate, {s: report["sites"][s] for s in long_panel.SITES}, sha(raw)


def fixed_physics(folder, site):
    """Keep the original 48-year denominator and its single predefined fallback."""
    long_panel.require(site in long_panel.SITES, "site outside fixed training-only list")
    manifest = long_panel.read_json(folder / "manifest.json")
    long_panel.require(
        manifest["fixed_sites"] == list(long_panel.SITES)
        and manifest["total"] == 4
        and manifest["primary_attempted"] == 4
        and manifest["physics"] == long_panel.PHYSICS,
        "finished fixed physical denominator required",
    )
    long_panel.require(
        manifest["source"] == long_panel.file_sha(long_panel.__file__), "physical verification source changed"
    )
    p = folder / f"{site}-{long_panel.PRIMARY_YEARS}-result.json"
    primary = long_panel.read_json(p)
    long_panel.require(
        primary["site"] == site
        and primary["years"] == long_panel.PRIMARY_YEARS
        and primary["status"] == manifest["primary_status"][site],
        "primary physical status",
    )
    record = dict(primary_status=primary["status"], primary_receipt=long_panel.file_sha(p))
    if primary["status"] != "pass":
        record.update(primary_failure_stage=primary.get("failure_stage"), primary_reason=primary.get("reason"))
        if long_panel.fallback_allowed(primary["status"]):
            q = folder / f"{site}-{long_panel.FALLBACK_YEARS}-result.json"
            fallback = long_panel.read_json(q)
            long_panel.require(
                fallback["site"] == site
                and fallback["years"] == long_panel.FALLBACK_YEARS
                and fallback["status"] == manifest["fallback_status"][site],
                "fallback physical status",
            )
            record.update(fallback_status=fallback["status"], fallback_receipt=long_panel.file_sha(q))
            if fallback["status"] == "pass":
                return long_panel.FALLBACK_YEARS, record
            record.update(fallback_failure_stage=fallback.get("failure_stage"), fallback_reason=fallback.get("reason"))
        return None, record
    return long_panel.PRIMARY_YEARS, record


def period_summary(reference, prediction, first_year, last_year):
    """Flux totals, terminal stocks, daily errors and zero-day gate for one interval."""
    a, b = np.asarray(reference), np.asarray(prediction)
    long_panel.require(
        a.shape == b.shape and a.ndim == 2 and a.shape[1] == 6 and len(a) > 0, "matching six-observation period"
    )
    long_panel.require(
        len(a) == (last_year - first_year + 1) * 365 and np.isfinite(a).all() and np.isfinite(b).all(),
        "period calendar or nonfinite values",
    )
    d = b - a
    physical, forecast = {}, {}
    for j, name in enumerate(OBS):
        physical[name] = float(a[:, j].sum() if j in FLUX else a[-1, j])
        forecast[name] = float(b[:, j].sum() if j in FLUX else b[-1, j])
    za, zb = a[:, 0] == 0.0, b[:, 0] == 0.0
    return dict(
        first_year=first_year,
        last_year=last_year,
        days=len(a),
        physical=physical,
        predicted=forecast,
        error={k: forecast[k] - physical[k] for k in OBS},
        daily_mae=dict(zip(OBS, np.mean(np.abs(d), axis=0).tolist(), strict=True)),
        daily_rmse=dict(zip(OBS, np.sqrt(np.mean(d * d, axis=0)).tolist(), strict=True)),
        zero=dict(
            physical=int(za.sum()),
            predicted=int(zb.sum()),
            difference=int(zb.sum() - za.sum()),
            mismatches=int((za != zb).sum()),
            false_zero=int((~za & zb).sum()),
            missed_zero=int((za & ~zb).sum()),
            denominator=len(a),
        ),
    )


def summaries(reference, prediction):
    """The full interval, first six, year seven onward, last six and every year."""
    n = len(reference)
    long_panel.require(
        n == len(prediction) and n in (long_panel.PRIMARY_YEARS * 365, long_panel.FALLBACK_YEARS * 365),
        "admitted physical horizon length",
    )
    years = n // 365
    start = long_panel.START_YEAR

    def window(a, b):
        return period_summary(reference[a * 365 : b * 365], prediction[a * 365 : b * 365], start + a, start + b - 1)

    return dict(
        full=window(0, years),
        first6=window(0, 6),
        year7_onward=window(6, years),
        last6=window(years - 6, years),
        annual=[window(i, i + 1) for i in range(years)],
    )


def prefix_compare(source, predicted):
    """Retain every prior training daily field and explicit observable predicates."""
    n = long_panel.PREFIX_YEARS * 365
    long_panel.require(set(source) == set(predicted), "saved assessment daily schema differs")
    fields = {}
    for k, a in source.items():
        b = predicted[k]
        long_panel.require(len(a) == n and len(b) >= n, f"prefix length: {k}")
        fields[k] = long_panel.field_report(a, b[:n], atol=long_panel.ATOL)
    a, b = source["obs"], predicted["obs"][:n]
    gates = {
        "zero_gpp": long_panel.field_report(a[:, 0] == 0, b[:, 0] == 0, atol=0),
        "negative_gpp": long_panel.field_report(a[:, 0] < 0, b[:, 0] < 0, atol=0),
    }
    for key in ("active", "supplied", "carbon.valid", "carbon.maintenance_uncut", "carbon.negative_half_hours"):
        if key in source:
            gates[key] = long_panel.field_report(source[key], predicted[key][:n], atol=0)
    result = long_panel.summarize_fields(fields)
    result.update(gates=gates, gate_pass=all(not row["mismatch"] for row in gates.values()))
    result["pass_all"] = result["pass_all"] and result["gate_pass"]
    return result


def verify_and_load(args, site, years, ident):
    from . import compact_package as package
    from .compact_run import interval
    from .shared_data import Case

    weather, case, control, weather_years = long_panel.output_paths(args.physical, site, years)
    # Recheck the admitted physical source and first six years while opening the
    # exact long case; independent physical quantities are the scoring targets.
    w = long_panel.verify_weather(args.panel, site, weather, weather_years)
    c = long_panel.verify_case(args.panel, site, case, weather, weather_years)
    p = long_panel.verify_control(args.panel, site, control, case, years)
    long_panel.require(w["pass_all"] and c["pass_all"] and p["pass_all"], "physical prefix admission changed")
    existing = long_panel.read_json(args.physical / f"{site}-{years}-result.json")
    long_panel.require(
        existing["verification"]["control"]["daily"] == p["daily"]
        and existing["verification"]["case"]["case"] == c["case"],
        "physical target changed after admission",
    )
    (static, state, params, days, weights, norm), origin, met = package.load(
        case, ident, long_panel.PHYSICS, learned=False
    )
    long_panel.require(
        weights is None and norm is None and int(state.clock) == long_panel.CLOCK, "physical-only initial state"
    )
    chosen = interval(days, int(state.clock), 0, years * 365)
    target = long_panel.read_checked(control / "daily.npz", p["daily"])
    long_panel.require(np.array_equal(target["clock"], chosen.end_clock), "physical target calendar")
    return Case(static, state, params, chosen, origin), target, dict(weather=w, initial=c, control=p)


def evaluate(args, site, years, predictor, training_row, ident):
    import psutil
    from jax.experimental.checkify import JaxRuntimeError

    proc = psutil.Process()
    start, cpu = perf_counter(), process_time()
    case, target, physical = verify_and_load(args, site, years, ident)
    base = training_row["arms"]["base"]
    long_panel.require(
        base["status"] == "ok" and np.array_equal(base["parameters"], case.params), "saved training baseline parameters"
    )
    saved = long_panel.read_checked(args.training / site / "base.npz", base["daily"])
    long_panel.require(np.array_equal(saved["clock"], case.days.end_clock[:2190]), "saved training prefix clock")
    report = dict(
        years=years,
        days=years * 365,
        case=case.origin,
        physical_prefix=dict(
            weather=physical["weather"]["samples"],
            initial=physical["initial"]["samples"],
            daily=physical["control"]["prefix"]["samples"],
            zero=physical["control"]["zero_gpp_gate"]["samples"],
        ),
        physical_daily=physical["control"]["daily"],
        training_daily=base["daily"],
    )
    try:
        end, predicted, audit = predictor(case, case.params)
    except (JaxRuntimeError, FloatingPointError, ValueError, AssertionError) as exc:
        report.update(status="model_failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    else:
        long_panel.require(
            np.array_equal(predicted["clock"], target["clock"]) and int(end.clock) == target["clock"][-1],
            "entire prediction clock",
        )
        report["prefix"] = prefix_compare(saved, predicted)
        report["audit"] = audit
        report["periods"] = summaries(target["obs"], predicted["obs"])
        report["status"] = "ok" if report["prefix"]["pass_all"] else "prefix_failed"
    report.update(
        wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    return report


def main():
    from .fit_water import scripts
    from .memory_inputs import runtime

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "physical", "fit", "training", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=20)
    args = parser.parse_args()
    long_panel.require(args.cpu == 20, "CPU20 required")
    long_panel.require(
        subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == long_panel.PHYSICS,
        "physics tree",
    )
    os.environ.update(long_panel.ENV)
    while long_panel.free_virtual_kib() <= long_panel.MIN_VIRTUAL_KIB:
        print("waiting for free virtual memory", flush=True)
        time.sleep(60)
    proc, ident = runtime(args)
    long_panel.require(proc.cpu_affinity() == [20], "CPU pin")
    backend, ck, candidate, rows, train_sha = fixed_training_candidate(args.fit, args.training)
    predictor = backend(args.fit, ck)
    args.output.mkdir(parents=True, exist_ok=False)
    start, cpu = perf_counter(), process_time()
    record = dict(
        format=1,
        fixed_sites=list(long_panel.SITES),
        candidate=candidate,
        fit=str(args.fit.resolve()),
        training=str(args.training.resolve()),
        training_report=train_sha,
        physical_manifest=long_panel.file_sha(args.physical / "manifest.json"),
        runtime=ident,
        python=sys.executable,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        command=sys.argv,
        method=long_panel.file_sha(Path(__file__)),
        sites={},
    )
    for site in long_panel.SITES:
        years, physical_status = fixed_physics(args.physical, site)
        if years is None:
            row = dict(status="physical_failed", physical=physical_status)
        else:
            while long_panel.free_virtual_kib() <= long_panel.MIN_VIRTUAL_KIB:
                print(site, "waiting for free virtual memory", flush=True)
                time.sleep(60)
            try:
                row = evaluate(args, site, years, predictor, rows[site], ident)
            except (ValueError, AssertionError, OSError, KeyError) as exc:
                row = dict(
                    status="verification_failed",
                    years=years,
                    reason=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
            row["physical"] = physical_status
        record["sites"][site] = row
        long_panel.save_json(args.output / f"{site}.json", row)
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - start, cpu_s=process_time() - cpu
        )
        long_panel.save_json(args.output / "run.json", record)
        print(site, row["status"], row.get("reason", ""), flush=True)
    long_panel.require(candidate["source"] == scripts(backend.sources), "evaluator source changed")
    long_panel.require(
        train_sha == long_panel.file_sha(args.training / "run.json")
        and ck["report"] == long_panel.file_sha(args.fit / "run.json"),
        "trained candidate report changed",
    )
    statuses = {s: r["status"] for s, r in record["sites"].items()}
    record["summary"] = dict(
        planned=len(long_panel.SITES),
        physical_admitted=sum(s != "physical_failed" for s in statuses.values()),
        successful=sum(s == "ok" for s in statuses.values()),
        statuses=statuses,
    )
    long_panel.save_json(args.output / "run.json", record)
    long_panel.save_json(
        args.output / "complete.json", dict(run=long_panel.file_sha(args.output / "run.json"), group="train")
    )
    print(record["summary"], flush=True)


if __name__ == "__main__":
    main()
