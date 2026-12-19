"""Strict frozen-model forecasts on the remaining training sites and fixed long cases."""

import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import long_panel, long_shared, shared_assess, shared_data, shared_score
from .compact_score import metrics
from .daily_fit import FIT_ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODELS = ("dry1", "bare0", "bare1")
PREFIX = 8
PLANNED = 32
DAYS = 2190
CPU_LIMIT = 1100
PEAK_MIB = 1.8 * 1024
MIN_VIRTUAL_KIB = 9 * 1024**2
ZEROS = ("physical_zeros", "predicted_zeros", "missed_zeros", "false_zeros")


def tail_roster(full, training):
    verify(full["group"] == training["group"] == "train", "training partition only")
    verify(full["selection"] == training["selection"] and full["prefix"] is None, "same training selection")
    verify(
        training["prefix"] == PREFIX and len(training["rows"]) == PREFIX and len(full["rows"]) == PLANNED,
        "fixed pilot and full cohort",
    )
    verify(full["rows"][:PREFIX] == training["rows"], "pilot roster must be the exact leading subset")
    return dict(selection=full["selection"], group="train", excluded_prefix=PREFIX, rows=full["rows"][PREFIX:])


def backends():
    from .bare_fit import Bare
    from .dry_assess import Dry

    return dict(dry1=Dry, bare0=Bare, bare1=Bare)


def bind_candidate(pilot, name, backend, roster, physics):
    """Bind final training bytes, the previous strict prefix and the exact weight file."""
    fit, evaluated = pilot / name, pilot / ("eval_" + name)
    raw = (evaluated / "run.json").read_bytes()
    completed = json.loads((evaluated / "complete.json").read_bytes())
    report = json.loads(raw)
    verify(
        completed == dict(run=sha(raw), group="train") and report["roster"] == roster and report["freeze"] is None,
        "completed strict training-prefix evaluation",
    )
    verify(Path(report["fit_path"]).resolve() == fit.resolve(), "prefix fit path")
    ck = shared_assess.provenance(fit, None, roster)
    candidate = shared_assess.fingerprint(backend.name, ck, physics, scripts(backend.sources))
    verify(report["candidate"] == candidate, "strict prefix candidate identity")
    meta = json.loads((fit / "run.json").read_bytes())
    verify(meta["days"] == DAYS and meta["experiment"]["restrict"] is True, "same six-year restricted model")
    if name.startswith("bare"):
        verify(meta["experiment"]["supervise"] is (name == "bare1"), "matched bare supervision")
    selected = meta["checkpoints"][str(ck["step"])]
    verify(
        Path(selected["file"]).name == selected["file"]
        and long_panel.file_sha(fit / selected["file"]) == ck["weights"],
        "final selected weight file",
    )
    admitted = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    verify(len(admitted) == 7 and all(report["sites"][s]["status"] == "ok" for s in admitted), "35 prior strict arms")
    verify(all(set(report["sites"][s]["arms"]) == set(FIT_ARMS) for s in admitted), "ordinary prefix arms")
    return dict(
        candidate=candidate,
        strict_report=sha(raw),
        weight_file=selected["file"],
        fit=str(fit.resolve()),
        strict=str(evaluated.resolve()),
    ), report


def resource_guard(proc, start_cpu, *, check_virtual=False):
    verify(process_time() - start_cpu < CPU_LIMIT, "1100 CPU-second budget exhausted")
    verify(proc.memory_info().peak_wset / 2**20 < PEAK_MIB, "1.8 GiB peak working-set budget exhausted")
    if check_virtual:
        verify(long_panel.free_virtual_kib() > MIN_VIRTUAL_KIB, "free virtual memory <= 9 GiB")


def gpp_relative(diag):
    percent = diag["periods"]["all"]["metrics"]["GPP"]["percent"]
    return None if percent is None else abs(percent)


def relative_summary(values):
    finite = [float(x) for x in values if x is not None]
    return dict(
        n=len(values),
        defined=len(finite),
        undefined=len(values) - len(finite),
        mean_abs_percent=float(np.mean(finite)) if finite else None,
        median_abs_percent=float(np.median(finite)) if finite else None,
        max_abs_percent=max(finite) if finite else None,
    )


def summarize_arms(arms, *, planned, admitted):
    ok = [a for a in arms if a["status"] == "ok"]
    zeros = {k: sum(a["diagnostics"]["periods"]["all"][k] for a in ok) for k in ZEROS}
    zeros["denominator_days"] = sum(a["diagnostics"]["periods"]["all"]["days"] for a in ok)
    closure = {k: max(a["closure"][k] for a in ok) for k in (ok[0]["closure"] if ok else ())}
    return dict(
        planned=planned,
        physically_admitted=admitted,
        successful=len(ok),
        model_failed=len(arms) - len(ok),
        physical_failed=planned - admitted,
        gpp_abs_relative=relative_summary([gpp_relative(a["diagnostics"]) for a in ok]),
        zeros=zeros,
        max_closure=closure,
        min_step_mm=min((a["mineral"]["min_step_mm"] for a in ok), default=None),
        total_dry_steps=sum(a["mineral"]["dry_steps"] for a in ok),
        total_blocked_steps=sum(a["mineral"]["blocked_steps"] for a in ok),
        below_mcr_days=sum(a["mineral"]["below_mcr_days"] for a in ok),
        max_abs_cumulative_water_mm=max((abs(a["mineral"]["cumulative_water_residual_mm"]) for a in ok), default=None),
        max_abs_cumulative_soil_mm=max((abs(a["mineral"]["cumulative_soil_residual_mm"]) for a in ok), default=None),
        arm_cpu_s=sum(sum(s["cpu_s"] for s in a["samples"]) for a in ok),
        arm_wall_s=sum(sum(s["wall_s"] for s in a["samples"]) for a in ok),
    )


def summarize_six(sites, rows):
    planned = len(rows)
    admitted = sum(r["status"] == "admitted" for r in rows)
    per_model = {}
    for name, table in sites.items():
        arm_rows = {arm: [e["arms"][arm] for e in table.values() if "arms" in e] for arm in FIT_ARMS}
        per_model[name] = dict(
            sites=shared_score.summary(table),
            arms={arm: summarize_arms(v, planned=planned, admitted=admitted) for arm, v in arm_rows.items()},
            all_arms=summarize_arms(
                [a for v in arm_rows.values() for a in v],
                planned=planned * len(FIT_ARMS),
                admitted=admitted * len(FIT_ARMS),
            ),
            site_cpu_s=sum(e.get("cpu_s", 0.0) for e in table.values()),
            site_wall_s=sum(e.get("wall_s", 0.0) for e in table.values()),
        )
    common = [r["site"] for r in rows if all(sites[name][r["site"]]["status"] == "ok" for name in MODELS)]
    arm_common = {
        arm: [
            r["site"]
            for r in rows
            if all(sites[name][r["site"]].get("arms", {}).get(arm, {}).get("status") == "ok" for name in MODELS)
        ]
        for arm in FIT_ARMS
    }
    common_score = (
        {
            name: dict(
                score=shared_score.summarize({s: sites[name][s]["score"] for s in common}),
                base=summarize_arms(
                    [sites[name][s]["arms"]["base"] for s in common], planned=len(common), admitted=len(common)
                ),
            )
            for name in MODELS
        }
        if common
        else {}
    )
    common_arms = {
        name: {
            arm: summarize_arms(
                [sites[name][s]["arms"][arm] for s in selected], planned=len(selected), admitted=len(selected)
            )
            for arm, selected in arm_common.items()
        }
        for name in MODELS
    }
    return dict(
        planned_sites=planned,
        admitted_sites=admitted,
        models=per_model,
        common_complete_sites=common,
        common_complete_scores=common_score,
        common_arm_sites=arm_common,
        common_arm_scores=common_arms,
    )


def percent_period(period):
    return {
        **period,
        "relative_percent": {
            k: period["error"][k] / x * 100 if x != 0.0 else None for k, x in period["physical"].items()
        },
    }


def period_bounds(n):
    verify(n == long_panel.PRIMARY_YEARS * 365, "primary 48-year horizon")
    return {"first24": (0, 24 * 365), "last24": (24 * 365, n)}


def gaps(values):
    return dict(
        max_abs=float(np.max(np.abs(values))), signed_sum=float(np.sum(values)), abs_sum=float(np.sum(np.abs(values)))
    )


def compare_supply(physical, modeled):
    verify(
        physical.shape == modeled.shape
        and np.all((0 <= physical) & (physical <= 48))
        and np.all((0 <= modeled) & (modeled <= 48)),
        "daily supply count",
    )
    delta = modeled.astype(np.int64) - physical.astype(np.int64)
    return dict(
        physical=int(physical.sum()),
        forecast=int(modeled.sum()),
        difference=int(delta.sum()),
        differing_days=int(np.count_nonzero(delta)),
        daily_count_mae=float(np.mean(np.abs(delta))),
        physical_zero_supply_days=int((physical == 0).sum()),
        forecast_zero_supply_days=int((modeled == 0).sum()),
    )


def half_metrics(case, reference, forecast, audit):
    """Carbon scores plus independent daily signed water/carbon budgets in each half."""
    dz = np.asarray(case.site.water.dz)
    weight = 0.5 * (dz + np.r_[dz[1:], 0.0])
    initial_soil = float(np.asarray(case.state.fast.soil.soil.mc) @ weight)
    initial_store = float(case.state.fast.soil.store)
    initial_live = float(np.asarray(case.state.plant.carbon[:12]).sum())
    physical_soil = reference["moisture"] @ weight
    mcr = audit["mineral"]["uniform_mcr_mm"]
    soil_change = np.diff(np.r_[initial_soil, forecast["soil_mm"]])
    canopy_change = np.diff(np.r_[initial_store, forecast["store"]])
    release = sum(forecast[k] for k in ("soil_ae", "uptake", "runoff", "drainage"))
    live_change = np.diff(np.r_[initial_live, forecast["carbon.live_carbon"]])
    source_live_change = np.diff(np.r_[initial_live, reference["carbon.live_carbon"]])
    obs, ref = forecast["obs"], reference["obs"]
    signed = dict(
        soil=soil_change - forecast["ground"] + release,
        water=soil_change + canopy_change + forecast["wet"] + release - forecast["rain"],
        canopy=canopy_change + forecast["wet"] + forecast["ground"] - forecast["rain"],
        model_water=forecast["water_residual"],
        live_carbon=live_change - obs[:, 1] + forecast["carbon.death"] + forecast["carbon.turnover"],
        model_carbon=forecast["carbon.balance"],
        npp=obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1],
    )
    source_carbon = dict(
        live_carbon=source_live_change - ref[:, 1] + reference["carbon.death"] + reference["carbon.turnover"],
        npp=ref[:, 0] - ref[:, 4] - ref[:, 5] - ref[:, 1],
    )
    rows = {}
    for name, (start, stop) in period_bounds(len(ref)).items():
        sl = slice(start, stop)
        first = long_panel.START_YEAR + start // 365
        last = long_panel.START_YEAR + stop // 365 - 1
        m = forecast["soil_mm"][sl]
        source_m = physical_soil[sl]
        rows[name] = dict(
            carbon=percent_period(long_shared.period_summary(ref[sl], obs[sl], first, last)),
            supply=compare_supply(reference["ledger.water_available"][sl], forecast["supplied"][sl]),
            dry_steps=int(forecast["dry_steps"][sl].sum()),
            blocked_steps=int(forecast["blocked_steps"][sl].sum()),
            negative_steps=int(forecast["negative_steps"][sl].sum()),
            modeled_soil=dict(
                min_daily_mm=float(m.min()),
                min_step_mm=float(forecast["min_step_mm"][sl].min()),
                end_mm=float(m[-1]),
                below_mcr_days=int((m < mcr).sum()),
            ),
            physical_soil=dict(
                min_daily_mm=float(source_m.min()),
                end_mm=float(source_m[-1]),
                below_mcr_days=int((source_m < mcr).sum()),
            ),
            water_flows={
                k: float(forecast[k][sl].sum())
                for k in ("rain", "wet", "ground", "transpir", "bare", "soil_ae", "uptake", "runoff", "drainage")
            },
            physical_release={k: float(reference["ledger." + k][sl].sum()) for k in ("runoff", "drainage")},
            closure={
                **{k: gaps(v[sl]) for k, v in signed.items()},
                "max_soil_step_mm": float(forecast["step_balance"][sl].max()),
            },
            physical_closure={
                **{k: gaps(v[sl]) for k, v in source_carbon.items()},
                **{
                    k + "_max_step": float(np.abs(reference["ledger." + k][sl]).max())
                    for k in ("soil", "canopy", "evaporation", "energy")
                },
            },
        )
    return rows


def long_forecast(args, site, name, case, target, predictor, prefix_report, backend_info, admitted_years):
    from jax.experimental.checkify import JaxRuntimeError

    base = prefix_report["sites"][site]["arms"]["base"]
    verify(base["status"] == "ok" and np.array_equal(base["parameters"], case.params), "strict prefix base parameters")
    saved = long_panel.read_checked(Path(backend_info["strict"]) / site / "base.npz", base["daily"])
    np.testing.assert_array_equal(saved["clock"], case.days.end_clock[:DAYS])
    start, cpu = perf_counter(), process_time()
    row = dict(years=admitted_years, days=admitted_years * 365, training_daily=base["daily"])
    try:
        end, predicted, audit = predictor(case, case.params)
    except (JaxRuntimeError, FloatingPointError, ValueError, AssertionError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        match = re.search(r"(?:at|ending) (\d+)", reason)
        row.update(status="model_failed", reason=reason, failure_clock=int(match.group(1)) if match else None)
    else:
        np.testing.assert_array_equal(predicted["clock"], target["clock"])
        verify(int(end.clock) == target["clock"][-1], "full forecast clock")
        prefix = long_shared.prefix_compare(saved, predicted)
        folder = args.output / "long" / site / name
        folder.mkdir(parents=True)
        row.update(
            status="ok" if prefix["pass_all"] else "prefix_failed",
            prefix=prefix,
            audit=audit,
            periods=long_shared.summaries(target["obs"], predicted["obs"]),
            halves=half_metrics(case, target, predicted, audit),
            daily=package.save_npz(folder / "daily.npz", predicted),
            final=package.save_npz(folder / "final.npz", package.flatten(dict(column=end))),
        )
    row.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
    return row


def summarize_long(sites):
    result = {}
    for name in MODELS:
        rows = [s["models"].get(name, {}) for s in sites.values()]
        result[name] = dict(
            planned=len(long_panel.SITES),
            physical_admitted=sum(s["physical"]["primary_status"] == "pass" for s in sites.values()),
            complete=sum(r.get("status") == "ok" for r in rows),
            status={site: s["models"].get(name, {}).get("status", "pending") for site, s in sites.items()},
            forecast_cpu_s=sum(r.get("cpu_s", 0.0) for r in rows),
            forecast_wall_s=sum(r.get("wall_s", 0.0) for r in rows),
        )
    return result


def run(args):
    verify(long_panel.free_virtual_kib() > MIN_VIRTUAL_KIB, "free virtual memory <= 9 GiB")
    args.output.mkdir(parents=True, exist_ok=False)
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [20] and os.getenv("PJRT_NPROC") == "1", "CPU20 x64 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")), "one thread"
    )
    begin, cpu = perf_counter(), process_time()
    record = dict(**identity(args), runtime=ident, models=MODELS)
    verify(record["physics"] == long_panel.PHYSICS, "long physical tree")
    prefix = shared_data.roster(args.panel, "train", PREFIX)
    full = shared_data.roster(args.panel, "train")
    tail = tail_roster(full, prefix)
    backend_classes = backends()
    bound = {
        name: bind_candidate(args.pilot, name, backend_classes[name], prefix, record["physics"]) for name in MODELS
    }
    shared_cache = {}
    predictors = {}
    for name, (info, _) in bound.items():
        predictors[name] = backend_classes[name](args.pilot / name, info["candidate"]["fit"])
        verify(predictors[name].restrict is True, "same strictly restricted forward")
        predictors[name].cache = shared_cache
    source_names = tuple(
        dict.fromkeys(
            [s for cls in backend_classes.values() for s in cls.sources]
            + ["long_panel", "long_shared", "bare_generalize"]
        )
    )
    record.update(
        source=scripts(source_names),
        training_prefix=prefix,
        full_training_roster=full,
        candidates={k: v[0] for k, v in bound.items()},
        six_year=dict(roster=tail, sites={name: {} for name in MODELS}),
        long=dict(physical_manifest=long_panel.file_sha(args.physical / "manifest.json"), sites={}),
    )
    record["cpu_budget_s"] = CPU_LIMIT
    record["peak_budget_mib"] = PEAK_MIB
    six = record["six_year"]["sites"]

    def progress():
        record.update(
            wall_s=perf_counter() - begin, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        resource_guard(proc, cpu)

    for row in tail["rows"]:
        site = row["site"]
        if row["status"] != "admitted":
            for name in MODELS:
                six[name][site] = dict(status="physical_" + row["status"], reason=row["reason"])
            progress()
            print("six_year", site, "physical_" + row["status"], flush=True)
            continue
        resource_guard(proc, cpu, check_virtual=True)
        case = shared_data.load_case(args.panel, ident, record["physics"], row)
        for name, predictor in predictors.items():
            start, c = perf_counter(), process_time()
            model_folder = args.output / "six_year" / name
            model_folder.mkdir(parents=True, exist_ok=True)
            entry = shared_assess.evaluate(args.panel, row, case, predictor, model_folder / site)
            entry.update(cpu_s=process_time() - c, wall_s=perf_counter() - start)
            six[name][site] = entry
            progress()
            sc = entry.get("score", {})
            print(
                "six_year",
                site,
                name,
                entry["status"],
                sc.get("A"),
                sc.get("D"),
                record["cpu_s"],
                record["peak_mib"],
                flush=True,
            )
        del case
    record["six_year"]["summary"] = summarize_six(six, tail["rows"])
    progress()
    print(
        "six_year_finished",
        {k: v["sites"]["successful"] for k, v in record["six_year"]["summary"]["models"].items()},
        flush=True,
    )

    for site in long_panel.SITES:
        years, physical = long_shared.fixed_physics(args.physical, site)
        entry = dict(physical=physical, models={})
        record["long"]["sites"][site] = entry
        if years is None:
            entry["models"] = {name: dict(status="physical_failed") for name in MODELS}
            progress()
            print("long", site, "physical_failed", flush=True)
            continue
        verify(years == long_panel.PRIMARY_YEARS, "primary 48-year panel only")
        resource_guard(proc, cpu, check_virtual=True)
        start, c = perf_counter(), process_time()
        try:
            case, target, proof = long_shared.verify_and_load(args, site, years, ident)
        except (ValueError, AssertionError, OSError, KeyError) as exc:
            entry["models"] = {
                name: dict(status="verification_failed", reason=f"{type(exc).__name__}: {exc}") for name in MODELS
            }
            progress()
            continue
        entry.update(
            case=case.origin,
            physical_daily=proof["control"]["daily"],
            proof=proof,
            verification_cpu_s=process_time() - c,
            verification_wall_s=perf_counter() - start,
        )
        progress()
        for name, predictor in predictors.items():
            resource_guard(proc, cpu, check_virtual=True)
            info, prefix_report = bound[name]
            entry["models"][name] = long_forecast(args, site, name, case, target, predictor, prefix_report, info, years)
            progress()
            print(
                "long",
                site,
                name,
                entry["models"][name]["status"],
                entry["models"][name].get("reason", ""),
                record["cpu_s"],
                record["peak_mib"],
                flush=True,
            )
        del case, target
    record["long"]["summary"] = summarize_long(record["long"]["sites"])
    verify(record["source"] == scripts(source_names), "source changed during forecasts")
    verify(
        record["long"]["physical_manifest"] == long_panel.file_sha(args.physical / "manifest.json"),
        "long source changed",
    )
    verify(
        all(
            bind_candidate(args.pilot, name, backend_classes[name], prefix, record["physics"])[0] == bound[name][0]
            for name in MODELS
        ),
        "final candidate changed",
    )
    verify(shared_data.roster(args.panel, "train") == full, "training cohort changed")
    progress()
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))


def verify_archive(args):
    """Read the retained trajectories, matching training labels and closed receipts."""
    start, cpu = perf_counter(), process_time()
    raw = (args.output / "run.json").read_bytes()
    report = json.loads(raw)
    verify(
        json.loads((args.output / "complete.json").read_bytes()) == dict(run=sha(raw), group="train"), "completed run"
    )
    verify(report["source"] == scripts(tuple(report["source"])), "archive source identity")
    verify(
        tail_roster(shared_data.roster(args.panel, "train"), shared_data.roster(args.panel, "train", PREFIX))
        == report["six_year"]["roster"],
        "same training rows",
    )
    counts = dict(six_daily=0, six_final=0, six_score=0, long_daily=0, long_final=0, long_prefix=0)
    sites = report["six_year"]["sites"]
    for row in report["six_year"]["roster"]["rows"]:
        if row["status"] != "admitted":
            continue
        site = row["site"]
        physical = {}
        clocks = {}
        for arm in FIT_ARMS:
            path = args.panel / "labels" / site / (arm + ".npz")
            verify(long_panel.file_sha(path) == row["arms"][arm], "training physical label digest")
            with np.load(path, allow_pickle=False) as data:
                physical[arm] = data["obs"]
                clocks[arm] = data["clock"]
                verify(clocks[arm].shape == (DAYS,) and np.all(np.diff(clocks[arm]) == 48), "six-year source clock")
        for name in MODELS:
            entry = sites[name][site]
            predicted = {}
            folder = args.output / "six_year" / name / site
            for arm, a in entry["arms"].items():
                if a["status"] != "ok":
                    continue
                values = package.read_npz(folder / (arm + ".npz"), a["daily"])
                final = package.read_npz(folder / (arm + "-end.npz"), a["final"])
                np.testing.assert_array_equal(values["clock"], clocks[arm])
                verify(int(final["column.clock"]) == values["clock"][-1], "final cursor")
                verify(
                    metrics(physical[arm], values["obs"]) == a["diagnostics"]["periods"]["all"],
                    "recomputed daily metrics",
                )
                predicted[arm] = values["obs"]
                counts["six_daily"] += 1
                counts["six_final"] += 1
            if entry["status"] == "ok":
                verify(shared_score.score(physical, predicted) == entry["score"], "recomputed six-year A/D")
                counts["six_score"] += 1
    for site, entry in report["long"]["sites"].items():
        if entry["physical"]["primary_status"] != "pass":
            continue
        _, _, control, _ = long_panel.output_paths(args.physical, site, long_panel.PRIMARY_YEARS)
        physical = long_panel.read_checked(control / "daily.npz", entry["physical_daily"])
        for name, row in entry["models"].items():
            if row["status"] not in ("ok", "prefix_failed"):
                continue
            folder = args.output / "long" / site / name
            daily = package.read_npz(folder / "daily.npz", row["daily"])
            final = package.read_npz(folder / "final.npz", row["final"])
            np.testing.assert_array_equal(daily["clock"], physical["clock"])
            verify(int(final["column.clock"]) == daily["clock"][-1], "long final clock")
            verify(long_shared.summaries(physical["obs"], daily["obs"]) == row["periods"], "long base period metrics")
            prefix = long_panel.read_checked(args.pilot / ("eval_" + name) / site / "base.npz", row["training_daily"])
            verify(long_shared.prefix_compare(prefix, daily) == row["prefix"], "long prefix proof")
            for half, (a, b) in period_bounds(len(daily["obs"])).items():
                period = long_shared.period_summary(
                    physical["obs"][a:b], daily["obs"][a:b], 1963 + a // 365, 1963 + b // 365 - 1
                )
                verify(percent_period(period) == row["halves"][half]["carbon"], "long half metrics")
                verify(
                    compare_supply(physical["ledger.water_available"][a:b], daily["supplied"][a:b])
                    == row["halves"][half]["supply"],
                    "long supply score",
                )
            counts["long_daily"] += 1
            counts["long_final"] += 1
            counts["long_prefix"] += 1
    result = dict(run=sha(raw), counts=counts, cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
    write(args.output / "archive_verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "physical", "pilot", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=20)
    p.add_argument("--verify-archive", action="store_true")
    args = p.parse_args()
    if args.verify_archive:
        verify_archive(args)
    else:
        run(args)
