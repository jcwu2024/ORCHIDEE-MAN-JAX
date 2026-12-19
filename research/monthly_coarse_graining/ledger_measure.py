"""Training-only mineral ledger diagnostics; negative storage is an infeasible forecast."""

import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import flux_run, ledger_run, shared_score
from . import shared_data as shared
from .compact_run import compile_checked, execute
from .compact_score import metrics
from .daily_fit import FIT_ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .shared_assess import protocol, provenance

MODELS = ("ledger_w0", "ledger_w1")
FLOWS = ("rain", "wet", "ground", "bare", "transpir", "soil_ae", "uptake", "runoff", "drainage")
STORES = ("soil_mm", "store")
N = 2190
PREFIX = 8
CPU_LIMIT = 450
PEAK_LIMIT_MIB = 1.3 * 1024


def water_deltas(start, daily):
    return np.diff(np.r_[start, daily])


def source_water(case, z):
    """Reconstruct source totals absent from the existing physical label packet."""
    from jax_orchidee.sechiba import hydrol

    dz = np.asarray(case.site.water.dz)
    verify(dz.shape == (11,) and abs(dz.sum() - 2000.0) < 1e-5, "warm mineral grid")
    weight = 0.5 * (dz + np.r_[dz[1:], 0.0])
    initial = case.state.fast.soil
    start = dict(soil_mm=float(np.asarray(initial.soil.mc) @ weight), store=float(initial.store))
    rain = np.asarray(case.days.air.precip_rain).sum(axis=1)
    soil = z["moisture"] @ weight
    store = z["store"]
    wet, bare, transpir = (z[k].sum(axis=1) for k in ("wet", "bare", "transpir"))
    runoff, drainage = (z["ledger." + k] for k in ("runoff", "drainage"))
    # Compact HYDROL root sinks sum to the total signed transpiration demand
    # iff the entering sum(us) is above 1e-8. The source records that sum as
    # humrel. The restart's us and every daily exiting us check the seam.
    initial_gate = float(np.asarray(initial.soil.us).sum()) > 1e-8
    np.testing.assert_array_equal(initial_gate, z["humrel"][0, 0] > 1e-8)
    np.testing.assert_array_equal(z["us"].sum(axis=1) > 1e-8, z["next_humrel"] > 1e-8)
    np.testing.assert_array_equal(z["humrel"][1:, 0], z["next_humrel"][:-1])
    uptake = np.where(z["humrel"] > 1e-8, z["transpir"], 0.0).sum(axis=1)
    ground = rain - wet - water_deltas(start["store"], store)
    ae = ground - water_deltas(start["soil_mm"], soil) - uptake - runoff - drainage
    # The existing physical daily packet retains the maximum absolute
    # half-hour residual per day, not the underlying signed residuals.
    bounds = 48.0 * (z["ledger.soil"] + z["ledger.canopy"])
    values = dict(
        rain=rain,
        wet=wet,
        bare=bare,
        transpir=transpir,
        ground=ground,
        soil_ae=ae,
        uptake=uptake,
        runoff=runoff,
        drainage=drainage,
        soil_mm=soil,
        store=store,
        clock=z["clock"],
        obs=z["obs"],
        ae_residual_bound=bounds,
    )
    info = dict(
        initial=start,
        storage=storage_domain(soil, z["clock"], float(hydrol.USDA_MCR[1] * weight.sum()), start["soil_mm"]),
        source_reconstruction=dict(
            max_daily_ae_residual_bound_mm=float(bounds.max()),
            cumulative_ae_residual_bound_mm=float(bounds.sum()),
            max_daily_ground_residual_bound_mm=float((48 * z["ledger.canopy"]).max()),
            cumulative_ground_residual_bound_mm=float((48 * z["ledger.canopy"]).sum()),
            max_exit_us_humrel_difference=float(np.max(np.abs(z["us"].sum(axis=1) - z["next_humrel"]))),
            initial_us_humrel_difference=float(np.asarray(initial.soil.us).sum() - z["humrel"][0, 0]),
            bare_minus_reconstructed_ae_mm=float((bare - ae).sum()),
            bare_minus_reconstructed_ae_max_daily_mm=float(np.max(np.abs(bare - ae))),
            transpir_minus_gated_uptake_mm=float((transpir - uptake).sum()),
        ),
        source_closure=dict(
            max_half_hour_soil_mm=float(z["ledger.soil"].max()),
            max_half_hour_canopy_mm=float(z["ledger.canopy"].max()),
        ),
    )
    live = z["carbon.live_carbon"]
    obs = z["obs"]
    carbon_gap = (
        water_deltas(np.asarray(case.state.plant.carbon[:12]).sum(), live)
        - obs[:, 1]
        + z["carbon.death"]
        + z["carbon.turnover"]
    )
    info["source_closure"].update(
        live_carbon=gap_stats(carbon_gap),
        npp=gap_stats(obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]),
    )
    return values, info


def block(site, column, params, days, p, norm):
    """Same complete-horizon training primal as loss_trace; return only its daily record and state."""
    from . import ledger_model as model

    initial = model.begin(site, p, column)
    encoded = model.encode(p, norm, days)
    return model._scan(site, initial, params, encoded, p, norm, trace=False, remat=True, training=True)


def simulate(case, params, p, norm, cache):
    import jax

    from . import ledger_model as model

    initial = model.begin(case.site, p, case.state)
    args = jax.block_until_ready(jax.device_put((case.site, case.state, params, case.days, p, norm)))
    key = flux_run.signature(args)
    build = None
    if key not in cache:
        cache[key], build = compile_checked(block, *args)
    (end, daily), timing = execute(cache[key], *args)
    fields = package.flatten(jax.device_get(daily))
    initial, end = jax.device_get((initial, end))
    return initial, end, fields, dict(timing=timing, build=build)


def gap_stats(gap):
    return dict(max_abs=float(np.max(np.abs(gap))), signed_sum=float(gap.sum()), absolute_sum=float(np.abs(gap).sum()))


def closure(fields, initial, end, case):
    """Independently close all ledgers but preserve a negative mineral trajectory."""
    from jax_orchidee.sechiba import hydrol

    common = flux_run.audit(fields, initial.canopy, end.canopy, case.days)
    soil, store = fields["soil_mm"], fields["store"]
    start = dict(soil_mm=float(initial.soil_mm), store=float(initial.canopy.store))
    dz = np.asarray(case.site.water.dz)
    depth = float((0.5 * (dz + np.r_[dz[1:], 0.0])).sum())
    capacity, mcr = float(hydrol.USDA_MCS[1] * depth), float(hydrol.USDA_MCR[1] * depth)
    verify(np.all(case.site.heat.njsc == 2) and dz.shape == (11,), "warm grid")
    verify(0.0 <= start["soil_mm"] <= capacity + 1e-8 and np.all(soil <= capacity + 1e-8), "upper domain")
    verify(np.all(fields["runoff"] >= 0.0) and np.all(fields["drainage"] >= 0.0), "signed release")
    np.testing.assert_array_equal(np.asarray(end.soil_mm), soil[-1])
    delta = water_deltas(start["soil_mm"], soil)
    dc = water_deltas(start["store"], store)
    release = fields["soil_ae"] + fields["uptake"] + fields["runoff"] + fields["drainage"]
    obs = fields["obs"]
    live_gap = (
        water_deltas(np.asarray(initial.canopy.plant.carbon[:12]).sum(), fields["carbon.live_carbon"])
        - obs[:, 1]
        + fields["carbon.death"]
        + fields["carbon.turnover"]
    )
    npp_gap = obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]
    gaps = dict(
        soil=delta - fields["ground"] + release,
        water=delta + dc + fields["wet"] + release - fields["rain"],
        canopy=dc + fields["wet"] + fields["ground"] - fields["rain"],
        model_water=fields["water_residual"],
        model_carbon=fields["carbon.balance"],
        live_carbon=live_gap,
        npp=npp_gap,
    )
    balances = {k: gap_stats(v) for k, v in gaps.items()}
    verify(max(x["max_abs"] for x in balances.values()) < 1e-8, "closure excluding lower storage gate")
    common.update(independent_closure=balances, initial=start, soil_capacity_mm=capacity, uniform_mcr_mm=mcr)
    return common


def storage_domain(soil, clock, mcr, initial):
    negative = soil < 0.0
    low = soil < mcr
    first = int(np.flatnonzero(negative)[0]) if negative.any() else None
    below = mcr - soil[low]
    i = int(np.argmin(soil))
    return dict(
        initial_mm=initial,
        end_mm=float(soil[-1]),
        min_mm=float(soil[i]),
        min_clock=int(clock[i]),
        max_mm=float(soil.max()),
        uniform_mcr_mm=mcr,
        negative_days=int(negative.sum()),
        negative_max_deficit_mm=max(0.0, -float(soil[i])),
        negative_sum_deficit_mm_days=float(-soil[negative].sum()),
        first_negative_index=first,
        first_negative_clock=None if first is None else int(clock[first]),
        below_mcr_days=int(low.sum()),
        below_mcr_max_deficit_mm=float(below.max(initial=0.0)),
        below_mcr_sum_deficit_mm_days=float(below.sum()),
        initial_mcr_deficit_mm=max(0.0, mcr - initial),
    )


def comparison(ref, actual, start, end):
    """Compare cumulative supply/release terms and stock changes over a prefix."""
    result = {}
    for name in FLOWS:
        x, y = ref[name][:end], actual[name][:end]
        physical, predicted = float(x.sum()), float(y.sum())
        result[name] = dict(
            physical=physical,
            predicted=predicted,
            error=predicted - physical,
            abs_daily_error_sum=float(np.abs(x - y).sum()),
            max_daily_error=float(np.abs(x - y).max(initial=0.0)),
        )
    for name in STORES:
        x, y = ref[name][:end], actual[name][:end]
        physical = float(x[-1]) if end else start[name]
        predicted = float(y[-1]) if end else start[name]
        result[name] = dict(
            physical=physical,
            predicted=predicted,
            error=predicted - physical,
            change_physical=physical - start[name],
            change_predicted=predicted - start[name],
            min_physical=float(x.min()) if end else start[name],
            min_predicted=float(y.min()) if end else start[name],
            max_daily_error=float(np.abs(x - y).max(initial=0.0)),
        )
    return result


def crossing(ref, actual, start, first):
    if first is None:
        return None
    previous = start["soil_mm"] if first == 0 else float(actual["soil_mm"][first - 1])
    day = {
        k: dict(
            physical=float(ref[k][first]),
            predicted=float(actual[k][first]),
            error=float(actual[k][first] - ref[k][first]),
        )
        for k in (*FLOWS, *STORES)
    }
    return dict(
        complete_days_before=first,
        before=comparison(ref, actual, start, first),
        through=comparison(ref, actual, start, first + 1),
        day=day,
        previous_mm=previous,
        available_before_release_mm=previous
        + day["ground"]["predicted"]
        - day["soil_ae"]["predicted"]
        - day["uptake"]["predicted"],
    )


def forecast_metrics(ref, fields, checks):
    start = checks["initial"]
    domain = storage_domain(fields["soil_mm"], fields["clock"], checks["uniform_mcr_mm"], start["soil_mm"])
    return dict(
        storage=domain,
        water=comparison(ref, fields, start, len(fields["clock"])),
        before_deficit=crossing(ref, fields, start, domain["first_negative_index"]),
        carbon=metrics(ref["obs"], fields["obs"]),
        audit=checks,
    )


def checked_fits(args, roster):
    loaded = {}
    for name in MODELS:
        folder = args.pilot / name
        receipt = provenance(folder, None, roster)
        fit = ledger_run.load_weights(folder, receipt["step"])
        verify(fit.receipt == receipt, "final weight provenance")
        meta = json.loads(fit.report)
        verify(meta["days"] == N and meta["experiment"]["feedback"] == (name == "ledger_w1"), "training contract")
        loaded[name] = fit
    return loaded


def run(args):
    import psutil

    verify(psutil.virtual_memory().available > 8 * 2**30, "at least 8 GiB available before computation")
    args.output.mkdir(parents=True, exist_ok=False)
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [16] and os.getenv("PJRT_NPROC") == "1", "CPU16 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")), "one thread"
    )
    from jax.experimental.checkify import JaxRuntimeError

    from .ledger_assess import Ledger

    t, c = perf_counter(), process_time()
    roster = shared.roster(args.panel, "train", PREFIX)
    fits = checked_fits(args, roster)
    source_names = Ledger.sources + ("ledger_measure",)
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(source_names),
        roster=roster,
        fit={name: f.receipt for name, f in fits.items()},
        method="diagnostic training primal, nonnegative soil gate disabled",
        models=MODELS,
        arms=FIT_ARMS,
        sites={},
    )
    cache = {}
    for row in roster["rows"]:
        code = row["site"]
        if row["status"] != "admitted":
            record["sites"][code] = dict(status="physical_" + row["status"], reason=row["reason"])
            continue
        case = shared.load_case(args.panel, ident, record["physics"], row)
        entry = dict(status="diagnostic", source=row, arms={})
        dest = args.output / code
        dest.mkdir()
        physical, forecasts = {}, {name: {} for name in MODELS}
        for arm in FIT_ARMS:
            params, z = shared.reference(args.panel, row, case, arm)
            ref, ref_info = source_water(case, z)
            physical[arm] = ref["obs"]
            ref_info["sha"] = package.save_npz(dest / f"{arm}-physical.npz", ref)
            output = dict(physical=ref_info, models={}, parameters=params.tolist())
            for name, f in fits.items():
                result = {}
                try:
                    initial, final, fields, timing = simulate(case, params, f.p, f.norm, cache)
                    np.testing.assert_array_equal(fields["clock"], ref["clock"])
                    checks = closure(fields, initial, final, case)
                    np.testing.assert_allclose(
                        [checks["initial"][k] for k in STORES],
                        [ref_info["initial"][k] for k in STORES],
                        rtol=0.0,
                        atol=1e-10,
                    )
                    result = forecast_metrics(ref, fields, checks)
                    result.update(
                        status="diagnostic_complete",
                        **timing,
                        daily=package.save_npz(dest / f"{name}-{arm}.npz", fields),
                        final=package.save_npz(dest / f"{name}-{arm}-end.npz", package.flatten(dict(column=final))),
                    )
                    forecasts[name][arm] = fields["obs"]
                except (JaxRuntimeError, FloatingPointError, AssertionError, ValueError) as exc:
                    result = dict(status="diagnostic_failed", reason=f"{type(exc).__name__}: {exc}")
                output["models"][name] = result
                domain = result.get("storage", {})
                print(code, arm, name, result["status"], domain.get("min_mm"), domain.get("negative_days"), flush=True)
                verify(proc.memory_info().peak_wset / 2**20 < PEAK_LIMIT_MIB, "peak memory ceiling")
                verify(process_time() - c < CPU_LIMIT, "CPU budget ceiling")
            entry["arms"][arm] = output
            del z
        entry["diagnostic_score"] = {
            name: shared_score.score(physical, forecast)
            for name, forecast in forecasts.items()
            if set(forecast) == set(FIT_ARMS)
        }
        record["sites"][code] = entry
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        write(args.output / "run.json", record)
    verify(record["source"] == scripts(source_names), "diagnostic sources changed")
    verify(
        all(provenance(args.pilot / name, None, roster) == f.receipt for name, f in fits.items()), "training changed"
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))


def read_completed(folder):
    raw = (folder / "run.json").read_bytes()
    report = json.loads(raw)
    complete = json.loads((folder / "complete.json").read_bytes())
    verify(complete == dict(run=sha(raw), group="train"), "completed training diagnostic or strict evaluation")
    return report, sha(raw)


def compare_fields(a, b):
    verify(set(a) == set(b), "strict daily field set")
    differences = {}
    discrete = {}
    for k, x in a.items():
        y = b[k]
        verify(x.shape == y.shape and x.dtype == y.dtype, "strict field shape/dtype")
        if x.dtype.kind in "biu":
            discrete[k] = int(np.count_nonzero(x != y))
        else:
            differences[k] = float(np.max(np.abs(x - y), initial=0.0))
    maximum = max(differences.values(), default=0.0)
    identical_discrete = not any(discrete.values())
    return dict(
        all_exact=maximum == 0.0 and identical_discrete,
        max_abs=maximum,
        fields=differences,
        discrete_mismatches=discrete,
        passed=maximum < 1e-8 and identical_discrete,
    )


def strict_comparison(args):
    """Verify both completed independent strict evaluations, including failed arms."""
    diag, digest = read_completed(args.output)
    verify(diag["roster"]["group"] == "train" and diag["roster"]["prefix"] == PREFIX, "training scope")
    rows = {}
    reports, digests, scores = {}, {}, {}
    for name in MODELS:
        strict = args.pilot / ("eval_" + name)
        report, proof = read_completed(strict)
        verify(
            report["candidate"]["fit"] == diag["fit"][name]
            and report["roster"] == diag["roster"]
            and report["candidate"]["backend"] == "ledger"
            and report["candidate"]["protocol"] == protocol()
            and report["candidate"]["physics"] == diag["physics"]
            and all(diag["source"].get(k) == v for k, v in report["candidate"]["source"].items()),
            "strict candidate contract",
        )
        reports[name], digests[name] = report, proof
        scores[name] = {}
    for code, entry in diag["sites"].items():
        if entry["status"] != "diagnostic":
            verify(all(r["sites"][code]["status"] == entry["status"] for r in reports.values()), "physical admission")
            rows[code] = dict(status=entry["status"], reason=entry["reason"])
            continue
        row = {name: dict(arms={}) for name in MODELS}
        physical = {}
        forecast = {name: {} for name in MODELS}
        for arm, result in entry["arms"].items():
            dest = args.output / code
            physical[arm] = package.read_npz(dest / f"{arm}-physical.npz", result["physical"]["sha"])["obs"]
            for name in MODELS:
                strict = reports[name]["sites"][code]["arms"][arm]
                diagnostic = result["models"][name]
                out = dict(status=strict["status"], diagnostic_status=diagnostic["status"])
                if strict["status"] == "ok":
                    verify(diagnostic["status"] == "diagnostic_complete", "strict success missing diagnostic")
                    verify(diagnostic["storage"]["negative_days"] == 0, "strict success despite negative diagnostic")
                    strict_folder = args.pilot / ("eval_" + name) / code
                    expected = package.read_npz(strict_folder / f"{arm}.npz", strict["daily"])
                    actual = package.read_npz(dest / f"{name}-{arm}.npz", diagnostic["daily"])
                    a = package.read_npz(strict_folder / f"{arm}-end.npz", strict["final"])
                    b = package.read_npz(dest / f"{name}-{arm}-end.npz", diagnostic["final"])
                    out.update(daily=compare_fields(expected, actual), final=compare_fields(a, b))
                    forecast[name][arm] = expected["obs"]
                    out["zero_day_mismatches"] = int(
                        np.count_nonzero((expected["obs"][:, 0] == 0) != (actual["obs"][:, 0] == 0))
                    )
                else:
                    reason = strict["reason"]
                    out["reason"] = reason
                    out["diagnostic_first_negative_clock"] = diagnostic.get("storage", {}).get("first_negative_clock")
                    match = re.search(r"soil water deficit at (\d+)", reason)
                    out["strict_negative_clock"] = int(match.group(1)) if match else None
                    out["negative_clock_matches"] = (
                        out["diagnostic_first_negative_clock"] == out["strict_negative_clock"] if match else None
                    )
                row[name]["arms"][arm] = out
        for name in MODELS:
            row[name]["status"] = reports[name]["sites"][code]["status"]
            if set(forecast[name]) == set(FIT_ARMS):
                score = shared_score.score(physical, forecast[name])
                verify(score == reports[name]["sites"][code]["score"], "strict saved score")
                row[name]["score"] = score
                scores[name][code] = score
        rows[code] = row
    common = [s for s in scores[MODELS[0]] if all(s in scores[name] for name in MODELS)]
    common_scores = (
        {name: shared_score.summarize({s: scores[name][s] for s in common}) for name in MODELS} if common else {}
    )
    summary = {}
    for name in MODELS:
        planned = [r[name] for r in rows.values() if name in r]
        arms = [a for r in planned for a in r["arms"].values()]
        summary[name] = dict(
            complete_sites=sum(r["status"] == "ok" for r in planned),
            successful_arms=sum(a["status"] == "ok" for a in arms),
            failed_arms=sum(a["status"] != "ok" for a in arms),
            failed_negative_clocks_match=sum(a.get("negative_clock_matches") is True for a in arms),
            strict_daily_all_exact=sum(a["daily"]["all_exact"] for a in arms if a["status"] == "ok"),
            strict_daily_passed=sum(a["daily"]["passed"] for a in arms if a["status"] == "ok"),
            strict_final_passed=sum(a["final"]["passed"] for a in arms if a["status"] == "ok"),
        )
    result = dict(
        diagnostic=digest, strict=digests, sites=rows, summary=summary, common_sites=common, common_scores=common_scores
    )
    write(args.output / "strict_comparison.json", result)
    print(
        summary,
        common,
        {name: {k: v["metrics"][k]["mean"] for k in ("A", "D")} for name, v in common_scores.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "pilot", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=16)
    p.add_argument("--compare-strict", action="store_true")
    args = p.parse_args()
    if args.compare_strict:
        strict_comparison(args)
    else:
        run(args)
