"""Independent fixed 189 base optical and allocation readback for frozen fits."""

import argparse
import gc
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import long_transition as transition
from .delivery_capture import sha, verify

MODELS = ("joint", "span24", "leaf", "levels")
ACCEPTED = (*MODELS, "resource", "moisture", "margin")
MAX_CPU_S = 300
MAX_MIB = 1.8 * 1024


def event(flag, clock, physical, forecast):
    hits = np.flatnonzero(flag)
    if not len(hits):
        return None
    i = int(hits[0])
    return dict(
        index=i,
        total_day=i + 1,
        year=1963 + i // 365,
        day=i % 365 + 1,
        clock=int(clock[i]),
        **{f"physical_{k}": np.asarray(physical[k][i]).item() for k in ("lai", "layers", "gpp", "leaf")},
        **{f"forecast_{k}": np.asarray(forecast[k][i]).item() for k in ("lai", "layers", "gpp", "leaf")},
    )


def layer_partition(physical, forecast, area):
    """Daily count comparison and signed/unsigned GPP gaps on disjoint sets."""
    delta = physical["layers"] - forecast["layers"]
    gap = physical["gpp"] - forecast["gpp"]
    lift = area - forecast["gpp"]
    verify(delta.shape == gap.shape == lift.shape, "aligned daily optical fields")
    result = {}
    for name, mask in (("same", delta == 0), ("too_few", delta > 0), ("too_many", delta < 0)):
        d = gap[mask]
        result[name] = dict(
            days=int(mask.sum()),
            physical_gpp=float(physical["gpp"][mask].sum()),
            forecast_gpp=float(forecast["gpp"][mask].sum()),
            gap=float(d.sum()),
            absolute_gap=float(np.abs(d).sum()),
            underestimated=float(np.maximum(d, 0).sum()),
            overestimated=float(np.maximum(-d, 0).sum()),
            area_lift=float(lift[mask].sum()),
            max_absolute_area_lift=float(np.abs(lift[mask]).max(initial=0.0)),
        )
    verify(sum(v["days"] for v in result.values()) == len(gap), "layer-day partition")
    verify(abs(sum(v["gap"] for v in result.values()) - gap.sum()) < 1e-8, "GPP gap partition")
    return result


def error_stats(physical, forecast):
    """Paired daily means and bias; MAE is not inferred from signed means."""
    a, b = np.asarray(physical), np.asarray(forecast)
    verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "paired finite fields")
    d = b - a
    return dict(
        physical=float(a.mean()),
        forecast=float(b.mean()),
        bias=float(d.mean()),
        mae=float(np.abs(d).mean()),
        max_abs=float(np.abs(d).max()),
    )


def windows(physical, forecast, events, clock):
    """Fixed 611-day prefix and the separate prefixes ending before each event."""
    periods = {
        "first611": 611,
        "first365": 365,
        "before_first_wrong": len(clock) if events["first_wrong"] is None else events["first_wrong"]["index"],
        "before_first_fifth": len(clock) if events["first_fifth"] is None else events["first_fifth"]["index"],
        "before_sixth_loss": len(clock)
        if events["first_below_sixth"] is None
        else events["first_below_sixth"]["index"],
        "full24": len(clock),
    }
    result = {}
    for name, stop in periods.items():
        info = dict(days=stop, last_clock=int(clock[stop - 1]) if stop else None)
        result[name] = info
        if stop == 0:
            continue
        info["errors"] = {k: error_stats(physical[k][:stop], forecast[k][:stop]) for k in physical}
        info["gpp"] = {k: float(v["gpp"][:stop].sum()) for k, v in (("physical", physical), ("forecast", forecast))}
        info["gpp"]["gap"] = info["gpp"]["physical"] - info["gpp"]["forecast"]
        buds = {}
        for key, sign in (("allocation", 1), ("draw", -1), ("credit", 1), ("dead", -1), ("turnover", -1)):
            p, q = physical[key][:stop].sum(), forecast[key][:stop].sum()
            buds[key] = dict(physical=float(p), forecast=float(q), signed_difference=float(sign * (q - p)))
        info["leaf_budget"] = buds
        stock_delta = float(forecast["leaf_end"][stop - 1] - physical["leaf_end"][stop - 1])
        net = sum(x["signed_difference"] for x in buds.values())
        verify(abs(stock_delta - net) <= transition.ATOL, "prefix leaf budget closure")
        info["leaf_budget_closure"] = dict(net=net, stock_delta=stock_delta, error=abs(stock_delta - net))
    return result


def summarize(clock, table, physical, forecast, area):
    ref, pred = physical["layers"], forecast["layers"]
    threshold = float(table[5])
    events = {
        name: event(mask, clock, physical, forecast)
        for name, mask in (
            ("first_wrong", pred != ref),
            ("first_too_few", pred < ref),
            ("first_too_many", pred > ref),
            ("first_fifth", pred == 5),
            ("first_below_sixth", forecast["lai"] < threshold),
            ("first_daily_10pct_low", forecast["gpp"] < 0.9 * physical["gpp"]),
        )
    }
    for pct in (10, 20):
        roll_p = np.convolve(physical["gpp"], np.ones(30), mode="valid")
        roll_q = np.convolve(forecast["gpp"], np.ones(30), mode="valid")
        mask = np.r_[np.zeros(29, dtype=bool), roll_q < (1 - pct / 100) * roll_p]
        events[f"first_30day_{pct}pct_low"] = event(mask, clock, physical, forecast)
    a, b = physical["gpp"] == 0, forecast["gpp"] == 0
    partition = layer_partition(physical, forecast, area)
    return dict(
        events=events,
        minimum_lai=float(forecast["lai"].min()),
        minimum_margin=float(forecast["lai"].min() - threshold),
        fifth_days=int((pred == 5).sum()),
        below_sixth_days=int((forecast["lai"] < threshold).sum()),
        annual_fifth_days=transition.annual_values(pred == 5, total=True).tolist(),
        annual_wrong_days=transition.annual_values(pred != ref, total=True).tolist(),
        annual_too_few_days=transition.annual_values(pred < ref, total=True).tolist(),
        annual_too_many_days=transition.annual_values(pred > ref, total=True).tolist(),
        annual_mean_layers=transition.annual_values(pred).tolist(),
        layer_difference_histogram={str(int(k)): int((pred - ref == k).sum()) for k in np.unique(pred - ref)},
        zero=dict(physical=int(a.sum()), forecast=int(b.sum()), mismatches=int((a != b).sum())),
        gpp=dict(
            physical=float(physical["gpp"].sum()),
            forecast=float(forecast["gpp"].sum()),
            gap=float((physical["gpp"] - forecast["gpp"]).sum()),
            area_replacement=float(area.sum()),
            groups=partition,
            annual_physical=transition.annual_values(physical["gpp"], total=True).tolist(),
            annual_forecast=transition.annual_values(forecast["gpp"], total=True).tolist(),
        ),
        windows=windows(physical, forecast, events, clock),
    )


def daily_series(geometry, table, lai, gpp, leaf, soil_humidity, memory, budget):
    soil_h = np.sum(soil_humidity * np.asarray(geometry.nitrogen_weights), axis=-1)
    return dict(
        lai=np.asarray(lai),
        gpp=np.asarray(gpp),
        leaf=leaf[:, 0],
        layers=transition.optical_layers(lai, table),
        daily_weighted_soil_h=soil_h,
        **{
            k: np.asarray(memory[k])
            for k in ("nitrogen_h", "nitrogen_t", "hum_factor", "temp_factor", "limit_n", "limit_w", "resource")
        },
        leaf_fraction=budget["allocation_fraction"][:, 0],
        leaf_end=budget["carbon"][:, 0],
        **{k: budget[k][:, 0] for k in ("allocation", "draw", "credit", "dead", "turnover")},
    )


def area_replacement(case, z, trace, cache, resource):
    """Use the original same-inlet C3 function and replace only actual LAI/veget."""
    import jax

    from .compact_run import compile_checked, execute

    truth = transition.physical_inputs(z)
    forecast = trace["inputs"]
    results, checks = {}, {}
    for name, factors in (("original", ()), ("area", ("area",)), ("physical", transition.FACTORS)):
        pieces = []
        for sl in transition.slices(transition.DAYS):
            args = jax.device_put(
                (
                    case.site,
                    case.state.plant,
                    jax.tree.map(lambda x: x[sl], case.days.air),
                    jax.tree.map(lambda x: x[sl], forecast),
                    jax.tree.map(lambda x: x[sl], truth),
                    transition.mask_of(factors),
                )
            )
            if "condition" not in cache:
                cache["condition"] = compile_checked(transition.condition, *args)
            value, _ = execute(cache["condition"][0], *args)
            pieces.append(jax.device_get(value))
            resource()
        x = jax.tree.map(lambda *xs: np.concatenate(xs), *pieces)
        results[name] = x.gpp.sum(1)
        if name != "area":
            checks[name] = dict(gpp=x.gpp, gsmean=x.gsmean, active=x.assimilate)
    original = trace["prediction"]
    proof = transition.local_controls(
        dict(gpp=original.gpp, gsmean=original.gsmean, active=original.assimilate),
        dict(gpp=z["gpp"], gsmean=z["gsmean"], active=z["active"]),
        checks,
    )
    verify(proof["original"]["gpp_passed"] and proof["physical"]["gpp_passed"], "conditional GPP gate")
    return results["area"], proof


def matched_schedule(control, fit):
    fields = ("starting", "network", "days", "epochs", "batch", "rate", "emphasis", "arms", "completed")
    verify(all(control[k] == fit[k] for k in fields), "matched full-gradient training schedule")
    verify(
        control["experiment"]["training"] == fit["experiment"]["training"]
        and control["experiment"]["block"] == fit["experiment"]["block"],
        "matched training data and block",
    )

    def order(info):
        return [(r["step"], r["epoch"], tuple(tuple(e["key"]) for e in r["examples"])) for r in info["history"]]

    verify(order(control) == order(fit), "matched training arm and day-window order")


def run(args):
    from .compact_sites import free_virtual_kib
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    verify(free_virtual_kib() > 10 * 1024**2, "free virtual memory >10 GiB")
    verify(len(set(args.models)) == len(args.models), "distinct candidates")
    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
        "single thread",
    )
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [14], "CPU14")
    import jax

    from . import compact_package as package
    from . import daily_joint, daily_reduced, daily_run, train_attribution

    source_names = (
        "optical_check",
        "long_transition",
        "daily_joint",
        "daily_reduced",
        "daily_run",
        "daily_boundary",
        "daily_canopy",
        "daily_fit",
        "compact_carbon",
        "carbon_pilot",
        "train_attribution",
        "canopy_levels",
        "long_fit",
        "long_panel",
        "long_labels",
        "shared_data",
        "shared_assess",
    )
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(source_names),
        site=transition.SITE,
        arm="base",
        days=transition.DAYS,
        diagnostic_only=True,
        training_usable=False,
        models={},
        environment={
            k: os.getenv(k)
            for k in (
                "PJRT_NPROC",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "JAX_PLATFORMS",
                "JAX_ENABLE_X64",
            )
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def resource():
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - cpu, wall_s=perf_counter() - start
        )
        verify(record["peak_mib"] < MAX_MIB and record["cpu_s"] < MAX_CPU_S, "diagnostic resources")

    def persist():
        resource()
        write(args.output / "run.json", record)

    case, z, row, old_labels = transition.load_case(args.root_results, ident)
    verify(row["site"] == transition.SITE, "fixed training site")
    table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
    verify(table.shape == (21,) and np.all(z["lai"] >= table[5]), "actual sixth layer maintained")
    budget, closure = transition.physical_budget_series(case, z, resource)
    verify(closure["passed"], "original physical carbon budget")
    memory = jax.device_get(
        jax.jit(transition.physical_memory)(
            case.state.plant,
            case.params,
            case.site.geometry,
            case.days,
            {k: z[k] for k in ("gpp", "growth", "stempdiag", "shumdiag")},
        )
    )
    memory_proof = {k: float(np.abs(memory[k] - z["carbon." + k]).max()) for k in ("limit_w", "limit_n", "resource")}
    verify(max(memory_proof.values()) <= transition.ATOL, "physical seasonal source")
    dawn = np.concatenate((np.asarray(case.state.plant.carbon)[None], z["carbon"][:-1]))
    physical = daily_series(
        case.site.geometry, table, z["lai"], z["obs"][:, 0], dawn, z["shumdiag"].mean(1), memory, budget
    )
    record.update(
        case=case.origin,
        label=row,
        parameters=np.asarray(case.params).tolist(),
        physical_budget=closure,
        physical_memory=memory_proof,
        layer_table=table.tolist(),
        threshold=float(table[5]),
        physical_min_lai=float(z["lai"].min()),
        physical_annual_layers=transition.annual_values(physical["layers"]).tolist(),
    )

    def save_checked(name, series):
        path = args.output / (name + ".npz")
        digest = package.save_npz(path, series)
        readback = package.read_npz(path, digest)
        verify(set(readback) == set(series), "diagnostic artifact fields")
        for k, v in series.items():
            np.testing.assert_array_equal(readback[k], v)
        return digest

    record["physical_sha256"] = save_checked("physical", dict(clock=z["clock"], **physical))
    persist()
    cache = {}
    control = transition.read_json(args.root_results / "cohort" / "span24" / "run.json")
    for name in args.models:
        p, norm, receipt, assessed, training, base, training_row, optimization = transition.read_fit(
            args.root_results, name
        )
        verify(
            training_row["report"] == old_labels and np.array_equal(base["parameters"], case.params),
            "matched original base",
        )
        fit_path = args.root_results / "cohort" / name / "run.json"
        fit_meta = transition.read_json(fit_path)
        verify(scripts(tuple(fit_meta["source"])) == fit_meta["source"], "frozen training implementation")
        if name != "joint":
            matched_schedule(control, fit_meta)
        report = dict(
            fit=receipt,
            optimization=optimization,
            fit_report_sha256=sha(fit_path.read_bytes()),
            training_report_sha256=sha((training / "run.json").read_bytes()),
            long_assessment_sha256=sha((args.root_results / "long_assess" / name / "run.json").read_bytes()),
            training_source=fit_meta["source"],
            matched_span24_schedule=name != "joint",
        )
        record["models"][name] = report
        site, column, params, days, p, norm = jax.device_put((case.site, case.state, case.params, case.days, p, norm))
        initial = daily_reduced.begin(p, column)
        end, ordinary, endpoints, timing = transition.blocks(
            daily_run.block, site, initial, params, days, p, norm, cache, resource
        )
        fields = package.flatten(ordinary)
        report["audit"] = daily_run.audit(fields, jax.device_get(initial), end)
        original = package.read_npz(training / transition.SITE / "base.npz", base["daily"])
        original_end = package.read_npz(training / transition.SITE / "base-end.npz", base["final"])
        report.update(
            timing=timing,
            original_prefix=train_attribution.compare_fields(original, {k: v[:2190] for k, v in fields.items()}),
            original_prefix_end=train_attribution.compare_fields(
                original_end, package.flatten(dict(column=endpoints[1]))
            ),
            annual_control=transition.compare_annual(fields["obs"], assessed["periods"]["annual"], z["obs"]),
        )
        verify(
            report["original_prefix"]["carbon_and_boundary_passed"]
            and report["original_prefix_end"]["carbon_and_boundary_passed"]
            and report["annual_control"]["passed"],
            "original forecast verification",
        )
        trace_end, (readout, trace), _, elapsed = transition.blocks(
            transition.trace_block, site, initial, params, days, p, norm, cache, resource
        )
        report.update(
            trace_timing=elapsed,
            trace_control=train_attribution.compare_fields(fields, package.flatten(readout)),
            trace_final=train_attribution.compare_fields(
                package.flatten(dict(column=end)), package.flatten(dict(column=trace_end))
            ),
            trace_budget_max=float(trace["budget_discrepancy"].max()),
        )
        verify(
            report["trace_control"]["all_exact"]
            and report["trace_final"]["all_exact"]
            and report["trace_budget_max"] <= transition.ATOL,
            "exact rich readback",
        )
        predicted_memory = jax.device_get(
            transition.resource_factors(
                trace["week"],
                trace["soil_t_memory"],
                trace["soil_h_memory"],
                site.geometry,
            )
        )
        proof = {
            k: float(np.abs(predicted_memory[k] - fields["carbon." + k]).max())
            for k in ("limit_w", "limit_n", "resource")
        }
        verify(max(proof.values()) <= transition.ATOL, "forecast seasonal source")
        report["forecast_memory"] = proof
        forecast = daily_series(
            site.geometry,
            table,
            trace["inputs"].lai,
            fields["obs"][:, 0],
            trace["entry_stock"],
            trace["soil_humidity"],
            predicted_memory,
            trace["budget"],
        )
        area, local = area_replacement(case, z, trace, cache, resource)
        report["local_control"] = local
        report["comparison"] = summarize(z["clock"], table, physical, forecast, area)
        report["carbon_terms"] = np.asarray(daily_joint.carbon_terms(fields["obs"], z["obs"])).tolist()
        report["artifact_sha256"] = save_checked(name, dict(clock=z["clock"], area_gpp=area, **forecast))
        report["complete"] = True
        persist()
        result = report["comparison"]
        print(
            name,
            "events",
            result["events"],
            "GPP",
            result["gpp"]["forecast"],
            "fifth",
            result["fifth_days"],
            "partition",
            result["gpp"]["groups"],
            flush=True,
        )
        del original, original_end, ordinary, fields, trace, readout, forecast, area, p, norm, end, trace_end, endpoints
        gc.collect()
    record["complete"] = True
    persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "root_results", "cache", "output"):
        parser.add_argument("--" + key.replace("_", "-"), dest=key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=14)
    parser.add_argument("--models", nargs="+", choices=ACCEPTED, default=MODELS)
    run(parser.parse_args())
