"""Read-only diagnosis of failed *training* panel physical label arms.

Always run the original checkified entry points. Data from a failing executable
are diagnostic evidence limited to the first failing day, never a label archive.
"""

import argparse
import gc
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from .compact_audit import read_json
from .compact_audit import sha as file_sha
from .compact_run import audit, compile_checked, execute, interval, measured, read_case
from .compact_sites import free_virtual_kib
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

LIMIT_MIB = 2048
VM_MIN_KIB = 8 * 1024**2
ATOL = 1e-8
DOMAIN_ERROR = "unsupported daily plant transition"


def first_invalid(valid, clocks, initial):
    flags = np.asarray(valid)
    ticks = np.asarray(clocks)
    verify(flags.ndim == 1 and flags.dtype == np.bool_ and ticks.shape == flags.shape, "validity shape")
    np.testing.assert_array_equal(ticks, initial + 48 * np.arange(1, len(flags) + 1))
    bad = np.flatnonzero(~flags)
    verify(len(bad) > 0, "no daily carbon validity failure")
    i = int(bad[0])
    return dict(index=i, day=i + 1, clock=int(ticks[i]), year_offset=i // 365, day_of_year=i % 365 + 1)


def tree_fields(tree, prefix=""):
    """Preserve finite or nonfinite numeric diagnostics without treating them as labels."""
    fields = {}

    def add(x, path):
        if hasattr(x, "_fields"):
            x = x._asdict()
        if isinstance(x, dict):
            for k, v in x.items():
                add(v, f"{path}.{k}" if path else k)
        else:
            a = np.asarray(x)
            verify(a.dtype.kind in "biuf", f"non-numeric diagnostic field {path}")
            fields[path] = a

    add(tree, prefix)
    return fields


def summarize(a):
    v = np.asarray(a)
    mask = np.isfinite(v)
    finite = v[mask]
    return dict(
        shape=list(v.shape),
        dtype=str(v.dtype),
        finite=int(mask.sum()),
        size=v.size,
        minimum=float(finite.min()) if len(finite) else None,
        maximum=float(finite.max()) if len(finite) else None,
        negative_indices=np.argwhere(v < 0).tolist(),
    )


def compare_trees(a, b, label):
    """Same independent float and discrete-field gate as compact label compare."""
    x, y = tree_fields(a), tree_fields(b)
    verify(set(x) == set(y), f"{label} leaf names")
    gaps, equal = {}, True
    for k in x:
        first, second = x[k], y[k]
        verify(first.shape == second.shape and first.dtype == second.dtype, f"{label} {k} shape/dtype")
        if first.dtype.kind in "biu":
            np.testing.assert_array_equal(first, second, err_msg=k)
        else:
            np.testing.assert_allclose(first, second, rtol=0, atol=ATOL, equal_nan=True, err_msg=k)
            finite = np.isfinite(first) & np.isfinite(second)
            gaps[k] = float(np.max(abs(first[finite] - second[finite]), initial=0))
        equal &= np.array_equal(first, second, equal_nan=True)
    return {"exact": bool(equal), "max_abs": max(gaps.values(), default=0.0), "fields": len(x), "gaps": gaps}


def validity(state, forcing, params, geometry, new, diag):
    """Read each conjunct of compact_carbon.carbon_step's existing validity gate."""
    import jax.numpy as jnp

    from .compact_carbon import EPS, FLOOR, _valid_stock

    def stock(x):
        return dict(
            finite=jnp.all(jnp.isfinite(x)),
            nonnegative=jnp.all(x >= 0),
            leaf_positive=x[0] > FLOOR,
            heartwood_positive=x[3] > 0,
            leaf_fraction_sum=jnp.abs(jnp.sum(x[17:]) - 1.0) < 1e-10,
            original=_valid_stock(x),
        )

    vcmax25, _, alloc_min, residence = params
    upper = 1.0 + 2 * geometry.root_weights.size * EPS
    predicates = dict(
        finite_entry_and_forcing=jnp.all(
            jnp.array([jnp.all(jnp.isfinite(x)) for x in (*state[:-1], *forcing, params)])
        ),
        entry_stock=stock(state.carbon),
        end_stock=stock(new.carbon),
        nonnegative_daily_gpp=diag.gpp >= 0,
        vegstress_min=jnp.min(forcing.vegstress) >= 0,
        vegstress_max=jnp.max(forcing.vegstress) <= upper,
        shumdiag_min=jnp.min(forcing.shumdiag) >= 0,
        shumdiag_max=jnp.max(forcing.shumdiag) <= 1,
        vcmax25_nonnegative=vcmax25 >= 0,
        alloc_min_nonnegative=alloc_min >= 0,
        alloc_min_max=alloc_min <= 0.8,
        residence_positive=residence > 0,
        height_positive=state.height > 0,
        lai_consistency=jnp.abs(state.lai - 0.0153 * state.carbon[0]) < 1e-10,
        finite_output=jnp.all(jnp.isfinite(jnp.stack((diag.agb, diag.bgb, diag.balance, diag.resource, new.vcmax)))),
    )
    return predicates


def causal_day(site, old, params, day):
    """Original advance and trace plus a read-only breakdown of the same gate."""
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import day as carbon_day
    from .compact_carbon import CompactCarbonForcing, fold, maintenance_parts
    from .compact_model import advance, reset

    # The old state remains the input to advance; this second readout evaluates
    # the exact same annual entry transformation for the gate's entry values.
    entry = jax.lax.cond(day.new_year, lambda x: reset(site, x, day.air.pb[0]), lambda x: x, old)
    end, (daily, detail) = advance(site, old, params, day, trace=True)
    _, x, e, w, t, _, column, _ = detail
    forcing = CompactCarbonForcing(x.gpp, day.air.temp_air, w.growth, t.next_state.stempdiag[:, 0], w.shumdiag)
    folded = fold(forcing, params[1], site.geometry.root_weights)
    parts = maintenance_parts(entry.plant.carbon[:12], folded[5], folded[6])
    inputs = jnp.concatenate((folded[0][None], parts, daily.carbon.resource[None]))
    recomputed, budget = carbon_day(entry.plant.carbon, inputs, params[2:])
    conditions = validity(entry.plant, forcing, params, site.geometry, end.plant, daily.carbon)
    upstream = dict(
        gpp=x.gpp,
        gsmean=x.gsmean,
        active=x.assimilate,
        growth=w.growth,
        shumdiag=w.shumdiag,
        soil_mc=column.soil.mc,
        roots=column.soil.roots,
        us=end.fast.soil.soil.us,
        us_by_half_hour=column.soil.us,
        humrel=jnp.concatenate((old.fast.humrel[None], w.humrel[:-1])),
        qsurf=jnp.concatenate((old.fast.qsurf[None], e.qsurf[:-1])),
        end_humrel=w.humrel,
        end_qsurf=e.qsurf,
        stempdiag=t.next_state.stempdiag[:, 0],
        transpir=e.transpir,
        temp_sol=e.temp_sol,
        air=day.air.temp_air,
        swdown=day.air.swdown,
    )
    return end, dict(
        entry=entry.plant,
        daily=daily,
        forcing=forcing,
        predicates=conditions,
        carbon_recomputed=recomputed,
        budget=budget,
        maintenance_parts=parts,
        folded_gpp=folded[0],
        folded_wet=folded[2],
        upstream=upstream,
    )


def source_history(daily, trace, initial, n, days):
    """Only the verified prefix and the first rejected day, never later states."""
    plant = np.asarray(trace["carbon"][:n])
    enter = np.concatenate((np.asarray(initial.plant.carbon[0:1]), plant[:-1, 0]))
    result = dict(
        clock=np.asarray(daily.clock[:n]),
        valid=np.asarray(daily.carbon.valid[:n]),
        entry_leaf=enter,
        end_leaf=plant[:, 0],
        end_root=plant[:, 5],
        end_reserve=plant[:, 7],
        leaf_age=plant[:, 13:17],
        leaf_frac=plant[:, 17:],
        lai=np.asarray(trace["lai"][:n]),
        veget=np.asarray(trace["veget"][:n]),
        gpp=np.asarray(daily.carbon.gpp[:n]),
        npp=np.asarray(daily.carbon.npp[:n]),
        maintenance=np.asarray(daily.carbon.resp_maint[:n]),
        active=np.asarray(trace["active"][:n]).sum(1),
        growth_water=np.asarray(daily.carbon.growth_water[:n]),
        supplied=np.asarray(daily.ledger.water_available[:n]),
        light=(np.asarray(days.air.swdown[:n]) > 1e-8).sum(1),
        min_humrel=np.asarray(trace["humrel"][:n]).min(1),
        temp_growth=np.asarray(trace["temp_growth"][:n]),
        death=np.asarray(daily.carbon.death[:n]),
        turnover=np.asarray(daily.carbon.turnover[:n]),
    )
    return result


def historical_events(h):
    n = len(h["clock"])

    def location(index):
        return dict(
            day=int(index) + 1,
            clock=int(h["clock"][index]),
            entry_leaf=float(h["entry_leaf"][index]),
            end_leaf=float(h["end_leaf"][index]),
            lai=float(h["lai"][index]),
            gpp=float(h["gpp"][index]),
            active=int(h["active"][index]),
            water_available=int(h["supplied"][index]),
            light=int(h["light"][index]),
            temp_growth=float(h["temp_growth"][index]),
            growth_water=float(h["growth_water"][index]),
        )

    active = np.flatnonzero(h["active"] > 0)
    positive = np.flatnonzero(h["gpp"] > 0)
    low = np.flatnonzero(h["lai"] <= 0.01)
    events = dict(
        initial=location(0),
        last=location(n - 1),
        zero_gpp_days=int((h["gpp"] == 0).sum()),
        last_assimilating=location(active[-1]) if len(active) else None,
        last_positive_gpp=location(positive[-1]) if len(positive) else None,
        first_below_c3_lai_gate=location(low[0]) if len(low) else None,
    )
    if len(active) and active[-1] + 1 < n:
        events["first_after_last_assimilation"] = location(active[-1] + 1)
    return events


def checked_error(exe, *values):
    """Keep both the checked error and same-call diagnostic data, explicitly isolated."""
    import jax

    (err, out), timing = measured(lambda: jax.block_until_ready(exe(*values)))
    message = err.get()
    verify(message is not None, "expected original checkify rejection")
    try:
        err.throw()
    except Exception as exc:
        thrown = f"{type(exc).__name__}: {exc}"
    else:
        raise ValueError("expected checkify to throw")
    return message, thrown, jax.device_get(out), timing


def load_failed(args, record, ident):
    from . import daily_labels
    from .panel_labels import admission, checked_input, plan

    panel = args.panel
    selected = read_json(panel / "selection.json")
    verify(args.site in selected["groups"]["train"], "only frozen training sites can be inspected")
    selected_sha = file_sha(panel / "selection.json")
    case, admission_sha = admission(panel, args.site, "train", selected_sha)
    verify(case["status"] == "admitted", "case did not pass preparation")
    receipt_path = panel / "label-receipts" / (args.site + ".json")
    failure = read_json(receipt_path)
    verify(
        failure["status"] == "failed"
        and failure["group"] == "train"
        and failure["site"] == args.site
        and failure["selection"] == selected_sha
        and failure["case_receipt_sha256"] == admission_sha,
        "failed training receipt identity",
    )
    verify(DOMAIN_ERROR in failure["reason"], "different label failure")
    label_path = panel / "labels" / args.site / "run.json"
    receipt = read_json(label_path)
    verify(receipt["panel"]["group"] == "train" and receipt["panel"]["admission"] == admission_sha, "label run case")
    names = plan("train")
    verify(tuple(receipt["arms"]) == names[: len(receipt["arms"])] and len(receipt["arms"]) < len(names), "failed arm")
    arm = names[len(receipt["arms"])]
    verify(tuple(receipt["panel"]["arms"]) == names, "original arm plan")
    args.case = Path(case["case"])
    args.learned = False
    raw, _ = read_case(args, ident, record)
    site, state, params, days = checked_input(raw, record, case)
    verify(record["origin"] == receipt["origin"] and record["source"] == receipt["source"], "original source and input")
    verify(receipt["script"] == scripts(("daily_labels",)), "original label script")
    verify(receipt["caller"] == scripts(("panel_labels",)), "original panel caller")
    actual = np.asarray(params) * np.asarray(daily_labels.ARMS[arm])
    record.update(
        selection_sha256=selected_sha,
        label_failure_sha256=file_sha(receipt_path),
        label_run_sha256=file_sha(label_path),
        case_receipt_sha256=admission_sha,
        failed_arm=arm,
        failure_receipt=failure,
        physical_params=actual.tolist(),
        multipliers=daily_labels.ARMS[arm],
    )
    return site, state, actual, days


def check_memory(proc):
    value = proc.memory_info().peak_wset / 2**20
    verify(value < LIMIT_MIB, f"2 GiB domain diagnostic cap: {value}")
    return value


def run(args):
    verify(free_virtual_kib() > VM_MIN_KIB, "free virtual memory >8 GiB required")
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import daily_labels
    from .compact_model import integrate

    record = dict(
        **identity(args),
        diagnostic_only=True,
        training_usable=False,
        script=scripts(("panel_domain",)),
        builds={},
        samples={},
        environment={
            k: os.getenv(k)
            for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JAX_ENABLE_X64")
        },
    )
    site, start, params, days = load_failed(args, record, ident)
    record["days"] = len(days.end_clock)
    args.output.mkdir(parents=True, exist_ok=False)
    values = jax.block_until_ready(jax.device_put((site, start, params, days)))
    exe, record["builds"]["original_labels"] = compile_checked(daily_labels.simulate, *values)
    message, thrown, (_, (daily, trace)), timing = checked_error(exe, *values)
    verify(DOMAIN_ERROR in message and DOMAIN_ERROR in thrown, "original label failure did not reproduce")
    record.update(original_error=message, original_exception=thrown)
    record["samples"]["original_labels"] = timing
    where = first_invalid(daily.carbon.valid, daily.clock, int(start.clock))
    where.update(year=record["origin"]["bundle"]["start"]["year"] + where["year_offset"])
    record["first_invalid"] = where
    i = where["index"]
    # Copy only the valid prefix and the first invalid day's diagnostics.
    history = source_history(daily, trace, start, i + 1, days)
    record["history"] = historical_events(history)
    original_bad = jax.tree.map(lambda x: np.asarray(x[i]).copy(), daily)
    original_trace = jax.tree.map(lambda x: np.asarray(x[i]).copy(), trace)
    original_prefix = jax.tree.map(lambda x: np.asarray(x[:i]).copy(), daily)
    del exe, daily, trace
    jax.clear_caches()
    gc.collect()
    record["peak_after_original_mib"] = check_memory(proc)
    write(args.output / "run.json", record)
    print("original failure", where, message, flush=True)

    if i:
        prefix = interval(days, int(start.clock), 0, i)
        fresh = jax.block_until_ready(jax.device_put((site, start, params, prefix)))
        exe, record["builds"]["ordinary_prefix"] = compile_checked(integrate, *fresh)
        (prefix_end, prefix_daily), timing = execute(exe, *fresh)
        prefix_end, prefix_daily = jax.device_get((prefix_end, prefix_daily))
        record["samples"]["ordinary_prefix"] = timing
        record["zero_change_control"] = compare_trees(prefix_daily, original_prefix, "checked valid prefix")
        record["prefix_closure"] = audit(
            package.flatten(prefix_daily), start, prefix_end, 0, where["year"] - where["year_offset"]
        )["closure"]
        del exe, prefix_daily, original_prefix
        jax.clear_caches()
        gc.collect()
    else:
        prefix_end = start
        record["zero_change_control"] = dict(exact=True, fields=0, note="failure occurs on initial day")
    verify(int(prefix_end.clock) == where["clock"] - 48, "first-failure day entry clock")
    for field in ("initial", "weather", "forcing"):
        verify(record["origin"][field], "frozen origin")
    bad_day = jax.tree.map(lambda x: x[i], days)
    one = jax.block_until_ready(jax.device_put((site, prefix_end, params, bad_day)))
    exe, record["builds"]["isolated_day"] = compile_checked(causal_day, *one)
    message, thrown, (end, evidence), timing = checked_error(exe, *one)
    verify(DOMAIN_ERROR in message, "first isolated day did not reproduce original check")
    record["samples"]["isolated_day"] = timing
    record["isolated_error"] = message
    record["isolated_exception"] = thrown
    record["failing_daily_control"] = compare_trees(evidence["daily"], original_bad, "same failing day")
    for k, v in original_trace.items():
        if k in evidence["upstream"]:
            a, b = v, evidence["upstream"][k]
            np.testing.assert_allclose(a, b, rtol=0, atol=ATOL, equal_nan=True, err_msg=k)
    np.testing.assert_allclose(evidence["carbon_recomputed"], end.plant.carbon, rtol=0, atol=ATOL, equal_nan=True)
    predicates = {k: bool(v) for k, v in tree_fields(evidence["predicates"]).items()}
    verify(all(predicates.values()) == bool(evidence["daily"].carbon.valid), "predicate reconstruction")
    record["predicates"] = predicates
    record["failed_predicates"] = [k for k, v in predicates.items() if not v]
    record["scalar"] = {k: summarize(v) for k, v in tree_fields(evidence["daily"].carbon).items()}
    record["entry_carbon"] = summarize(evidence["entry"].carbon)
    record["end_carbon"] = summarize(end.plant.carbon)
    record["forcing_summary"] = {k: summarize(v) for k, v in tree_fields(evidence["forcing"]).items()}
    record["budget_summary"] = {k: summarize(v) for k, v in tree_fields(evidence["budget"]).items()}
    fields = tree_fields(
        dict(
            entry_column=prefix_end,
            day=bad_day,
            end_column=end,
            evidence=evidence,
            original_same_day=original_bad,
            original_label_readout=original_trace,
            params=params,
        )
    )
    fields.update(tree_fields(history, "history"))
    report_path = args.output / "diagnostic.npz"
    with report_path.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    record.update(
        diagnostic_sha256=file_sha(report_path),
        diagnostic_fields=len(fields),
        peak_mib=check_memory(proc),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        complete=True,
    )
    write(args.output / "run.json", record)
    print("failed predicates", record["failed_predicates"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--cpu", type=int, default=16)
    run(parser.parse_args())
