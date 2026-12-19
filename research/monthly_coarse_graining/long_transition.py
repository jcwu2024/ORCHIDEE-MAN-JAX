"""Mechanism diagnosis for the fixed 189 training base, first 24 years."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from .delivery_capture import sha, verify

SITE = "189.0-093.0"
YEARS = 24
DAYS = YEARS * 365
BLOCK = 1095
MODELS = ("joint", "span24")
ATOL = 1e-8
FACTORS = ("humrel", "qsurf", "area", "vcmax", "growth_temp", "tide")
LOCAL = {
    "original": (),
    "physical": FACTORS,
    **{k: (k,) for k in FACTORS},
    "fast": ("humrel", "qsurf"),
    "plant": ("area", "vcmax", "growth_temp"),
    "plant_tide": ("area", "vcmax", "growth_temp", "tide"),
}
CONTINUOUS = {"original": 0, "humrel": 1, "qsurf": 2, "growth": 4, "soil": 8, "all": 15}
MAX_MIB = 1.6 * 1024
MAX_CPU_S = 1000


class CanopyInputs(NamedTuple):
    humrel: object
    qsurf: object
    lai: object
    veget: object
    vcmax: object
    temp_growth: object
    inundation: object


def read_json(path):
    return json.loads(path.read_bytes())


def mask_of(names):
    verify(set(names) <= set(FACTORS), "unknown local canopy factor")
    return np.array([k in names for k in FACTORS])


def substitute(forecast, truth, mask):
    """Same-day substitutions with grouped LAI and veget; no state advance."""
    import jax.numpy as jnp

    return CanopyInputs(
        *(jnp.where(mask[i], t, p) for i, p, t in zip((0, 1, 2, 2, 3, 4, 5), forecast, truth, strict=True))
    )


def condition(site, plant, air, forecast, truth, mask):
    """Run exactly the source C3 canopy at the selected independent day inputs."""
    import jax

    from .daily_canopy import evaluate

    def step(_, item):
        a, p, t = item
        q = substitute(p, t, mask)
        s = plant._replace(lai=q.lai, veget=q.veget, vcmax=q.vcmax, temp_growth=q.temp_growth)
        return None, evaluate(site, s, a, q.inundation, q.humrel, q.qsurf)

    return jax.lax.scan(step, None, (air, forecast, truth))[1]


def carbon_budget(stock, forcing, params, geometry, resource, gpp):
    """Reconstruct the existing ordinary daily budget on its exact inlet."""
    import jax.numpy as jnp

    from . import compact_carbon as c
    from .carbon_pilot import day, fractions

    folded = c.fold(forcing, params[1], geometry.root_weights)
    parts = c.maintenance_parts(stock[:12], folded[5], folded[6])
    inputs = jnp.concatenate((jnp.atleast_1d(gpp), parts, jnp.atleast_1d(resource)))
    after, budget = day(stock, inputs, params[2:])
    return dict(
        carbon=after,
        allocation_fraction=fractions(stock[0], stock[12], resource, params[2]),
        maintenance_demand=parts,
        raw_demand=parts.sum(),
        air_coeff=folded[5],
        root_coeff=folded[6],
        allocation=budget.allocation,
        draw=budget.draw,
        credit=budget.credit,
        dead=budget.dead,
        turnover=budget.turnover,
        maintenance=budget.maintenance,
        growth=budget.growth,
        npp=budget.npp,
    )


def trace_block(site, initial, params, days, p, norm):
    """Original daily transition with actual inlet fields and stock readback."""
    import jax
    import jax.numpy as jnp

    from . import compact_carbon as c
    from . import daily_boundary as net
    from . import daily_reduced as model

    encoded = model.encode(p, norm, days)

    def step(old, day):
        after, (rec, prediction, canopy) = model.advance(site, old, params, day, p, norm, trace=True)
        f = net.inlet(prediction.end, old.humrel, old.qsurf)
        # The annual opening only changes firstcall season and inundation.
        q = CanopyInputs(
            f.humrel, f.qsurf, old.plant.lai, old.plant.veget, old.plant.vcmax, old.plant.temp_growth, rec.inundation
        )
        forcing = c.CompactCarbonForcing(canopy.gpp, day.air.temp_air, f.growth, f.stempdiag, f.shumdiag)
        budget = carbon_budget(old.plant.carbon, forcing, params, site.geometry, rec.carbon.resource, rec.carbon.gpp)
        diagnostics = dict(
            inputs=q,
            entry_stock=old.plant.carbon,
            exit_stock=after.plant.carbon,
            prediction=canopy,
            soil_temperature=f.stempdiag.mean(0),
            soil_humidity=f.shumdiag.mean(0),
            soil_t_memory=after.plant.tsoil_month,
            soil_h_memory=after.plant.soilhum_month,
            week=after.plant.moiavail_week,
            budget=budget,
            budget_discrepancy=jnp.max(jnp.abs(budget["carbon"] - after.plant.carbon)),
        )
        return after, (rec, diagnostics)

    return jax.lax.scan(step, initial, encoded)


def physical_inputs(z):
    return CanopyInputs(*(z[k] for k in ("humrel", "qsurf", "lai", "veget", "vcmax", "temp_growth", "inundation")))


def physical_budget(site, stock, params, days, z):
    """Conditional source daily budget independent of any predicted trajectory."""
    import jax

    from .compact_carbon import CompactCarbonForcing

    f = CompactCarbonForcing(z["gpp"], days.air.temp_air, z["growth"], z["stempdiag"], z["shumdiag"])
    return jax.vmap(carbon_budget, in_axes=(0, 0, None, None, 0, 0))(
        stock, f, params, site.geometry, z["carbon.resource"], z["carbon.gpp"]
    )


def annual_values(x, *, total=False):
    value = np.asarray(x)
    verify(len(value) % 365 == 0 and np.isfinite(value).all(), "annual daily values")
    value = value.reshape((-1, 365, *value.shape[1:]))
    return value.sum(1) if total else value.mean(1)


def compare_annual(obs, original, reference):
    """The original long assessment retains annual aggregates, not all days."""
    from .compact_run import OBS

    verify(obs.shape == reference.shape == (DAYS, 6), "24-year observations")
    rows = []
    for i, row in enumerate(original[:YEARS]):
        verify(row["first_year"] == row["last_year"] == 1963 + i, "annual assessment calendar")
        sl = slice(i * 365, (i + 1) * 365)
        changes = {}
        for side, values in (("predicted", obs), ("physical", reference)):
            results = [values[sl, j].sum() if j in (0, 1, 4, 5) else values[sl, j][-1] for j in range(6)]
            want = np.array([row[side][k] for k in OBS])
            delta = np.abs(np.array(results) - want)
            changes[side] = dict(max_abs=float(delta.max()), passed=bool((delta <= ATOL).all()))
        a, b = reference[sl, 0] == 0.0, obs[sl, 0] == 0.0
        zero = (int(a.sum()), int(b.sum()), int((a != b).sum()))
        expected = tuple(row["zero"][k] for k in ("physical", "predicted", "mismatches"))
        rows.append(dict(year=1963 + i, **changes, zero=list(zero), zero_exact=zero == expected))
    return dict(
        rows=rows, passed=all(r["predicted"]["passed"] and r["physical"]["passed"] and r["zero_exact"] for r in rows)
    )


def local_controls(pred, truth, local):
    """Independent source evaluation on forecast and archived physical inputs."""
    result = {}
    for key, expected in (("original", pred), ("physical", truth)):
        a = local[key]
        result[key] = dict(
            max_gpp=float(np.max(np.abs(a["gpp"] - expected["gpp"]))),
            max_gs=float(np.max(np.abs(a["gsmean"] - expected["gsmean"]))),
            active_mismatch=int(np.count_nonzero(a["active"] != expected["active"])),
            zero_gpp_mismatch=int(np.count_nonzero((a["gpp"] == 0.0) != (expected["gpp"] == 0.0))),
        )
        result[key]["gpp_passed"] = bool(
            result[key]["max_gpp"] <= ATOL
            and result[key]["active_mismatch"] == 0
            and result[key]["zero_gpp_mismatch"] == 0
        )
    return result


def read_fit(root, name):
    from . import daily_fit, shared_assess
    from .fit_water import scripts

    assess = root / "long_assess" / name
    fit = root / "cohort" / name
    training = root / "train" / name
    raw = (assess / "run.json").read_bytes()
    report = json.loads(raw)
    verify(
        read_json(assess / "complete.json") == dict(run=sha(raw), group="train"), "completed long training assessment"
    )
    verify(
        Path(report["fit"]).resolve() == fit.resolve() and Path(report["training"]).resolve() == training.resolve(),
        "assessment paths",
    )
    site_report = read_json(assess / (SITE + ".json"))
    verify(site_report == report["sites"][SITE] and site_report["status"] == "ok", "selected training assessment")
    train_raw = (training / "run.json").read_bytes()
    train = json.loads(train_raw)
    verify(
        sha(train_raw) == report["training_report"]
        and read_json(training / "complete.json") == dict(run=sha(train_raw), group="train"),
        "original training assessment",
    )
    verify(train["roster"]["group"] == "train", "training partition only")
    row = next(r for r in train["roster"]["rows"] if r["site"] == SITE)
    verify(row["status"] == "admitted", "selected admitted site")
    receipt = shared_assess.provenance(fit, None, train["roster"])
    p, norm, loaded = daily_fit.load_fit(fit, receipt["step"])
    verify(loaded == receipt == report["candidate"]["fit"] == train["candidate"]["fit"], "frozen fit")
    verify(
        report["candidate"]["backend"] == "daily"
        and scripts(tuple(report["candidate"]["source"])) == report["candidate"]["source"],
        "original daily evaluator source",
    )
    base = train["sites"][SITE]["arms"]["base"]
    verify(base["status"] == "ok" and site_report["training_daily"] == base["daily"], "original training base")
    fit_report = read_json(fit / "run.json")
    updates = []
    for r in fit_report["history"]:
        for e in r["examples"]:
            if e["key"] == [SITE, "base"]:
                updates.append(
                    dict(
                        step=r["step"],
                        epoch=r["epoch"],
                        loss=e["loss"],
                        parts=e["parts"],
                        stats=e["stats"],
                        norm=r["norm"],
                        update=r["update"],
                    )
                )
    optimization = dict(
        days=fit_report["days"],
        completed=fit_report["completed"],
        epochs=fit_report["epochs"],
        rate=fit_report["rate"],
        emphasis=fit_report["emphasis"],
        components=fit_report["components"],
        history=updates,
        starting=fit_report.get("starting"),
    )
    return p, norm, receipt, site_report, training, base, row, optimization


def load_case(root, ident):
    from . import long_fit, long_labels, long_panel, shared_data

    label_dir = root / "long_labels" / "labels" / SITE
    raw = (label_dir / "run.json").read_bytes()
    ref = json.loads(raw)
    manifest = read_json(root / "long_labels" / "manifest.json")
    item = manifest["sites"][SITE]
    base = ref["arms"]["base"]
    verify(
        ref["status"] == "ok"
        and ref["days"] == DAYS
        and ref["method"] == long_panel.file_sha(long_labels.__file__)
        and ref["physics"] == long_panel.PHYSICS
        and item["status"] == "ok"
        and item["run"] == sha(raw)
        and item["arms"]["base"]["sha"] == base["sha"]
        and base["base_control"]["pass_all"]
        and base["prefix"]["pass_all"]
        and base["readback"]["all_exact"],
        "selected original long labels",
    )
    row = dict(site=SITE, report=sha(raw), case=ref["origin"]["case"], arms={"base": base["sha"]})
    case = long_fit.case_input(root / "long_panel", row, ident, DAYS)
    params, z = shared_data.reference(root / "long_labels", row, case, "base")
    np.testing.assert_array_equal(params, case.params)
    np.testing.assert_array_equal(z["clock"], case.days.end_clock)
    verify(z["carbon.valid"].all() and (z["obs"][:, 0] > 0.0).all(), "admitted positive physical days")
    return case, z, row, ref["old_labels"]


def slices(n):
    verify(n == DAYS and n % BLOCK == 0, "whole 24-year source window")
    return (slice(i, i + BLOCK) for i in range(0, n, BLOCK))


def blocks(fn, site, initial, params, days, p, norm, cache, resource, *, teacher=None, mask=None):
    import jax

    from .compact_run import compile_checked, execute

    state = initial
    outputs, endpoints, calls = [], [], []
    for sl in slices(len(days.end_clock)):
        part = jax.tree.map(lambda x: x[sl], days)
        values = (site, state, params, part, p, norm)
        if teacher is not None:
            values += (jax.tree.map(lambda x: x[sl], teacher), mask)
        values = jax.device_put(values)
        if fn not in cache:
            cache[fn] = compile_checked(fn, *values)
        state_data, timing = execute(cache[fn][0], *values)
        state, out = state_data
        outputs.append(jax.device_get(out))
        endpoints.append(jax.device_get(state))
        calls.append(timing)
        resource()
    return (
        jax.device_get(state),
        jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *outputs),
        endpoints,
        dict(build=cache[fn][1], cpu_s=sum(x["cpu_s"] for x in calls), wall_s=sum(x["wall_s"] for x in calls)),
    )


def physical_budget_series(case, z, resource):
    import jax

    initial = case.state
    stock = np.concatenate((np.asarray(initial.plant.carbon)[None], z["carbon"][:-1]))
    fn = jax.jit(physical_budget)
    parts = []
    keys = ("gpp", "growth", "stempdiag", "shumdiag", "carbon.resource", "carbon.gpp")
    for sl in slices(DAYS):
        days = jax.tree.map(lambda x: x[sl], case.days)
        section = {k: z[k][sl] for k in keys}
        value = fn(case.site, stock[sl], case.params, days, section)
        parts.append(jax.device_get(value))
        resource()
    result = jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *parts)
    gaps = {"carbon": float(np.abs(result["carbon"] - z["carbon"]).max())}
    for name in ("maintenance", "growth", "npp"):
        want = z["carbon." + ({"maintenance": "resp_maint", "growth": "resp_growth"}.get(name, name))]
        gaps[name] = float(np.abs(result[name] - want).max())
    gaps["passed"] = all(x <= ATOL for x in gaps.values())
    return result, gaps


def annual_detail(case, z, fields, trace, budget):
    """Preserve state and explicit allocation/maintenance terms by source year."""
    ref_inputs = physical_inputs(z)
    pred_inputs = trace["inputs"]
    dawn = np.concatenate((np.asarray(case.state.plant.carbon)[None], z["carbon"][:-1]))
    lit = np.asarray(case.days.air.swdown) > 1e-8

    def yearly(i, q, label, stock, end, b):
        sl = slice(i * 365, (i + 1) * 365)
        j = i * 365
        h, qq = np.asarray(q.humrel[sl]), np.asarray(q.qsurf[sl])
        light = lit[sl]
        active = label["active"][sl]
        if active.ndim == 2:
            active = active.sum(axis=1)
        out = dict(
            gpp=float(label["obs"][sl, 0].sum()),
            npp=float(label["obs"][sl, 1].sum()),
            maintenance=float(label["obs"][sl, 4].sum()),
            growth_resp=float(label["obs"][sl, 5].sum()),
            agb=float(label["obs"][sl, 2][-1]),
            bgb=float(label["obs"][sl, 3][-1]),
            active=int(active.sum()),
            supplied=int((light & (h > 1e-8)).sum()),
            light=int(light.sum()),
            zero_days=int((label["obs"][sl, 0] == 0.0).sum()),
            h_mean=float(h.mean()),
            h_lit=float(h[light].mean()),
            q_lit=float(qq[light].mean()),
            lai_start=float(q.lai[j]),
            lai_mean=float(q.lai[sl].mean()),
            vcmax_start=float(q.vcmax[j]),
            vcmax_mean=float(q.vcmax[sl].mean()),
            temp_growth_mean=float(q.temp_growth[sl].mean()),
            inundation=float(q.inundation[j]),
            stock_start=stock[j].tolist(),
            stock_end=end[sl][-1].tolist(),
            growth_water=float(label["carbon.growth_water"][sl].mean()),
            limit_w=float(label["carbon.limit_w"][sl].mean()),
            limit_n=float(label["carbon.limit_n"][sl].mean()),
            resource=float(label["carbon.resource"][sl].mean()),
        )
        out["allocation_mean_fraction"] = b["allocation_fraction"][sl].mean(0).tolist()
        out["budget"] = {
            k: b[k][sl].sum(0).tolist()
            for k in ("allocation", "draw", "credit", "dead", "turnover", "maintenance_demand")
        }
        out["root_coeff_mean"] = float(b["root_coeff"][sl].mean())
        out["air_coeff_mean"] = float(b["air_coeff"][sl].mean())
        return out

    return [
        dict(
            year=1963 + i,
            physical=yearly(i, ref_inputs, z, dawn, z["carbon"], budget),
            forecast=yearly(i, pred_inputs, fields, trace["entry_stock"], trace["exit_stock"], trace["budget"]),
        )
        for i in range(YEARS)
    ]


def first_drift(case, z, fields, trace, budget):
    """Early daily and rolling divergences, keeping signed quantities explicit."""
    gpp_ref, gpp = z["obs"][:, 0], fields["obs"][:, 0]
    dawn = np.concatenate((np.asarray(case.state.plant.carbon)[None], z["carbon"][:-1]))
    leaf = trace["entry_stock"][:, 0]

    def crossing(flag):
        days = np.flatnonzero(flag)
        if not len(days):
            return None
        i = int(days[0])
        return dict(index=i, year=1963 + i // 365, day=i % 365 + 1, clock=int(z["clock"][i]))

    window = 30
    ref_roll = np.convolve(gpp_ref, np.ones(window), "valid")
    pred_roll = np.convolve(gpp, np.ones(window), "valid")
    evaluated = np.r_[np.full(window - 1, np.nan), (pred_roll - ref_roll) / ref_roll]
    events = dict(
        first_daily_10pct_low=crossing(gpp < 0.90 * gpp_ref),
        first_30day_10pct_low=crossing(evaluated < -0.10),
        first_30day_20pct_low=crossing(evaluated < -0.20),
        leaf_first_10pct_low=crossing(leaf < 0.90 * dawn[:, 0]),
        leaf_first_20pct_low=crossing(leaf < 0.80 * dawn[:, 0]),
        first_local_resource_gap_gt01=crossing(abs(fields["carbon.resource"] - z["carbon.resource"]) > 0.1),
    )
    early = []
    for i in range(0, 3 * 365, 30):
        stop = min(i + 30, 3 * 365)
        sl = slice(i, stop)
        row = dict(start_day=i + 1, end_day=stop, start_clock=int(z["clock"][i]))
        for side, record, stock, b in (
            ("physical", z, dawn, budget),
            ("forecast", fields, trace["entry_stock"], trace["budget"]),
        ):
            row[side] = dict(
                gpp=float(record["obs"][sl, 0].sum()),
                npp=float(record["obs"][sl, 1].sum()),
                maintenance=float(record["obs"][sl, 4].sum()),
                leaf_start=float(stock[i, 0]),
                leaf_end=float(b["carbon"][stop - 1, 0]),
                leaf_allocation=float(b["allocation"][sl, 0].sum()),
                leaf_draw=float(b["draw"][sl, 0].sum()),
                leaf_turnover=float(b["turnover"][sl, 0].sum()),
                leaf_death=float(b["dead"][sl, 0].sum()),
                leaf_fraction=float(b["allocation_fraction"][sl, 0].mean()),
                resource=float(record["carbon.resource"][sl].mean()),
                root_coeff=float(b["root_coeff"][sl].mean()),
            )
        early.append(row)
    return dict(events=events, early=early)


def conditional_series(case, z, trace, resource):
    import jax

    from .compact_run import compile_checked, execute

    truth, prediction = physical_inputs(z), trace["inputs"]
    modes, timing = {}, {}
    exe, build = None, None
    checks = {}
    for mode, names in LOCAL.items():
        rows, calls = [], []
        for sl in slices(DAYS):
            values = jax.device_put(
                (
                    case.site,
                    case.state.plant,
                    jax.tree.map(lambda x: x[sl], case.days.air),
                    jax.tree.map(lambda x: x[sl], prediction),
                    jax.tree.map(lambda x: x[sl], truth),
                    mask_of(names),
                )
            )
            if exe is None:
                exe, build = compile_checked(condition, *values)
            result, elapsed = execute(exe, *values)
            rows.append(jax.device_get(result))
            calls.append(elapsed)
            resource()
        result = jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *rows)
        modes[mode] = dict(gpp=result.gpp.sum(1), active=result.assimilate.sum(1))
        timing[mode] = {k: sum(x[k] for x in calls) for k in ("cpu_s", "wall_s")}
        if mode in ("original", "physical"):
            checks[mode] = dict(gpp=result.gpp, gsmean=result.gsmean, active=result.assimilate)
        print("conditional", mode, float(modes[mode]["gpp"].sum()), flush=True)
    base = trace["prediction"]
    controls = local_controls(
        dict(gpp=base.gpp, gsmean=base.gsmean, active=base.assimilate),
        dict(gpp=z["gpp"], gsmean=z["gsmean"], active=z["active"]),
        checks,
    )
    pred_tide = np.asarray(prediction.inundation)
    verify((pred_tide > 0.0).all(), "positive source tide multiplier")
    tide_ratio = modes["original"]["gpp"] * np.asarray(truth.inundation) / pred_tide
    report = dict(
        controls=controls,
        build=build,
        timing=timing,
        max_tide_ratio_gap=float(np.abs(tide_ratio - modes["tide"]["gpp"]).max()),
        annual={k: annual_values(v["gpp"], total=True).tolist() for k, v in modes.items()},
        active={k: annual_values(v["active"], total=True).tolist() for k, v in modes.items()},
    )
    return modes, report


def baseline(args, case, z, row, old_labels, record, persist, resource):
    import jax

    from . import compact_package as package
    from . import daily_joint
    from . import daily_reduced as model
    from . import daily_run as forward
    from . import train_attribution as attr
    from .panel_domain import tree_fields

    budget, proof = physical_budget_series(case, z, resource)
    record["physical_budget"] = proof
    record["physical_budget_sha256"] = package.save_npz(args.output / "physical-budget.npz", budget)
    persist()
    cache = {}
    for name in args.models:
        p, norm, receipt, source, training, base, training_row, optimization = read_fit(args.root_results, name)
        verify(
            training_row["report"] == old_labels and np.array_equal(base["parameters"], case.params),
            "original base admission",
        )
        report = dict(fit=receipt, optimization=optimization)
        record["models"][name] = report
        site, column, params, days, p, norm = jax.device_put((case.site, case.state, case.params, case.days, p, norm))
        initial = model.begin(p, column)
        original_end, original, endpoints, elapsed = blocks(
            forward.block, site, initial, params, days, p, norm, cache, resource
        )
        fields = package.flatten(original)
        report["ordinary"] = elapsed
        report["audit"] = forward.audit(fields, jax.device_get(initial), original_end)
        prefix = package.read_npz(training / SITE / "base.npz", base["daily"])
        report["original_prefix"] = attr.compare_fields(prefix, {k: v[:2190] for k, v in fields.items()})
        final = package.read_npz(training / SITE / "base-end.npz", base["final"])
        report["original_prefix_final"] = attr.compare_fields(final, package.flatten(dict(column=endpoints[1])))
        report["annual_control"] = compare_annual(fields["obs"], source["periods"]["annual"], z["obs"])
        report["objective"] = {
            "first6": np.asarray(daily_joint.carbon_terms(fields["obs"][:2190], z["obs"][:2190])).tolist(),
            "first24": np.asarray(daily_joint.carbon_terms(fields["obs"], z["obs"])).tolist(),
            "names": list(daily_joint.TERMS[:5]),
        }
        print(
            name,
            "ordinary",
            report["original_prefix"]["all_exact"],
            report["annual_control"]["passed"],
            elapsed,
            flush=True,
        )
        persist()
        end, (readout, trace), _, readtime = blocks(trace_block, site, initial, params, days, p, norm, cache, resource)
        report["trace_timing"] = readtime
        report["trace_control"] = attr.compare_fields(fields, package.flatten(readout))
        report["trace_final"] = attr.compare_fields(
            package.flatten(dict(column=original_end)), package.flatten(dict(column=end))
        )
        report["trace_budget_max"] = float(trace["budget_discrepancy"].max())
        report["trace_budget_passed"] = report["trace_budget_max"] <= ATOL
        report["annual"] = annual_detail(case, z, fields, trace, budget)
        report["early_drift"] = first_drift(case, z, fields, trace, budget)
        persist()
        print(
            name,
            "trace",
            report["trace_control"]["all_exact"],
            report["trace_control"]["failed"],
            report["early_drift"]["events"],
            flush=True,
        )
        modes, condition_report = conditional_series(case, z, trace, resource)
        report["conditioned"] = condition_report
        report["artifact_sha256"] = package.save_npz(
            args.output / (name + ".npz"),
            tree_fields(
                dict(
                    original=fields,
                    final=original_end,
                    trace=trace,
                    conditional=modes,
                )
            ),
        )
        report["complete"] = True
        persist()
        print(name, "complete", report["conditioned"]["controls"], flush=True)
        del (
            prefix,
            final,
            original,
            original_end,
            endpoints,
            fields,
            readout,
            trace,
            modes,
            end,
            initial,
            site,
            column,
            params,
            days,
            p,
            norm,
        )
        gc.collect()
    record["complete"] = True
    persist()


def continuous(args, case, z, row, old_labels, record, persist, resource):
    import jax

    from . import compact_package as package
    from . import daily_reduced as model
    from . import daily_run as forward
    from . import train_attribution as attr

    reference_record = read_json(args.baseline / "run.json")
    verify(reference_record["complete"] and reference_record["label"] == row, "completed baseline trace evidence")
    teacher = attr.teacher_ends(z, case.state)
    cache = {}
    for name in args.models:
        p, norm, receipt, _, _, base, training_row, _ = read_fit(args.root_results, name)
        verify(
            training_row["report"] == old_labels and np.array_equal(base["parameters"], case.params), "original base"
        )
        prior = reference_record["models"][name]
        verify(prior["fit"] == receipt and prior["complete"], "baseline fit")
        saved = package.read_npz(args.baseline / (name + ".npz"), prior["artifact_sha256"])
        original = {k.removeprefix("original."): v for k, v in saved.items() if k.startswith("original.")}
        original_final = {"column." + k.removeprefix("final."): v for k, v in saved.items() if k.startswith("final.")}
        del saved
        results, archived = {}, {}
        record["models"][name] = dict(fit=receipt, runs=results)
        site, column, params, days, p, norm, actual_teacher = jax.device_put(
            (case.site, case.state, case.params, case.days, p, norm, teacher)
        )
        initial = model.begin(p, column)
        for key in args.modes:
            mask = attr.mask_of(CONTINUOUS[key])
            end, (daily, stocks, invalid), _, times = blocks(
                attr.block, site, initial, params, days, p, norm, cache, resource, teacher=actual_teacher, mask=mask
            )
            fields = package.flatten(daily)
            result = dict(
                timing=times,
                audit=forward.audit(fields, jax.device_get(initial), end),
                annual={
                    k: annual_values(fields["obs"][:, i], total=i in (0, 1, 4, 5)).tolist()
                    if i in (0, 1, 4, 5)
                    else fields["obs"][364::365, i].tolist()
                    for i, k in enumerate(forward.OBS)
                },
                leaf=annual_values(stocks[:, 0]).tolist(),
                tide=fields["inundation"][::365].tolist(),
                resource=annual_values(fields["carbon.resource"]).tolist(),
                raw_invalid_days=invalid.sum(0).tolist(),
            )
            if key == "original":
                result["control"] = attr.compare_fields(original, fields)
                result["final_control"] = attr.compare_fields(original_final, package.flatten(dict(column=end)))
            if key == "all":
                result["control"] = attr.compare_fields(attr.label_packet(z, case.days), fields)
                result["plant_control"] = attr.compare_fields(dict(plant=z["carbon"]), dict(plant=stocks))
            results[key] = result
            archived[key + ".obs"] = fields["obs"]
            archived[key + ".carbon"] = stocks
            archived[key + ".inundation"] = fields["inundation"]
            archived[key + ".resource"] = fields["carbon.resource"]
            archived[key + ".growth_water"] = fields["carbon.growth_water"]
            persist()
            print(
                name,
                "continuous",
                key,
                float(fields["obs"][:, 0].sum()),
                result.get("control", {}).get("failed"),
                flush=True,
            )
            del end, daily, stocks, invalid, fields
        archive = package.save_npz(args.output / (name + ".npz"), archived)
        record["models"][name].update(artifact_sha256=archive, complete=True)
        persist()
    record["complete"] = True
    persist()


def optical_layers(lai, laitab):
    """Geometry-selected source levels; the separate C3 activity gate still applies."""
    lai, table = np.asarray(lai), np.asarray(laitab)
    verify(table.ndim == 1 and len(table) > 1 and (np.diff(table) > 0.0).all(), "source optical levels")
    return (lai[..., None] >= table[:-1]).sum(axis=-1)


def prefix_leaf_budget(predicted, physical, stop):
    """Signed pre-transition leaf stock discrepancy from both source budgets."""
    contributions = {}
    for key, sign in (("allocation", 1), ("draw", -1), ("credit", 1), ("dead", -1), ("turnover", -1)):
        a, b = np.asarray(predicted[key])[:stop, 0], np.asarray(physical[key])[:stop, 0]
        contributions[key] = dict(
            physical=float(b.sum()), predicted=float(a.sum()), signed_difference=float(sign * (a.sum() - b.sum()))
        )
    return dict(contributions=contributions, net_difference=sum(v["signed_difference"] for v in contributions.values()))


def threshold_probe(case, day_index, inputs, threshold):
    """Actual crossing-day source C3 values and local AD of the LAI gate."""
    import jax
    import jax.numpy as jnp

    from .daily_canopy import evaluate

    site, air, q, proto = jax.device_put(
        (
            case.site,
            jax.tree.map(lambda x: x[day_index], case.days.air),
            jax.tree.map(lambda x: x[day_index], inputs),
            case.state.plant,
        )
    )

    def f(lai):
        plant = proto._replace(lai=lai, veget=1 - jnp.exp(-lai), vcmax=q.vcmax, temp_growth=q.temp_growth)
        return evaluate(site, plant, air, q.inundation, q.humrel, q.qsurf).gpp.sum()

    f = jax.jit(f)
    derivative = jax.jit(jax.value_and_grad(f))
    points = dict(
        actual=float(q.lai), below=float(threshold - 1e-6), exact=float(threshold), above=float(threshold + 1e-6)
    )
    out = {}
    for name, value in points.items():
        x = jnp.asarray(value, dtype=jnp.float64)
        y, reverse = derivative(x)
        _, forward = jax.jvp(f, (x,), (jnp.ones_like(x),))
        verify(np.isfinite([float(y), float(reverse), float(forward)]).all(), "source optical AD")
        np.testing.assert_allclose(reverse, forward, atol=1e-12, rtol=0.0)
        out[name] = dict(lai=value, gpp=float(y), jvp=float(forward), vjp=float(reverse))
    out["finite_crossing_jump"] = out["above"]["gpp"] - out["below"]["gpp"]
    out["finite_crossing_slope"] = out["finite_crossing_jump"] / 2e-6
    return out


def fixed_inlet_budget_probe(params, geometry, stock, predicted, physical, gpp_pred, gpp_physical):
    """Compare local leaf increments before the first optical crossing.

    Each condition fixes the same forecast inlet stocks. Summed differences
    are accumulated *local* effects, not the outcome of a second trajectory.
    """
    import jax
    import jax.numpy as jnp

    from . import compact_carbon as c
    from .carbon_pilot import day

    def one(s, gpp, resource, air, root):
        parts = c.maintenance_parts(s[:12], air, root)
        new, b = day(s, jnp.concatenate((gpp[None], parts, resource[None])), params[2:])
        return jnp.stack((new[0], b.allocation[0], b.draw[0], b.dead[0], b.turnover[0], b.maintenance, b.npp))

    fn = jax.jit(jax.vmap(one))
    pr, pp = predicted, physical
    air, root = jnp.asarray(pr["air_coeff"]), jnp.asarray(pr["root_coeff"])
    r, g = jnp.asarray(pr["resource"]), jnp.asarray(gpp_pred)
    rp, gp = jnp.asarray(pp["resource"]), jnp.asarray(gpp_physical)
    root_t = jnp.asarray(pp["root_coeff"])
    source = fn(stock, g, r, air, root)
    choices = {
        "resource": fn(stock, g, rp, air, root),
        "root_temperature": fn(stock, g, r, air, root_t),
        "gpp": fn(stock, gp, r, air, root),
        "resource_and_root_temperature": fn(stock, g, rp, air, root_t),
        "all": fn(stock, gp, rp, air, root_t),
    }
    names = ("leaf_end", "leaf_allocation", "leaf_draw", "leaf_death", "leaf_turnover", "maintenance", "npp")
    return dict(
        source=np.asarray(source),
        differences={
            key: dict(zip(names, np.asarray(v - source).sum(0).tolist(), strict=True)) for key, v in choices.items()
        },
    )


def layer_diagnosis(args, case, z, row, record, persist, resource):
    from . import compact_package as package

    verify(
        args.baseline is not None and args.continuous is not None,
        "layer evidence requires original and substituted trajectories",
    )
    base = read_json(args.baseline / "run.json")
    variants = read_json(args.continuous / "run.json")
    verify(
        base["complete"] and variants["complete"] and base["label"] == variants["label"] == row,
        "matched diagnostic evidence",
    )
    physical_budget = package.read_npz(args.baseline / "physical-budget.npz", base["physical_budget_sha256"])
    table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
    actual_lai = np.asarray(z["lai"])
    ref_layer = optical_layers(actual_lai, table)
    threshold_index = int(np.searchsorted(table[:-1], actual_lai.min(), side="right") - 1)
    threshold = float(table[threshold_index])
    verify(threshold > 0.01, "positive optical threshold")
    record["layer_table"] = table.tolist()
    record["threshold"] = dict(
        index=threshold_index,
        value=threshold,
        leaf_carbon=threshold / 0.0153,
        physical_min_lai=float(actual_lai.min()),
        physical_margin=float(actual_lai.min() - threshold),
        physical_below=int((actual_lai < threshold).sum()),
    )
    ref = np.asarray(z["obs"][:, 0])
    dawn = np.concatenate((np.asarray(case.state.plant.carbon)[None], z["carbon"][:-1]))
    for name in args.models:
        b = base["models"][name]
        v = variants["models"][name]
        verify(b["fit"] == v["fit"] and b["complete"] and v["complete"], "same candidate layer diagnosis")
        a = package.read_npz(args.baseline / (name + ".npz"), b["artifact_sha256"])
        d = package.read_npz(args.continuous / (name + ".npz"), v["artifact_sha256"])
        forecast = CanopyInputs(*(a["trace.inputs." + k] for k in CanopyInputs._fields))
        pred = np.asarray(a["original.obs"][:, 0])
        layer = optical_layers(forecast.lai, table)
        cross = np.flatnonzero(forecast.lai < threshold)
        verify(len(cross) > 0, "observed optical layer transition")
        i = int(cross[0])
        same = layer == ref_layer
        report = dict(
            fit=b["fit"],
            first_below=dict(index=i, year=1963 + i // 365, day=i % 365 + 1, clock=int(z["clock"][i])),
            below_days=int(len(cross)),
            min_lai=float(forecast.lai.min()),
            mean_layers_physical=annual_values(ref_layer).tolist(),
            mean_layers_forecast=annual_values(layer).tolist(),
            mismatch_days=annual_values(~same, total=True).tolist(),
            same_layer_gap=float((ref - pred)[same].sum()),
            different_layer_gap=float((ref - pred)[~same].sum()),
            area_same_layer_max=float(np.abs(a["conditional.area.gpp"][same] - pred[same]).max(initial=0)),
            area_different_layer_effect=float((a["conditional.area.gpp"] - pred)[~same].sum()),
        )
        report["crossing"] = [
            dict(
                index=k,
                calendar_day=k % 365 + 1,
                clock=int(z["clock"][k]),
                lai=float(forecast.lai[k]),
                physical_lai=float(actual_lai[k]),
                leaf=float(a["trace.entry_stock"][k, 0]),
                physical_leaf=float(dawn[k, 0]),
                layers=int(layer[k]),
                physical_layers=int(ref_layer[k]),
                gpp=float(pred[k]),
                physical_gpp=float(ref[k]),
                area_gpp=float(a["conditional.area.gpp"][k]),
                h_gpp=float(a["conditional.humrel.gpp"][k]),
                q_gpp=float(a["conditional.qsurf.gpp"][k]),
                vcmax_gpp=float(a["conditional.vcmax.gpp"][k]),
                tide=float(forecast.inundation[k]),
                physical_tide=float(z["inundation"][k]),
            )
            for k in range(i - 2, i + 3)
        ]
        budget = {k: a["trace.budget." + k] for k in physical_budget if "trace.budget." + k in a}
        before = prefix_leaf_budget(budget, physical_budget, i)
        before["entry_difference"] = float(a["trace.entry_stock"][i, 0] - dawn[i, 0])
        before["closure"] = abs(before["entry_difference"] - before["net_difference"])
        verify(before["closure"] <= ATOL, "pre-layer leaf-budget closure")
        report["prefix_leaf_budget"] = before
        report["prefix_resource"] = dict(
            physical_mean=float(z["carbon.resource"][:i].mean()),
            predicted_mean=float(a["original.carbon.resource"][:i].mean()),
            physical_alloc_leaf_mean=float(physical_budget["allocation_fraction"][:i, 0].mean()),
            predicted_alloc_leaf_mean=float(budget["allocation_fraction"][:i, 0].mean()),
        )
        report["threshold_probe"] = threshold_probe(case, i, forecast, threshold)
        p = {k: budget[k][:i] for k in ("air_coeff", "root_coeff")}
        p["resource"] = a["original.carbon.resource"][:i]
        q = {k: physical_budget[k][:i] for k in ("air_coeff", "root_coeff")}
        q["resource"] = z["carbon.resource"][:i]
        probe = fixed_inlet_budget_probe(
            case.params, case.site.geometry, a["trace.entry_stock"][:i], p, q, pred[:i], ref[:i]
        )
        report["fixed_inlet_budget"] = dict(
            differences=probe["differences"],
            original_leaf_error=float(np.max(abs(probe["source"][:, 0] - a["trace.exit_stock"][:i, 0]))),
        )
        report["continuous_layers"] = {}
        for mode in v["runs"]:
            area = 0.0153 * np.r_[dawn[0, 0], d[mode + ".carbon"][:-1, 0]]
            geom = optical_layers(area, table)
            first = np.flatnonzero(area < threshold)
            report["continuous_layers"][mode] = dict(
                first_below=None if not len(first) else int(first[0] + 1),
                below=int(len(first)),
                minimum_lai=float(area.min()),
                mean_layers=annual_values(geom).tolist(),
                total_gpp=float(d[mode + ".obs"][:, 0].sum()),
            )
        record["models"][name] = report
        series = dict(
            clock=z["clock"],
            physical_lai=actual_lai,
            forecast_lai=forecast.lai,
            physical_layers=ref_layer,
            forecast_layers=layer,
            physical_gpp=ref,
            forecast_gpp=pred,
            area_gpp=a["conditional.area.gpp"],
        )
        report["artifact_sha256"] = package.save_npz(args.output / (name + ".npz"), series)
        persist()
        print(
            name, "optical", report["first_below"], report["threshold_probe"], report["fixed_inlet_budget"], flush=True
        )
        resource()
        del a, d, forecast, budget, probe, series
        gc.collect()
    record["complete"] = True
    persist()


def resource_factors(week, tsoil, shum, geometry):
    """The existing nitrogen proxy and weekly water limitation, from post memories."""
    import jax.numpy as jnp

    t = jnp.sum(tsoil * geometry.nitrogen_weights, axis=-1)
    h = jnp.sum(shum * geometry.nitrogen_weights, axis=-1)
    hum = jnp.clip(h, 0.5, 1.0)
    temp = jnp.clip(2 ** ((t - 273.15 - 25.0) / 10.0), 0.1, 1.0)
    water = jnp.clip(week, 0.1, 1.0)
    nitrogen = jnp.clip(hum * temp, 0.1, 1.0)
    return dict(
        nitrogen_t=t,
        nitrogen_h=h,
        temp_factor=temp,
        hum_factor=hum,
        limit_w=water,
        limit_n=nitrogen,
        resource=jnp.minimum(water, nitrogen),
    )


def physical_memory(initial, params, geometry, days, z):
    """Only the source seasonal memory updates, driven by original labels."""
    import jax
    import jax.numpy as jnp

    from . import compact_carbon as c

    f = c.CompactCarbonForcing(z["gpp"], days.air.temp_air, z["growth"], z["stempdiag"], z["shumdiag"])

    def step(carry, item):
        old_week, old_tsoil, old_shum, old_t2m, first = carry
        forcing, new_year = item
        flag = first | new_year
        _, air, wet, soil_t, soil_h, _, _, _ = c.fold(forcing, params[1], geometry.root_weights)
        week = c.relax(old_week, wet, 7, flag)
        tsoil = c.relax(old_tsoil, soil_t, 20, flag)
        shum = c.relax(old_shum, soil_h, 20, flag)
        t2m = c.relax(old_t2m, air, 20, flag)
        return (week, tsoil, shum, t2m, jnp.asarray(False)), dict(
            week=week, tsoil=tsoil, shum=shum, t2m=t2m, **resource_factors(week, tsoil, shum, geometry)
        )

    return jax.lax.scan(
        step,
        (
            initial.moiavail_week,
            initial.tsoil_month,
            initial.soilhum_month,
            initial.t2m_month,
            initial.firstcall_season,
        ),
        (f, days.new_year),
    )[1]


def annual_tide(site, stocks):
    import jax
    import jax.numpy as jnp

    from jax_orchidee.sechiba import diffuco as df

    def one(stock):
        biomass = jnp.zeros((1, 14, 12, 1), dtype=stock.dtype).at[0, 13, :, 0].set(stock[:12])
        x = df.mangrove_control_inundation(
            df.ControlInundateInputs(
                z_soil=site.z_soil, rprof=site.rprof, tide_height=site.tide, biomass=biomass, pft_index=13
            ),
            **site.aeration,
        )
        return dict(
            control=x.control_inudate[0],
            st=x.agr.agb_agr_st[0],
            pn=x.agr.agb_agr_pn[0],
            h_st=x.agr.h_agr_st[0],
            h_pn=x.agr.h_agr_pn[0],
            root_inudate=x.frac_root_inudate.mean(),
            root_anoxia=x.frac_root_anoxia.mean(),
            vent_st=x.ventilation.frac_root_ven_st.mean(),
            vent_pn=x.ventilation.frac_root_ven_pn.mean(),
        )

    return jax.vmap(one)(stocks)


def resource_swap(predicted, truth, name):
    """Local resource changes with only one of its three factors supplied."""
    humid = truth["hum_factor"] if name == "soil_humidity" else predicted["hum_factor"]
    temp = truth["temp_factor"] if name == "soil_temperature" else predicted["temp_factor"]
    wet = truth["limit_w"] if name == "growth_water" else predicted["limit_w"]
    return np.minimum(wet, np.clip(humid * temp, 0.1, 1.0))


def upstream_diagnosis(args, case, z, row, record, persist, resource):
    import jax

    from . import compact_package as package

    verify(args.baseline is not None, "upstream diagnosis requires baseline")
    base = read_json(args.baseline / "run.json")
    verify(base["complete"] and base["label"] == row, "matched baseline")
    keys = ("nitrogen_t", "nitrogen_h", "temp_factor", "hum_factor", "limit_w", "limit_n", "resource")
    f = jax.jit(physical_memory)
    physical = jax.device_get(
        f(
            case.state.plant,
            case.params,
            case.site.geometry,
            case.days,
            {k: z[k] for k in ("gpp", "growth", "stempdiag", "shumdiag")},
        )
    )
    source_gaps = {k: float(np.abs(physical[k] - z["carbon." + k]).max()) for k in ("limit_w", "limit_n", "resource")}
    verify(all(x <= ATOL for x in source_gaps.values()), "source memory resource control")
    physical_dawn = np.concatenate((np.asarray(case.state.plant.carbon)[None], z["carbon"][:-1]))
    tide_fn = jax.jit(annual_tide)
    phy_tide = jax.device_get(tide_fn(case.site, physical_dawn[::365]))
    record["tide_parameters"] = {k: np.asarray(v).tolist() for k, v in case.site.aeration.items()}
    record["physical_control"] = dict(
        resource=source_gaps, tide=float(np.abs(phy_tide["control"] - z["inundation"][::365]).max())
    )
    verify(record["physical_control"]["tide"] <= ATOL, "source annual tide control")
    record["physical_tide"] = {k: np.asarray(v).tolist() for k, v in phy_tide.items()}
    for name in args.models:
        meta = base["models"][name]
        trace = package.read_npz(args.baseline / (name + ".npz"), meta["artifact_sha256"])
        pred = jax.device_get(
            resource_factors(
                trace["trace.week"], trace["trace.soil_t_memory"], trace["trace.soil_h_memory"], case.site.geometry
            )
        )
        pred_gaps = {
            k: float(np.abs(pred[k] - trace["original.carbon." + k]).max()) for k in ("limit_w", "limit_n", "resource")
        }
        verify(all(x <= ATOL for x in pred_gaps.values()), "forecast memory control")
        tide = jax.device_get(tide_fn(case.site, trace["trace.entry_stock"][::365]))
        tide_gap = float(np.abs(tide["control"] - trace["original.inundation"][::365]).max())
        verify(tide_gap <= ATOL, "forecast annual tide control")
        table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
        threshold = float(table[np.searchsorted(table[:-1], np.min(z["lai"]), side="right") - 1])
        cross = int(np.flatnonzero(trace["trace.inputs.lai"] < threshold)[0])
        swapped = {k: resource_swap(pred, physical, k) for k in ("growth_water", "soil_humidity", "soil_temperature")}
        windows = dict(
            first90=slice(0, 90),
            first_year=slice(0, 365),
            before_crossing=slice(0, cross),
            second_year_before_cross=slice(365, cross),
            full24=slice(0, DAYS),
        )
        summary = {}
        for key, sl in windows.items():
            summary[key] = dict(
                physical={k: float(physical[k][sl].mean()) for k in keys},
                forecast={k: float(pred[k][sl].mean()) for k in keys},
                replaced_resource={k: float(v[sl].mean()) for k, v in swapped.items()},
                physical_limit_n_days=int((physical["limit_n"][sl] < physical["limit_w"][sl]).sum()),
                pred_limit_n_days=int((pred["limit_n"][sl] < pred["limit_w"][sl]).sum()),
            )
        report = dict(
            fit=meta["fit"],
            checks=dict(
                resource=pred_gaps,
                tide=tide_gap,
                growth_temperature=float(np.abs(trace["trace.inputs.temp_growth"] - z["temp_growth"]).max()),
            ),
            resource_windows=summary,
            tide={k: np.asarray(v).tolist() for k, v in tide.items()},
        )
        for side, values in (("physical", phy_tide), ("forecast", tide)):
            result = {}
            for pool, threshold_key, height_key in (
                ("st", "agb_agr_ven_all_st", "h_agr_max_st"),
                ("pn", "agb_agr_ven_all_pn", "h_agr_max_pn"),
            ):
                hits = np.flatnonzero(values[pool] >= float(case.site.aeration[threshold_key]))
                heights = np.flatnonzero(values["h_" + pool] >= float(case.site.aeration[height_key]))
                result[pool] = dict(
                    first_full_mass=None if not len(hits) else int(1963 + hits[0]),
                    first_height_cap=None if not len(heights) else int(1963 + heights[0]),
                )
            report[side + "_aeration_thresholds"] = result
        record["models"][name] = report
        report["artifact_sha256"] = package.save_npz(
            args.output / (name + ".npz"),
            {
                **{"physical." + k: physical[k] for k in keys},
                **{"predicted." + k: pred[k] for k in keys},
                **{"swap." + k: v for k, v in swapped.items()},
            },
        )
        persist()
        print(
            name,
            "upstream",
            summary["before_crossing"],
            report["checks"],
            report["physical_aeration_thresholds"],
            report["forecast_aeration_thresholds"],
            flush=True,
        )
        resource()
        del trace, pred, swapped
        gc.collect()
    record["complete"] = True
    persist()


def run(args):
    from .compact_sites import free_virtual_kib
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    verify(free_virtual_kib() > 9 * 1024**2, "free virtual memory >9 GiB")
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(
        proc.cpu_affinity() == [14]
        and all(
            os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "CPU14 single thread",
    )
    record = dict(
        **identity(args),
        runtime=ident,
        method=args.stage,
        site=SITE,
        arm="base",
        days=DAYS,
        diagnostic_only=True,
        training_usable=False,
        source=scripts(
            (
                "long_transition",
                "daily_reduced",
                "daily_canopy",
                "daily_boundary",
                "daily_run",
                "train_attribution",
                "compact_carbon",
                "carbon_pilot",
            )
        ),
        models={},
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def resource():
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - cpu, wall_s=perf_counter() - start
        )
        verify(record["peak_mib"] < MAX_MIB and record["cpu_s"] < MAX_CPU_S, "diagnostic resource limit")

    def persist():
        resource()
        write(args.output / "run.json", record)

    case, z, row, old_labels = load_case(args.root_results, ident)
    record["label"] = row
    record["case"] = case.origin
    record["parameters"] = np.asarray(case.params).tolist()
    persist()
    if args.stage == "baseline":
        baseline(args, case, z, row, old_labels, record, persist, resource)
    elif args.stage == "continuous":
        verify(args.baseline is not None, "continuous substitutions require prior baseline")
        continuous(args, case, z, row, old_labels, record, persist, resource)
    elif args.stage == "layers":
        layer_diagnosis(args, case, z, row, record, persist, resource)
    else:
        upstream_diagnosis(args, case, z, row, record, persist, resource)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "root_results", "cache", "output"):
        parser.add_argument("--" + key.replace("_", "-"), dest=key, type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--continuous", type=Path)
    parser.add_argument("--stage", required=True, choices=("baseline", "continuous", "layers", "upstream"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--modes", nargs="+", choices=tuple(CONTINUOUS), default=tuple(CONTINUOUS))
    parser.add_argument("--cpu", type=int, default=14)
    run(parser.parse_args())
