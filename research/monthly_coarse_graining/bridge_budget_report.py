"""Independent B12 archive readback, daily water accounts and station-paired gates."""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "water", "input", "reference", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_budget_eval as c
from . import bridge_conductance_report as streaming
from . import bridge_soil_consistency as consistency
from . import bridge_soil_report as b8
from . import bridge_soil_roll_report as b9
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e, b, balance = c.e, c.b, c.balance
require = c.require
FIELDS = ("soil_end", *b.LEDGER)
CONTRASTS = (("closed", "open"), ("penalty", "open"), ("closed", "penalty"))
LEVEL_FIELDS = (*b9.LEVEL_FIELDS, "physical_mean", "predicted_mean")
CHANGE_FIELDS = (*b9.CHANGE_FIELDS, "same_direction")
LAYER_FIELDS = tuple(dict.fromkeys((*b9.LAYER_FIELDS, *CHANGE_FIELDS)))
KEY = ("mode", "seed", "condition", "site", "arm")
COMMON = ("mode", "seed", "condition", "window")
TABLES = {
    "levels": (
        (*KEY, "window", "variable", "period", "count", *LEVEL_FIELDS),
        (*COMMON, "variable", "period"),
        LEVEL_FIELDS,
        "level_entries",
    ),
    "layers": (
        (*KEY, "window", "variable", "metric", "layer", "count", *LAYER_FIELDS),
        (*COMMON, "variable", "metric", "layer"),
        LAYER_FIELDS,
        "layer_entries",
    ),
    "responses": (
        (*KEY, "window", "variable", "period", "count", *CHANGE_FIELDS),
        (*COMMON, "variable", "period"),
        CHANGE_FIELDS,
        "response_entries",
    ),
}


def checked_packet(folder, receipt, target):
    path = folder / receipt["file"]
    require(path.stat().st_size == receipt["bytes"], "B12 raw length")
    b8.audit.checked(path, receipt["sha"])
    with np.load(path, allow_pickle=False) as data:
        p = dict(data)
    n = e.DAYS
    shapes = dict(
        h=(n, 48),
        mc=(n, 11),
        roots=(n, 11),
        growth=(3, 3),
        profile=(3, 11, 3),
        profile_zero=(3, 11),
        profile_switch=(3, 11),
        ledger=(n, 6),
        raw_mc=(n, 11),
        raw_ledger=(n, 6),
        residual=(n,),
        imbalance=(n,),
        ground=(n,),
        entry_mc=(n, 11),
        entry_roots=(n, 11),
        entry_h=(n,),
        entry_store=(n,),
        growth_end=(n,),
        profile_end=(n, 11),
    )
    require(set(shapes) == set(p), "B12 raw fields")
    for key, shape in shapes.items():
        value = p[key]
        require(value.shape == shape and np.isfinite(value).all(), (key, "raw shape"))
        if key in ("profile_zero", "profile_switch"):
            require(value.dtype.kind in "iu" and (value >= 0).all(), "B12 profile counts")
            np.testing.assert_array_equal(value[0] + value[1], value[2])
        else:
            require(value.dtype == np.float64, "B12 raw precision")
        if key in ("profile", "growth"):
            np.testing.assert_allclose(value[0] + value[1], value[2], atol=1e-8, rtol=1e-11)
            require((value[..., 1:] >= 0).all(), "B12 moment signs")
    for key in ("h", "roots", "growth_end", "profile_end"):
        require(p[key].min() >= -e.ATOL and p[key].max() <= 1 + e.ATOL, (key, "range"))
    np.testing.assert_allclose(p["roots"].sum(axis=1), 1.0, atol=e.ATOL, rtol=0)
    np.testing.assert_array_equal(p["roots"][:, 0], 0.0)
    for i, cut in enumerate(c.WINDOWS.values()):
        count = target.h[cut].size
        actual = (target.profile[cut] == 0).sum(axis=(0, 1))
        predicted, changed = p["profile_zero"][i], p["profile_switch"][i]
        require(
            (predicted <= count).all()
            and (changed >= abs(actual - predicted)).all()
            and (changed <= np.minimum(actual + predicted, 2 * count - actual - predicted)).all(),
            "B12 profile count feasibility",
        )
    return p


def verify_readback(key, raw, initial, teacher, payload, plant, rain, scale, proof):
    b8.validate_control(proof)
    require(proof["entering_checked"], "B12 raw entry control")
    observed = b.State(*(raw["entry_" + v] for v in b.State._fields))
    actual = e.Output(raw["h"], None, None, raw["mc"], raw["roots"])
    expected = teacher if key["condition"] == "day" else c.previous(initial, actual, raw["ledger"])
    for a, v in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(a, v)
    annual = plant[:, -1] > 0
    np.testing.assert_array_equal(annual, np.arange(e.DAYS) % 365 == 0)
    entering = np.where(annual[:, None], payload["reset"], observed.roots)
    require(not ((raw["roots"] > 0) & ~(entering > 0)).any(), "B12 readback root support")
    current = c.check_budget(raw, rain, 0.4 * plant[:, 0] * plant[:, 1], scale, key["mode"] == "closed")
    require(current.keys() == proof["budget"].keys(), "B12 budget proof fields")
    for k, v in current.items():
        old = proof["budget"][k]
        if v is None or isinstance(v, (bool, int)):
            require(v == old, (k, "budget discrete proof"))
        else:
            np.testing.assert_allclose(v, old, atol=1e-12, rtol=1e-11)
    rows = [dict(**key, control="first", **proof["first"])]
    rows.extend(dict(**key, control="replay/" + k, **v) for k, v in proof["replay"].items())
    rows.append(dict(**key, control="budget", **current))
    return rows


def layer_integral(mc, dz):
    """Float64 NumPy reconstruction of hydrol_soil 6473–6536."""
    first = dz[1] * (3 * mc[..., :1] + mc[..., 1:2]) / 8
    middle = dz[1:-1] * (3 * mc[..., 1:-1] + mc[..., :-2]) / 8 + dz[2:] * (3 * mc[..., 1:-1] + mc[..., 2:]) / 8
    last = dz[-1] * (3 * mc[..., -1:] + mc[..., -2:-1]) / 8
    return np.concatenate((first, middle, last), axis=-1)


def physical_end(mc, roots, dz):
    """Warm mineral USDA2 end diagnostics in the source's operation order.

    The static diagnostics use the saved end roots. The fixed-point root test
    independently reapplies the permitted dynamic-root rule once.
    """
    mcl = np.minimum(mc, 0.057 + (mc - 0.057))
    sm = layer_integral(mcl, dz)
    sw = layer_integral(np.full(11, 0.057), dz)
    sf = layer_integral(np.full(11, 0.071), dz)
    ss = layer_integral(np.full(11, 0.41), dz)
    wet = np.clip((sm - sw) * (ss - sw) / (ss - sw) ** 2, 0, 1)
    profile = np.clip(wet * ((0.41 - 0.057) / (0.071 - 0.057)), 0, 1)
    growth_factor = np.clip((sm - sw) * (sf - sw) / (sf - sw) ** 2, 0, 1)
    supply_factor = np.clip((sm - sw) / (0.8 * (sf - sw)) * (sf - sw) / (sf - sw), 0, 1)
    supply_factor[..., 0] = 0
    candidate = np.where(roots > 0, supply_factor, 0)
    total = candidate.sum(axis=-1, keepdims=True)
    fixed = np.where(total > 0, candidate / np.where(total > 0, total, 1), roots)
    return dict(
        h=(supply_factor * roots).sum(axis=-1),
        growth=(growth_factor * roots).sum(axis=-1),
        profile=profile,
        fixed=fixed,
    )


def teacher_diagnostics(key, target, dz):
    actual = physical_end(target.mc, target.roots, dz)
    rows = []
    for name, values in (("h", target.h[:, -1]), ("growth", target.growth[:, -1]), ("profile", target.profile[:, -1])):
        diff = float(abs(values - actual[name]).max())
        require(diff <= c.BUDGET_ATOL, ("B12 teacher end diagnosis", name, diff))
        gate = e.GATE if name == "h" else 0.0
        rows.append(
            dict(
                **key,
                control="teacher_end/" + name,
                elements=values.size,
                max_abs=diff,
                gate_mismatch=int(((values > gate) != (actual[name] > gate)).sum()),
            )
        )
    rows.append(
        dict(
            **key,
            control="teacher_end/fixed_root",
            elements=target.roots.size,
            max_abs=float(abs(target.roots - actual["fixed"]).max()),
            gate_mismatch=int(((target.roots > 0) != (actual["fixed"] > 0)).sum()),
        )
    )
    return rows


def diagnostic_rows(key, raw, target, dz, light):
    actual = physical_end(raw["mc"], raw["roots"], dz)
    shapes = consistency.moisture_shape(raw["mc"])
    rows = []
    for window, cut in c.WINDOWS.items():
        ph, th = raw["h"][cut, -1], target.h[cut, -1]
        h, g, profile = actual["h"][cut], actual["growth"][cut], actual["profile"][cut]
        roots, fixed = raw["roots"][cut], actual["fixed"][cut]
        lit = light[cut, -1]
        tv = abs(roots - fixed).sum(axis=1) / 2
        rows.append(
            dict(
                **key,
                window=window,
                count=len(h),
                light_days=int(lit.sum()),
                h_internal_mae=float(abs(h - ph).mean()),
                h_internal_bias=float((h - ph).mean()),
                h_direct_teacher_mae=float(abs(ph - th).mean()),
                h_reconstructed_teacher_mae=float(abs(h - th).mean()),
                h_internal_gate=float(((h > e.GATE) != (ph > e.GATE)).mean()),
                h_internal_mae_lit=float(abs(h[lit] - ph[lit]).mean()) if lit.any() else None,
                growth_internal_mae=float(abs(g - raw["growth_end"][cut]).mean()),
                profile_internal_mae=float(abs(profile - raw["profile_end"][cut]).mean()),
                profile_internal_switch=float(((profile > 0) != (raw["profile_end"][cut] > 0)).mean()),
                root_fixedpoint_tv=float(tv.mean()),
                root_fixedpoint_mismatch=float((tv > e.ATOL).mean()),
                root_support_impossible=float(((roots > 0) & (fixed == 0)).any(axis=1).mean()),
                **{name: float(v[cut].mean()) for name, v in shapes.items()},
            )
        )
    return rows


def daily_fields(raw, fields, width):
    predicted = dict(soil_end=raw["mc"] @ width, **{k: raw["ledger"][:, j] for j, k in enumerate(b.LEDGER)})
    physical = {k: fields[k] for k in FIELDS}
    return physical, predicted


def daily_levels(key, physical, predicted):
    rows = []
    for window, cut in c.WINDOWS.items():
        for variable in FIELDS:
            a, v = physical[variable][cut], predicted[variable][cut]
            rows.append(
                dict(
                    **key,
                    window=window,
                    variable=variable,
                    period="daily",
                    count=len(a),
                    physical_mean=float(a.mean()),
                    predicted_mean=float(v.mean()),
                    **e.metric_row(v - a),
                )
            )
    return rows


def response_values(observed, simulated):
    error = simulated - observed
    actual, pred = float(observed.mean()), float(simulated.mean())
    return dict(
        physical=actual,
        predicted=pred,
        error=float(error.mean()),
        physical_abs=float(abs(observed).mean()),
        predicted_abs=float(abs(simulated).mean()),
        error_abs=float(abs(error).mean()),
        same_direction=float(np.sign(actual) == np.sign(pred)),
    )


def daily_changes(key, physical, predicted, physical_base, predicted_base, target, raw, target_base, raw_base):
    rows, layers = [], []
    for window, cut in c.WINDOWS.items():
        for variable in FIELDS:
            a = physical[variable][cut] - physical_base[variable][cut]
            v = predicted[variable][cut] - predicted_base[variable][cut]
            rows.append(
                dict(**key, window=window, variable=variable, period="daily", count=len(a), **response_values(a, v))
            )
        a = target.mc[cut] - target_base.mc[cut]
        v = raw["mc"][cut] - raw_base["mc"][cut]
        rows.append(dict(**key, window=window, variable="mc", period="daily", count=a.size, **response_values(a, v)))
        for layer in range(11):
            layers.append(
                dict(
                    **key,
                    window=window,
                    variable="mc",
                    metric="response",
                    layer=layer + 1,
                    count=len(a),
                    **response_values(a[:, layer], v[:, layer]),
                )
            )
    return rows, layers


def balance_rows(key, raw, rain, width, fields, teacher_mc):
    values = c.budget_values(raw, rain, width)
    rows, ranges = [], []
    for window, cut in c.WINDOWS.items():
        residual, imbalance = values["residual"][cut], values["imbalance"][cut]
        soil_start, soil_end = values["before"][cut], values["soil_end"][cut]
        store_start, store_end = raw["entry_store"][cut], raw["ledger"][cut, 0]
        shift = abs(values["y"][cut] - values["x"][cut]).sum(axis=1)
        rows.append(
            dict(
                **key,
                window=window,
                count=len(residual),
                residual_mae=float(abs(residual).mean()),
                residual_sum=float(residual.sum()),
                residual_sum_abs=float(abs(residual.sum())),
                residual_max=float(abs(residual).max()),
                residual_prefix_max=float(abs(np.cumsum(residual)).max()),
                residual_over=int((abs(residual) > c.BUDGET_ATOL).sum()),
                imbalance_mae=float(abs(imbalance).mean()),
                imbalance_sum=float(imbalance.sum()),
                imbalance_sum_abs=float(abs(imbalance.sum())),
                imbalance_max=float(abs(imbalance).max()),
                imbalance_prefix_max=float(abs(np.cumsum(imbalance)).max()),
                imbalance_over=int((abs(imbalance) > c.BUDGET_ATOL).sum()),
                projection_shift_mae=float(shift.mean()),
                projection_shift_max=float(shift.max()),
                rain_total=float(rain[cut].sum()),
                ground_total=float(values["ground"][cut].sum()),
                soil_initial=float(soil_start[0]),
                soil_final=float(soil_end[-1]),
                store_initial=float(store_start[0]),
                store_final=float(store_end[-1]),
                soil_increment_total=float((soil_end - soil_start).sum()),
                store_increment_total=float((store_end - store_start).sum()),
                **{k + "_total": float(raw["ledger"][cut, j].sum()) for j, k in enumerate(b.LEDGER) if j},
            )
        )
        for variable in ("soil_end", "mc", *b.LEDGER):
            if variable == "soil_end":
                a, v = values["raw_end"][cut], values["soil_end"][cut]
                reference = fields["soil_end"][cut]
            elif variable == "mc":
                a, v = raw["raw_mc"][cut], raw["mc"][cut]
                reference = teacher_mc[cut]
            else:
                j = b.LEDGER.index(variable)
                a, v = raw["raw_ledger"][cut, j], raw["ledger"][cut, j]
                reference = fields[variable][cut]
            lo, hi = float(reference.min()), float(reference.max())
            ranges.append(
                dict(
                    **key,
                    window=window,
                    variable=variable,
                    count=a.size,
                    raw_min=float(a.min()),
                    raw_max=float(a.max()),
                    final_min=float(v.min()),
                    final_max=float(v.max()),
                    teacher_min=lo,
                    teacher_max=hi,
                    raw_negative=int((a < 0).sum()),
                    final_negative=int((v < 0).sum()),
                    teacher_negative=int((reference < 0).sum()),
                    raw_zero=int((a == 0).sum()),
                    final_zero=int((v == 0).sum()),
                    teacher_zero=int((reference == 0).sum()),
                    raw_below_teacher_min=int((a < lo - c.BUDGET_ATOL).sum()),
                    raw_above_teacher_max=int((a > hi + c.BUDGET_ATOL).sum()),
                    final_below_teacher_min=int((v < lo - c.BUDGET_ATOL).sum()),
                    final_above_teacher_max=int((v > hi + c.BUDGET_ATOL).sum()),
                    raw_mean=float(a.mean()),
                    final_mean=float(v.mean()),
                    teacher_mean=float(reference.mean()),
                    shift_mae=float(abs(v - a).mean()),
                    shift_max=float(abs(v - a).max()),
                )
            )
    return rows, ranges


def soil_primary(levels, changes, complete):
    primary = defaultdict(dict)
    for rows, metric in ((levels, "level"), (changes, "response")):
        for r in rows:
            mode, seed, condition, site, window = (r[k] for k in ("mode", "seed", "condition", "site", "window"))
            if r["variable"] != "soil_end" or r["period"] != "daily" or site not in complete[mode, seed, condition]:
                continue
            value = primary[mode, seed, condition, window, site]
            value.setdefault(metric, {})[r["arm"]] = r["mae" if metric == "level" else "error_abs"]
            if metric == "response":
                value.setdefault("zero_response", {})[r["arm"]] = r["physical_abs"]
    result = {}
    for key, row in primary.items():
        require(
            set(row) == {"level", "response", "zero_response"}
            and set(row["level"]) == set(b.ARMS)
            and set(row["response"]) == set(b.ARMS[1:]),
            "B12 soil metric roster",
        )
        result[key] = {k: mean(v.values()) for k, v in row.items()}
    return result


def references(folder, digest, roster):
    old_scores, old_digest = b9.read_reference(folder.parent.parent / "report", digest, roster)
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["archive"] == digest
        and r["protocol"] == b9.e.roll.PROTOCOL
        and r["reference"] == old_digest
        and r["source"] == scripts(tuple(r["source"]))
        and r["gate"]["teacher_replay"],
        "B9 reference provenance",
    )
    file = folder / "BRIDGE_SOIL_ROLL_EVAL_SITES.tsv"
    b8.audit.checked(file, r["files"]["sites"]["sha"])
    scores = {k: v for k, v in old_scores.items() if k[0] == "old"}
    paired = {}
    with file.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["mode"] == "paired" and row["condition"] in c.CONDITIONS:
                key = (row["mode"], int(row["seed"]), row["condition"], row["window"], row["site"])
                require(key not in paired, "B9 duplicate primary")
                paired[key] = {k: float(row[k]) for k in ("level", "response", "zero_response")}
    require(
        set(paired)
        == {
            ("paired", seed, condition, window, site)
            for seed in b.SEEDS
            for condition in c.CONDITIONS
            for window in c.WINDOWS
            for site in roster
        },
        "B9 paired coverage",
    )
    return {**scores, **paired}, seal["run"], old_digest


def comparisons(supply, soil, expected=58, minimum=30):
    rows = []
    for variable, primary in (("h", supply), ("soil_end", soil)):
        for seed in b.SEEDS:
            for window in c.WINDOWS:
                for condition in c.CONDITIONS:
                    refs = list(CONTRASTS)
                    if variable == "h":
                        refs.extend((mode, "paired") for mode in c.MODES)
                        if condition == "free":
                            refs.extend((mode, "old") for mode in c.MODES)
                    for m, r in refs:
                        for metric in ("level", "response"):
                            rows.append(
                                dict(
                                    variable=variable,
                                    **b8.pair(
                                        primary, m, seed, condition, r, condition, window, metric, expected, minimum
                                    ),
                                )
                            )
                    for mode in c.MODES:
                        rows.append(
                            dict(
                                variable=variable,
                                **b8.pair(
                                    primary,
                                    mode,
                                    seed,
                                    condition,
                                    "zero_response",
                                    "none",
                                    window,
                                    "response",
                                    expected,
                                    minimum,
                                ),
                            )
                        )
                        if condition == "free":
                            for metric in ("level", "response"):
                                rows.append(
                                    dict(
                                        variable=variable,
                                        **b8.pair(
                                            primary, mode, seed, "free", mode, "day", window, metric, expected, minimum
                                        ),
                                    )
                                )
    return rows


def decisions(rows, budget, expected=58):
    def select(variable, mode, reference):
        metrics = ("response",) if reference == "zero_response" else ("level", "response")
        chosen = [
            r
            for r in rows
            if (r["variable"], r["mode"], r["reference"], r["condition"], r["window"])
            == (variable, mode, reference, "free", "late")
        ]
        require(
            len(chosen) == len(metrics) * 2
            and {(r["seed"], r["metric"]) for r in chosen} == {(s, m) for s in b.SEEDS for m in metrics},
            "B12 registered comparison rows",
        )
        return chosen

    refs = (*CONTRASTS, *((m, r) for m in c.MODES for r in ("paired", "old")))
    gains = {f"{m}_vs_{r}": all(v["passed"] for v in select("h", m, r)) for m, r in refs}
    storage = {
        f"{m}_vs_{r}": all(v["common"] == expected and v["delta"] < 0 for v in select("soil_end", m, r))
        for m, r in CONTRASTS
    }
    zero = {m: all(v["passed"] for v in select("h", m, "zero_response")) for m in c.MODES}
    return dict(
        supply_stable=gains,
        soil_mean_improvement=storage,
        better_zero=zero,
        closed_budget=budget,
        carbon_feedback=all(budget.values())
        and storage["closed_vs_open"]
        and gains["closed_vs_open"]
        and gains["closed_vs_old"],
    )


def closed_budget_gate(attempts, budget_rows, expected=58):
    gate = {}
    for condition in c.CONDITIONS:
        selected = [a for a in attempts if a["mode"] == "closed" and a["condition"] == condition]
        values = [
            v for v in budget_rows if v["mode"] == "closed" and v["condition"] == condition and v["window"] == "full"
        ]
        planned = expected * len(b.ARMS) * len(b.SEEDS)
        require(len(selected) == planned, "B12 closed attempt denominator")
        gate[condition] = (
            len(values) == planned
            and all(a["status"] == "ok" for a in selected)
            and all(v["residual_max"] <= c.BUDGET_ATOL for v in values)
        )
    return gate


def read_jobs(args, physical, digest, water_digest):
    from . import bridge_budget_fit as fit

    jobs, tickets, attempts = {}, {}, []
    for mode in c.MODES:
        for seed in b.SEEDS:
            folder = args.input / mode / str(seed)
            r, receipt = c.sealed(folder)
            meta, fit_digest = fit.verified(args.root, mode, seed)
            require(
                (r["mode"], r["seed"]) == (mode, seed)
                and not r["pilot"]
                and r["archive"] == meta["archive"] == digest
                and r["water"] == meta["water"] == water_digest
                and r["scale"] == meta["scale"]
                and r["sites"] == physical["sites"]
                and r["runtime"] == physical["runtime"]
                and r["checkpoint"] == dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
                "B12 evaluation ancestry",
            )
            jobs[mode, seed] = (folder, r, receipt, fit.scale_of(meta))
            successes = failures = 0
            for site in physical["sites"]:
                source = physical["receipts"][site]
                ticket = read_json(folder / site / "site.json", r["receipts"][site])
                require(
                    ticket["site"] == site
                    and ticket["case"] == source["case"]
                    and ticket["teacher"] == source["report"]
                    and ticket["reference"] == source["reference"]
                    and tuple(ticket["conditions"]) == c.CONDITIONS,
                    "B12 site identity",
                )
                tickets[mode, seed, site] = ticket
                for condition, arms in ticket["conditions"].items():
                    require(tuple(arms) == b.ARMS, "B12 arm roster")
                    for arm, item in arms.items():
                        require(
                            item["status"] in ("ok", "failed") and (item["status"] == "ok" or item.get("reason")),
                            "B12 attempt status",
                        )
                        successes += item["status"] == "ok"
                        failures += item["status"] == "failed"
                        attempts.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                condition=condition,
                                site=site,
                                arm=arm,
                                status=item["status"],
                                reason=item.get("reason"),
                                cpu_s=item.get("cpu_s"),
                                wall_s=item.get("wall_s"),
                            )
                        )
            require((successes, failures) == (r["successes"], r["failures"]), "B12 attempt count")
    require(len(attempts) == 58 * 5 * len(c.CONDITIONS) * len(c.MODES) * len(b.SEEDS), "B12 planned attempts")
    return jobs, tickets, attempts


def site_rows(site, payload, values, rain, width, dz, jobs, tickets):
    light = e.next_light(payload["swdown"])
    tables = {name: [] for name in TABLES}
    controls, diagnostics, budget_rows, ranges = [], [], [], []
    target = {a: e.site_target(payload, i) for i, a in enumerate(b.ARMS)}
    for arm in b.ARMS:
        controls.extend(teacher_diagnostics(dict(mode="teacher", site=site, arm=arm), target[arm], dz))
    for (mode, seed), (folder, _, _, scale) in jobs.items():
        np.testing.assert_array_equal(width, np.asarray(scale.thickness))
        ticket = tickets[mode, seed, site]["conditions"]
        for condition in c.CONDITIONS:
            base = physical_base = predicted_base = None
            for i, arm in enumerate(b.ARMS):
                attempt = ticket[condition][arm]
                if attempt["status"] != "ok":
                    continue
                key = dict(mode=mode, seed=seed, condition=condition, site=site, arm=arm)
                fields = balance.fields_of(values[i])
                initial, _, _, teacher = c.inputs_for(payload, fields, i)
                t = target[arm]
                raw = checked_packet(folder / site, attempt["raw"], t)
                controls.extend(
                    verify_readback(
                        key, raw, initial, teacher, payload, payload["plant"][i], rain, scale, attempt["checks"]
                    )
                )
                level, layers = e.level_rows(key, t, raw, light)
                tables["levels"].extend(level)
                tables["layers"].extend(dict(metric="level", **row) for row in layers)
                physical, predicted = daily_fields(raw, fields, width)
                tables["levels"].extend(daily_levels(key, physical, predicted))
                diagnostics.extend(diagnostic_rows(key, raw, t, dz, light))
                ledger, range_rows = balance_rows(key, raw, rain, width, fields, t.mc)
                budget_rows.extend(ledger)
                ranges.extend(range_rows)
                if arm == "base":
                    base, physical_base, predicted_base = raw, physical, predicted
                elif base is not None:
                    changes = e.change_rows(
                        dict(variable="h", **key), t.h, raw["h"], target["base"].h, base["h"], light
                    )
                    tables["responses"].extend(changes)
                    changes, layer_changes = daily_changes(
                        key, physical, predicted, physical_base, predicted_base, t, raw, target["base"], base
                    )
                    tables["responses"].extend(changes)
                    tables["layers"].extend(layer_changes)
    return tables, controls, diagnostics, budget_rows, ranges


def summaries_with_extremes(rows, dimensions, measures, minimum=(), maximum=(), counts=()):
    result = b8.group_rows(rows, dimensions, measures)
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[d] for d in dimensions)
        grouped[(*key, row["arm"])].append(row)
        grouped[(*key, "all")].append(row)
    for out in result:
        part = grouped[tuple(out[k] for k in (*dimensions, "arm"))]
        out.update({k: min(v[k] for v in part) for k in minimum})
        out.update({k: max(v[k] for v in part) for k in maximum})
        out.update({k: sum(v[k] for v in part) for k in counts})
    return result


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    source_files = tuple(
        dict.fromkeys(
            (
                *c.source_files(),
                *consistency.SOURCES,
                "bridge_soil_report",
                "bridge_soil_roll_report",
                "bridge_conductance_report",
                "bridge_budget_report",
            )
        )
    )
    code = scripts(source_files)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B12 report runtime")
    require(args.output.resolve().is_relative_to((args.root / b.BASE).resolve()), "B12 report directory")
    physical, digest = c.archive.sealed(args.archive)
    mapped = c.archive.arrays(args.archive, physical)
    for value in mapped.values():
        c.archive.close_mapping(value)
    water, water_digest, water_arrays = balance.readback(args.water)
    streams = {}
    try:
        require(
            water_digest == b.WATER
            and water["b8"]["run"] == digest
            and all(water[k] == physical[k] for k in ("runtime", "sites", "arms"))
            and physical["runtime"] == ident,
            "B12 report teacher",
        )
        refs, ref_digest, old_digest = references(args.reference, digest, physical["sites"])
        jobs, tickets, attempts = read_jobs(args, physical, digest, water_digest)
        complete = b8.complete_sites(attempts)
        common = {s: set.intersection(*(v for k, v in complete.items() if k[1] == s)) for s in b.SEEDS}
        coverage = [
            dict(mode=m, seed=s, condition=k, planned=58, complete=len(v), common=len(common[s]))
            for (m, s, k), v in complete.items()
        ]
        stamps = {p: p.stat().st_mtime_ns for folder in (args.archive, args.water) for p in folder.glob("*.npy")}
        args.output.mkdir(parents=True, exist_ok=False)
        streams = {
            name: streaming.Stream(args.output, raw_name, columns) for name, (columns, _, _, raw_name) in TABLES.items()
        }
        summaries = {
            name: streaming.StationSummary(dimensions, measures)
            for name, (_, dimensions, measures, _) in TABLES.items()
        }
        supply, soil = {}, {}
        controls, diagnostics, budget_rows, ranges = [], [], [], []
        for i, site in enumerate(physical["sites"]):
            payload = e.read_site(args.archive, physical, i)
            rain, values, width, dz = c.checked_source(payload, physical, water, site, i, water_arrays)
            tables, checks, diag, ledger, range_rows = site_rows(site, payload, values, rain, width, dz, jobs, tickets)
            controls.extend(checks)
            diagnostics.extend(diag)
            budget_rows.extend(ledger)
            ranges.extend(range_rows)
            supply.update(b8.station_primary(tables["levels"], tables["responses"], complete))
            soil.update(soil_primary(tables["levels"], tables["responses"], complete))
            for name, rows in tables.items():
                streams[name].add(rows)
                selected = [r for r in rows if site in complete[r["mode"], r["seed"], r["condition"]]]
                summaries[name].add(selected, "complete")
                summaries[name].add([r for r in selected if site in common[r["seed"]]], "common")
            del payload, tables
            if i % 10 == 9 or i == 57:
                print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    finally:
        for value in water_arrays.values():
            c.archive.close_mapping(value)
        files = {TABLES[name][3]: stream.close() for name, stream in streams.items()}
    for (_, seed, _, window, site), row in supply.items():
        expected_zero = refs["paired", seed, "free", window, site]["zero_response"]
        np.testing.assert_allclose(row["zero_response"], expected_zero, atol=1e-13, rtol=1e-11)
    pairs = comparisons({**refs, **supply}, soil)
    gate = decisions(pairs, closed_budget_gate(attempts, budget_rows))
    sites = [
        dict(variable=variable, **dict(zip(("mode", "seed", "condition", "window", "site"), k, strict=True)), **v)
        for variable, primary in (("h", supply), ("soil_end", soil))
        for k, v in primary.items()
    ]
    budget_measures = (
        tuple(k for k in budget_rows[0] if k not in (*KEY, "window", "count") and not k.endswith(("_max", "_over")))
        if budget_rows
        else ()
    )
    budget_max = tuple(k for k in budget_rows[0] if k.endswith("_max")) if budget_rows else ()
    budget_counts = ("residual_over", "imbalance_over")
    diag_measures = (
        tuple(k for k in diagnostics[0] if k not in (*KEY, "window", "count", "light_days")) if diagnostics else ()
    )
    extras = {"budget": [], "ranges": [], "diagnostics": []}
    for scope in ("complete", "common"):

        def accept(row):
            return row["site"] in (
                complete[row["mode"], row["seed"], row["condition"]] if scope == "complete" else common[row["seed"]]
            )

        for name, rows, dimensions, measures, minimum, maximum, counts in (
            ("budget", budget_rows, COMMON, budget_measures, (), budget_max, budget_counts),
            (
                "ranges",
                ranges,
                (*COMMON, "variable"),
                ("raw_mean", "final_mean", "teacher_mean", "shift_mae"),
                ("raw_min", "final_min", "teacher_min"),
                ("raw_max", "final_max", "teacher_max", "shift_max"),
                (
                    "raw_negative",
                    "final_negative",
                    "teacher_negative",
                    "raw_zero",
                    "final_zero",
                    "teacher_zero",
                    "raw_below_teacher_min",
                    "raw_above_teacher_max",
                    "final_below_teacher_min",
                    "final_above_teacher_max",
                ),
            ),
            ("diagnostics", diagnostics, COMMON, diag_measures, (), (), ("light_days",)),
        ):
            extras[name].extend(
                dict(scope=scope, **r)
                for r in summaries_with_extremes(
                    [row for row in rows if accept(row)], dimensions, measures, minimum, maximum, counts
                )
            )
    table_rows = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        sites=sites,
        pairs=pairs,
        **extras,
        **{name: summary.rows() for name, summary in summaries.items()},
    )
    files.update(
        {
            k: b8.audit.save(args.output / ("BRIDGE_BUDGET_EVAL_" + k.upper() + ".tsv"), rows)
            for k, rows in table_rows.items()
            if rows
        }
    )
    files.update(
        {
            k: b8.audit.save(args.output / (k + ".tsv"), rows)
            for k, rows in (
                ("budget_entries", budget_rows),
                ("range_entries", ranges),
                ("diagnostic_entries", diagnostics),
            )
            if rows
        }
    )
    require(
        scripts(source_files) == code
        and sha(args.archive / "run.json") == digest
        and sha(args.water / "run.json") == water_digest
        and sha(args.reference / "run.json") == ref_digest
        and sha(args.reference.parent.parent / "report" / "run.json") == old_digest
        and all(file.stat().st_mtime_ns == value for file, value in stamps.items())
        and all(sha(folder / "run.json") == receipt for folder, _, receipt, _ in jobs.values()),
        "B12 report inputs changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=b.PROTOCOL,
        archive=digest,
        water=water_digest,
        reference=ref_digest,
        old_reference=old_digest,
        files=files,
        gate=gate,
        jobs={
            f"{m}/{s}": dict(
                report=receipt,
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
                peak_private_mib=r["peak_private_mib"],
            )
            for (m, s), (_, r, receipt, _) in jobs.items()
        },
        common={str(s): sorted(v) for s, v in common.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(gate, result["cpu_s"], result["peak_private_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
