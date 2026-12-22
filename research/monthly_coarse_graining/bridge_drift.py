"""B19a: read frozen B14b archives and decompose early daily soil-storage errors."""

import argparse
import csv
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time
from typing import NamedTuple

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
    for name in ("root", "output", "cache"):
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

from . import bridge_flux_eval as c
from . import bridge_flux_report as original
from . import bridge_water_balance as water
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e, b8 = c.e, original.b8
require = c.require
BASE = c.b.BASE.parent / "drift"
REPORT = "0fb8020d8d76a31ab6fe2526c6f5a68abba47d88240912a9e154f4716d2c4929"
ATOL = 1e-8
YEAR = 365
DAYS = 6 * YEAR
ENDS = (1, 2, 3, 7, 14, 30, 90, 180, 365)
WINDOWS = {
    **{f"d{a + 1}_{z}" if z > a + 1 else f"d{z}": slice(a, z) for a, z in zip((0, *ENDS[:-1]), ENDS, strict=True)},
    **{f"year{i + 1}": slice(i * YEAR, (i + 1) * YEAR) for i in range(1, 6)},
    "early": slice(0, 4 * YEAR),
    "late": slice(4 * YEAR, DAYS),
}
PREFIXES = {**{f"d{z}": slice(0, z) for z in ENDS}, "late": slice(4 * YEAR, DAYS)}
KEY = ("mode", "seed", "condition", "site", "arm")
GROUP = KEY[:3]
LEVEL_FIELDS = (
    "h_mae",
    "h_bias",
    "root_miss_rate",
    "root_miss_days",
    "root_missing_layers",
    "root_extra_layers",
    "soil_mae",
    "soil_bias",
    "entry_soil_mae",
    "entry_soil_bias",
    "q_mae",
    "q_bias",
    "u_mae",
    "u_bias",
    "net_mae",
    "net_bias",
    "q_error_sum",
    "u_error_sum",
    "local_net_error_sum",
)
RESPONSE_FIELDS = (
    "h_response_mae",
    "h_response_bias",
    "h_zero_response",
    "soil_response_mae",
    "soil_response_bias",
    "soil_zero_response",
)
WINDOW_FIELDS = (*LEVEL_FIELDS, *RESPONSE_FIELDS)
ROOT_FIELDS = ("root_miss_rate", "wrong_days", "observed", "first_wrong_day")
LEDGER_FIELDS = (
    "start_error",
    "end_error",
    "error_change",
    "q_contribution",
    "uptake_contribution",
    "net_contribution",
    "ledger_residual",
    "q_absolute_daily_sum",
    "uptake_absolute_daily_sum",
    "net_absolute_daily_sum",
    "between_cancellation",
    "q_time_cancellation",
    "uptake_time_cancellation",
    "net_time_cancellation",
    "same_sign",
    "opposite_sign",
    "one_zero",
    "both_zero",
)
AUDIT_FIELDS = (
    "daily_layer_max_abs",
    "daily_column_max_abs",
    "saved_q_sum_max_abs",
    "saved_u_sum_max_abs",
    "source_q_sum_max_abs",
    "source_u_sum_max_abs",
    "source_q_bound",
)
B8_FIELDS = ("swdown", "initial_mc", "initial_h", "reset", "plant", "h", "mc", "roots")


class Teacher(NamedTuple):
    h: np.ndarray
    mc: np.ndarray
    roots: np.ndarray
    entry_mc: np.ndarray
    entry_h: np.ndarray
    entry_roots: np.ndarray
    q: np.ndarray
    u: np.ndarray


class Prediction(NamedTuple):
    h: np.ndarray
    mc: np.ndarray
    roots: np.ndarray
    entry_mc: np.ndarray
    entry_h: np.ndarray
    entry_roots: np.ndarray
    q: np.ndarray
    u: np.ndarray


class Errors(NamedTuple):
    h: np.ndarray
    soil: np.ndarray
    entry: np.ndarray
    q: np.ndarray
    u: np.ndarray
    net: np.ndarray
    root_miss: np.ndarray
    root_missing: np.ndarray
    root_extra: np.ndarray


def prior(initial, daily):
    return np.concatenate((np.asarray(initial)[None], daily[:-1]), axis=0)


def check_float(value, shape, name):
    require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(), ("B19a numeric", name))
    return value


def load_subset(folder, ticket, filename, shapes):
    path = folder / filename
    require(
        ticket["file"] == path.name and path.stat().st_size == ticket["bytes"] and sha(path) == ticket["sha"],
        ("B19a archived packet", filename),
    )
    with np.load(path, allow_pickle=False) as data:
        require(set(shapes) <= set(data.files), ("B19a packet fields", filename))
        return {name: check_float(data[name], shape, name) for name, shape in shapes.items()}


def teacher_inputs(h, mc, roots, initial_mc, initial_h, reset, u_steps, width):
    n = len(h)
    for name, value, shape in (
        ("h", h, (n, 48)),
        ("mc", mc, (n, 11)),
        ("roots", roots, (n, 11)),
        ("initial_mc", initial_mc, (11,)),
        ("reset", reset, (11,)),
        ("u", u_steps, (n, 48, 11)),
    ):
        check_float(value, shape, name)
    require(np.ndim(initial_h) == 0 and np.isfinite(initial_h), "B19a source initial supply")
    np.testing.assert_array_equal(u_steps[..., 0], 0.0)
    entry_mc, entry_h, entry_roots = prior(initial_mc, mc), prior(initial_h, h[:, -1]), prior(reset, roots)
    u = u_steps.sum(axis=1)
    # Effective non-root Q telescopes over the 48 physical steps. The B8
    # endpoints are the reference used by the original day-conditioned score.
    q = mc * width - entry_mc * width + u
    return Teacher(h, mc, roots, entry_mc, entry_h, entry_roots, q, u)


def read_prediction(folder, attempt, condition, arm, n):
    water_shapes = dict(h=(n, 48), mc=(n, 11), roots=(n, 11), entry_mc=(n, 11), entry_roots=(n, 11), entry_h=(n,))
    flux_shapes = dict(
        daily_q_actual=(n, 11),
        daily_u=(n, 11),
        q_actual=(3, 11, len(c.STAT_FIELDS)),
        u=(3, 11, len(c.STAT_FIELDS)),
        n_actual=(3, 1, len(c.STAT_FIELDS)),
        u_total=(3, 1, len(c.STAT_FIELDS)),
    )
    stem = condition + "-" + arm
    w = load_subset(folder, attempt["raw"], stem + ".npz", water_shapes)
    f = load_subset(folder, attempt["flux_raw"], stem + "-flux.npz", flux_shapes)
    p = Prediction(
        w["h"], w["mc"], w["roots"], w["entry_mc"], w["entry_h"], w["entry_roots"], f["daily_q_actual"], f["daily_u"]
    )
    return p, f


def max_error(a, b, tolerance=ATOL):
    maximum = float(np.max(abs(a - b), initial=0.0))
    require(maximum <= tolerance, ("B19a water readback", maximum, tolerance))
    return maximum


def budget_errors(t, p, width, condition, annual, reset):
    require(condition in c.CONDITIONS and annual.shape == (len(t.h),), "B19a condition or source clock")
    if condition == "day":
        expected = t.entry_mc, t.entry_h, t.entry_roots
    else:
        expected = prior(t.entry_mc[0], p.mc), prior(t.entry_h[0], p.h[:, -1]), prior(t.entry_roots[0], p.roots)
    for actual, reference in zip((p.entry_mc, p.entry_h, p.entry_roots), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    for roots in (t.roots, p.roots):
        require((roots >= 0).all(), "B19a root weights")
        np.testing.assert_array_equal(roots[:, 0], 0.0)
        np.testing.assert_allclose(roots.sum(-1), 1.0, atol=1e-10, rtol=0)
        np.testing.assert_array_equal((roots[annual] > 0) & ~(reset > 0), False)
    np.testing.assert_array_equal(p.u[:, 0], 0.0)
    layer_max = max_error(p.q, (p.mc - p.entry_mc) * width + p.u)
    storage = p.mc @ width - t.mc @ width
    entry = p.entry_mc @ width - t.entry_mc @ width
    q, u = (p.q - t.q).sum(-1), (p.u - t.u).sum(-1)
    net = q - u
    column_max = max_error(storage - entry, net)
    missing = (t.roots > 0) & (p.roots == 0)
    extra = (t.roots == 0) & (p.roots > 0)
    return Errors(
        p.h - t.h, storage, entry, q, u, net, (missing | extra).any(-1), missing.sum(-1), extra.sum(-1)
    ), dict(daily_layer_max_abs=layer_max, daily_column_max_abs=column_max)


def compare_saved_sums(t, p, flux_packet, width, terminal_bound):
    """B14b inherited full source verification; check daily reductions against its original window totals."""
    q_bound = ATOL + 2 * float(width.sum()) * terminal_bound
    checks = dict(
        saved_q_sum_max_abs=0.0,
        saved_u_sum_max_abs=0.0,
        source_q_sum_max_abs=0.0,
        source_u_sum_max_abs=0.0,
        source_q_bound=q_bound,
    )
    ix = c.STAT_FIELDS.index
    for w, cut in enumerate(c.WINDOWS.values()):
        for name, a, v, kind in (
            ("q_actual", t.q, p.q, "q"),
            ("n_actual", t.q.sum(-1, keepdims=True), p.q.sum(-1, keepdims=True), "q"),
            ("u", t.u, p.u, "u"),
            ("u_total", t.u.sum(-1, keepdims=True), p.u.sum(-1, keepdims=True), "u"),
        ):
            stats = flux_packet[name][w]
            key = f"source_{kind}_sum_max_abs"
            checks[key] = max(
                checks[key], max_error(a[cut].sum(0), stats[:, ix("physical_sum")], q_bound if kind == "q" else ATOL)
            )
            key = f"saved_{kind}_sum_max_abs"
            checks[key] = max(checks[key], max_error(v[cut].sum(0), stats[:, ix("predicted_sum")]))
    return checks


def masked_mean(value, mask):
    return float(value[mask].mean()) if mask.any() else None


def window_rows(key, t, p, errors, light, width, base_t=None, base_p=None, windows=WINDOWS):
    rows = []
    if base_t is not None:
        truth_h, modeled_h = t.h - base_t.h, p.h - base_p.h
        truth_s, modeled_s = (t.mc - base_t.mc) @ width, (p.mc - base_p.mc) @ width
    for window, cut in windows.items():
        use = light[cut]
        h = errors.h[cut]
        row = dict(
            **key,
            window=window,
            start=cut.start + 1,
            end=cut.stop,
            days=len(h),
            light_steps=int(use.sum()),
            h_mae=masked_mean(abs(h), use),
            h_bias=masked_mean(h, use),
            root_miss_rate=float(errors.root_miss[cut].mean()),
            root_miss_days=int(errors.root_miss[cut].sum()),
            root_missing_layers=float(errors.root_missing[cut].mean()),
            root_extra_layers=float(errors.root_extra[cut].mean()),
        )
        for name, values in (
            ("soil", errors.soil),
            ("entry_soil", errors.entry),
            ("q", errors.q),
            ("u", errors.u),
            ("net", errors.net),
        ):
            v = values[cut]
            row.update({name + "_mae": float(abs(v).mean()), name + "_bias": float(v.mean())})
        row.update(
            q_error_sum=float(errors.q[cut].sum()),
            u_error_sum=float(errors.u[cut].sum()),
            local_net_error_sum=float(errors.net[cut].sum()),
        )
        row.update({field: None for field in RESPONSE_FIELDS})
        if base_t is not None:
            h_change = modeled_h[cut] - truth_h[cut]
            s_change = modeled_s[cut] - truth_s[cut]
            row.update(
                h_response_mae=masked_mean(abs(h_change), use),
                h_response_bias=masked_mean(h_change, use),
                h_zero_response=masked_mean(abs(truth_h[cut]), use),
                soil_response_mae=float(abs(s_change).mean()),
                soil_response_bias=float(s_change.mean()),
                soil_zero_response=float(abs(truth_s[cut]).mean()),
            )
        rows.append(row)
    return rows


def first_roots(key, error, year=YEAR):
    require(len(error) % year == 0, "B19a complete source years")
    rows = []
    for i, flags in enumerate(error.reshape(-1, year)):
        days = np.flatnonzero(flags)
        first = int(days[0] + 1) if len(days) else None
        rows.append(
            dict(
                **key,
                year=i + 1,
                days=year,
                wrong_days=len(days),
                root_miss_rate=float(flags.mean()),
                observed=int(first is not None),
                first_wrong_day=first,
                first_global_day=i * year + first if first is not None else None,
            )
        )
    return rows


def cancellation(net, absolute):
    return float(np.clip(1 - abs(net) / absolute, 0, 1)) if absolute else None


def ledger_rows(key, error, prefixes=PREFIXES):
    """Cumulative storage-error contributions are valid only for continuous free trajectories."""
    require(key["condition"] == "free", "B19a cumulative ledger needs continuous carrying")
    rows = []
    for checkpoint, cut in prefixes.items():
        q, uptake, net = error.q[cut], -error.u[cut], error.net[cut]
        q_sum, uptake_sum, net_sum = float(q.sum()), float(uptake.sum()), float(net.sum())
        start, end = float(error.entry[cut.start]), float(error.soil[cut.stop - 1])
        residual = end - start - q_sum - uptake_sum
        max_error(np.asarray(end - start), np.asarray(q_sum + uptake_sum))
        max_error(np.asarray(net_sum), np.asarray(q_sum + uptake_sum))
        q_abs, uptake_abs, net_abs = float(abs(q).sum()), float(abs(uptake).sum()), float(abs(net).sum())
        same = q_sum != 0 and uptake_sum != 0 and np.sign(q_sum) == np.sign(uptake_sum)
        opposite = q_sum != 0 and uptake_sum != 0 and np.sign(q_sum) != np.sign(uptake_sum)
        one_zero, both_zero = (q_sum == 0) != (uptake_sum == 0), q_sum == 0 and uptake_sum == 0
        rows.append(
            dict(
                **key,
                checkpoint=checkpoint,
                start=cut.start + 1,
                end=cut.stop,
                days=len(q),
                start_error=start,
                end_error=end,
                error_change=end - start,
                q_contribution=q_sum,
                uptake_contribution=uptake_sum,
                net_contribution=q_sum + uptake_sum,
                ledger_residual=float(abs(residual)),
                q_absolute_daily_sum=q_abs,
                uptake_absolute_daily_sum=uptake_abs,
                net_absolute_daily_sum=net_abs,
                between_cancellation=cancellation(q_sum + uptake_sum, abs(q_sum) + abs(uptake_sum)),
                q_time_cancellation=cancellation(q_sum, q_abs),
                uptake_time_cancellation=cancellation(uptake_sum, uptake_abs),
                net_time_cancellation=cancellation(net_sum, net_abs),
                same_sign=int(same),
                opposite_sign=int(opposite),
                one_zero=int(one_zero),
                both_zero=int(both_zero),
            )
        )
    return rows


def site_measures(key, rows, dimension, roster, fields, conditional=(), response=()):
    result = []
    for name in roster:
        records = [r for r in rows if r[dimension] == name]
        arms = {r["arm"] for r in records}
        require(len(arms) == len(records) and arms <= set(c.b.ARMS), "B19a unique within-site arms")
        complete = arms == set(c.b.ARMS)
        row = dict(**key, **{dimension: name}, complete=complete, arms=len(arms))
        for field in fields:
            eligible = [r for r in records if field not in response or r["arm"] != "base"]
            values = [r[field] for r in eligible if r[field] is not None]
            expected = len(c.b.ARMS) - (field in response)
            row[field] = (
                mean(values) if complete and values and (field in conditional or len(values) == expected) else None
            )
            row[field + "_arms"] = len(values)
        result.append(row)
    return result


def summaries(rows, dimension, fields, common, planned):
    grouped = defaultdict(list)
    for row in rows:
        group = (*[row[k] for k in GROUP], row[dimension])
        grouped[group].append(row)
    output = []
    for (mode, seed, condition, name), records in grouped.items():
        require(len(records) == planned, "B19a planned station rows")
        complete = [r for r in records if r["complete"]]
        for scope in ("complete", "common"):
            selected = complete if scope == "complete" else [r for r in complete if r["site"] in common[seed]]
            row = dict(
                mode=mode,
                seed=seed,
                condition=condition,
                **{dimension: name},
                scope=scope,
                planned=planned,
                complete=len(complete),
                sites=len(selected),
            )
            for field in fields:
                defined = [r for r in selected if r[field] is not None]
                row.update(
                    {
                        field: mean(r[field] for r in defined) if defined else None,
                        field + "_sites": len(defined),
                        field + "_arms": sum(r[field + "_arms"] for r in defined),
                    }
                )
            output.append(row)
    return output


def pair_rows(rows, expected):
    fields = (
        "h_mae",
        "h_response_mae",
        "root_miss_rate",
        "soil_mae",
        "soil_bias",
        "soil_response_mae",
        "q_mae",
        "u_mae",
        "net_mae",
    )
    source = defaultdict(dict)
    for row in rows:
        source[row["mode"], row["seed"], row["condition"], row["window"]][row["site"]] = row
    result = []
    for seed, window in product(c.SEEDS, WINDOWS):
        comparisons = [((m, "free"), (m, "day")) for m in c.MODES] + [
            (("coupled", k), ("aux", k)) for k in c.CONDITIONS
        ]
        for (m, k), (ref, ref_k) in comparisons:
            a, z = source[m, seed, k, window], source[ref, seed, ref_k, window]
            for field in fields:
                keep = [
                    site
                    for site in sorted(a.keys() & z.keys())
                    if a[site][field] is not None and z[site][field] is not None
                ]
                x, y = ([v[s][field] for s in keep] for v in (a, z))
                delta = [v - q for v, q in zip(x, y, strict=True)]
                result.append(
                    dict(
                        mode=m,
                        seed=seed,
                        condition=k,
                        reference=ref,
                        ref_condition=ref_k,
                        window=window,
                        metric=field,
                        planned=expected,
                        common=len(keep),
                        estimate=mean(x) if keep else None,
                        baseline=mean(y) if keep else None,
                        delta=mean(delta) if keep else None,
                        lower=sum(v < 0 for v in delta),
                        higher=sum(v > 0 for v in delta),
                        equal=sum(v == 0 for v in delta),
                    )
                )
    return result


def official_scores(root, report):
    folder = root / c.b.BASE / "report"
    file = folder / "BRIDGE_FLUX_EVAL_SITES.tsv"
    proof = report["files"]["sites"]
    require(sha(file) == proof["sha"], "B19a original B14b site score table")
    rows = {}
    with file.open(encoding="utf8", newline="") as stream:
        raw = list(csv.DictReader(stream, delimiter="\t"))
    require(len(raw) == proof["count"], "B19a original site table count")
    for row in raw:
        if row["variable"] in ("h", "soil_end") and row["window"] in ("early", "late"):
            key = (row["mode"], int(row["seed"]), row["condition"], row["site"], row["window"], row["variable"])
            require(key not in rows, "B19a original site score unique")
            rows[key] = {k: float(row[k]) for k in ("level", "response", "zero_response")}
    return rows


def official_checks(site_rows, official):
    mappings = {
        "h": ("h_mae", "h_response_mae", "h_zero_response"),
        "soil_end": ("soil_mae", "soil_response_mae", "soil_zero_response"),
    }
    checked = []
    for row in site_rows:
        if row["window"] not in ("early", "late"):
            continue
        for variable, fields in mappings.items():
            key = (*[row[k] for k in GROUP], row["site"], row["window"], variable)
            values = [row[k] for k in fields]
            if any(v is None for v in values):
                require(key not in official, "B19a missing official complete site")
                continue
            require(key in official, "B19a new complete site absent from original table")
            expected = [official[key][name] for name in ("level", "response", "zero_response")]
            np.testing.assert_allclose(values, expected, rtol=1e-11, atol=1e-10)
            checked.append(
                dict(
                    **{k: row[k] for k in (*GROUP, "site", "window")},
                    variable=variable,
                    **{
                        f"{name}_{label}": float(v)
                        for name, a, z in zip(("level", "response", "zero_response"), values, expected, strict=True)
                        for label, v in (("actual", a), ("official", z), ("abs_difference", abs(a - z)))
                    },
                )
            )
    require(len(checked) == len(official), "B19a original early/late score denominator")
    return checked


def source_files():
    return tuple(dict.fromkeys((*original.source_files(), "bridge_water_balance", "bridge_drift")))


def read_jobs(root, physical, digest, node_digest, flux_digest, label_digest):
    """Inherit the already checked B14b evaluations, with no fit restoration or forward call."""
    folder = root / c.b.BASE / "report"
    require(read_json(folder / "complete.json") == dict(run=REPORT), "B19a registered B14b report")
    report = read_json(folder / "run.json", REPORT)
    require(
        report["protocol"] == c.b.PROTOCOL
        and report["source"] == scripts(tuple(report["source"]))
        and report["archive"] == digest
        and report["nodes"] == node_digest
        and report["flux"] == flux_digest
        and report["labels"] == label_digest
        and report["runtime"] == physical["runtime"],
        "B19a inherited B14b ancestry",
    )
    jobs = {}
    for mode, seed in product(c.MODES, c.SEEDS):
        path = root / c.b.BASE / "eval" / mode / str(seed)
        r, key = c.sealed(path)
        require(
            report["jobs"][f"{mode}/{seed}"]["report"] == key
            and (r["mode"], r["seed"]) == (mode, seed)
            and not r["pilot"]
            and r["archive"] == digest
            and r["nodes"] == node_digest
            and r["flux"] == flux_digest
            and r["labels"] == label_digest
            and r["sites"] == physical["sites"]
            and r["runtime"] == physical["runtime"],
            "B19a sealed evaluation provenance",
        )
        jobs[mode, seed] = path, r, key
    require(set(report["jobs"]) == {f"{m}/{s}" for m, s in jobs}, "B19a complete original group roster")
    dz = np.asarray(next(iter(jobs.values()))[1]["dz"], dtype=np.float64)
    for _, record, _ in jobs.values():
        np.testing.assert_array_equal(record["dz"], dz)
    return jobs, report, c.thickness(dz)


def site_ticket(folder, r, site, physical):
    ticket = read_json(folder / site / "site.json", r["receipts"][site])
    source = physical["receipts"][site]
    require(
        ticket["site"] == site
        and ticket["case"] == source["case"]
        and ticket["teacher"] == source["report"]
        and ticket["reference"] == source["reference"]
        and tuple(ticket["conditions"]) == c.CONDITIONS,
        "B19a archived site citation",
    )
    for arms in ticket["conditions"].values():
        require(tuple(arms) == c.b.ARMS, "B19a exact attempt arms")
    return ticket


def site_inputs(soil, labels, i, width):
    light = e.next_light(soil["swdown"][i])
    reset = np.asarray(soil["reset"][i])
    annual = np.arange(DAYS) % YEAR == 0
    teachers = {}
    for j, arm in enumerate(c.b.ARMS):
        np.testing.assert_array_equal(soil["plant"][i, j, :, -1] > 0, annual)
        teachers[arm] = teacher_inputs(
            np.asarray(soil["h"][i, j]),
            np.asarray(soil["mc"][i, j]),
            np.asarray(soil["roots"][i, j]),
            np.asarray(soil["initial_mc"][i]),
            soil["initial_h"][i],
            reset,
            np.asarray(labels["u"][i, j]),
            width,
        )
    return teachers, light, reset, annual


def site_run(site, i, physical, soil, labels, jobs, width, terminal_bound, streams):
    teachers, light, reset, annual = site_inputs(soil, labels, i, width)
    windows, roots, ledgers, attempts = [], [], [], []
    for (mode, seed), (folder, record, _) in jobs.items():
        ticket = site_ticket(folder, record, site, physical)
        for condition in c.CONDITIONS:
            group = dict(mode=mode, seed=seed, condition=condition, site=site)
            arm_windows, root_rows, ledger = [], [], []
            base_teacher = base_prediction = None
            for arm in c.b.ARMS:
                key = dict(**group, arm=arm)
                attempt = ticket["conditions"][condition][arm]
                status = attempt["status"]
                require(status == "ok" or (status == "failed" and attempt.get("reason")), "B19a sealed attempt status")
                attempts.append(dict(**key, status=status, reason=attempt.get("reason")))
                if status != "ok":
                    continue
                target = teachers[arm]
                prediction, flux_packet = read_prediction(folder / site, attempt, condition, arm, DAYS)
                error, proof = budget_errors(target, prediction, width, condition, annual, reset)
                proof.update(compare_saved_sums(target, prediction, flux_packet, width, terminal_bound))
                streams["checks"].add([dict(**key, **proof)])
                rows = window_rows(key, target, prediction, error, light, width, base_teacher, base_prediction, WINDOWS)
                first = first_roots(key, error.root_miss, YEAR)
                streams["arm_windows"].add(rows)
                streams["root_entries"].add(first)
                arm_windows.extend(rows)
                root_rows.extend(first)
                if condition == "free":
                    water_rows = ledger_rows(key, error, PREFIXES)
                    streams["ledger_entries"].add(water_rows)
                    ledger.extend(water_rows)
                if arm == "base":
                    base_teacher, base_prediction = target, prediction
            local = site_measures(group, arm_windows, "window", WINDOWS, WINDOW_FIELDS, response=RESPONSE_FIELDS)
            for row in local:
                cut = WINDOWS[row["window"]]
                row.update(
                    start=cut.start + 1, end=cut.stop, days=cut.stop - cut.start, light_steps=int(light[cut].sum())
                )
            windows.extend(local)
            roots.extend(
                site_measures(
                    group, root_rows, "year", range(1, DAYS // YEAR + 1), ROOT_FIELDS, conditional=("first_wrong_day",)
                )
            )
            if condition == "free":
                local = site_measures(
                    group,
                    ledger,
                    "checkpoint",
                    PREFIXES,
                    LEDGER_FIELDS,
                    conditional=(
                        "between_cancellation",
                        "q_time_cancellation",
                        "uptake_time_cancellation",
                        "net_time_cancellation",
                    ),
                )
                for row in local:
                    cut = PREFIXES[row["checkpoint"]]
                    row.update(start=cut.start + 1, end=cut.stop, days=cut.stop - cut.start)
                ledgers.extend(local)
    return windows, roots, ledgers, attempts


def streams_for(output):
    stream = original.parent.streaming.Stream
    fields = dict(
        arm_windows=(*KEY, "window", "start", "end", "days", "light_steps", *WINDOW_FIELDS),
        root_entries=(
            *KEY,
            "year",
            "days",
            "wrong_days",
            "root_miss_rate",
            "observed",
            "first_wrong_day",
            "first_global_day",
        ),
        ledger_entries=(*KEY, "checkpoint", "start", "end", "days", *LEDGER_FIELDS),
        checks=(*KEY, *AUDIT_FIELDS),
    )
    return {name: stream(output, name, columns) for name, columns in fields.items()}


def open_sources(root, archive_path, physical, label_record):
    soil = {}
    labels = {}
    try:
        for k in B8_FIELDS:
            soil[k] = water.b8_array(archive_path, physical, k, authenticate=True)
        labels = c.labels.arrays(root, label_record)
    except BaseException:
        for a in (*soil.values(), *labels.values()):
            c.archive.close_mapping(a)
        raise
    return soil, labels


def coverage_rows(attempts, jobs, sites, report):
    require(
        len(attempts) == len(sites) * len(c.MODES) * len(c.SEEDS) * len(c.CONDITIONS) * len(c.b.ARMS),
        "B19a all planned attempts",
    )
    complete = b8.complete_sites(attempts)
    for (mode, seed), (_, r, _) in jobs.items():
        rows = [a for a in attempts if (a["mode"], a["seed"]) == (mode, seed)]
        require(
            sum(a["status"] == "ok" for a in rows) == r["successes"]
            and sum(a["status"] == "failed" for a in rows) == r["failures"],
            "B19a original attempts and denominator",
        )
    common = {
        s: set.intersection(*(complete[m, s, condition] for m, condition in product(c.MODES, c.CONDITIONS)))
        for s in c.SEEDS
    }
    require(
        {str(s): sorted(v) for s, v in common.items()} == report["common"], "B19a original common complete stations"
    )
    coverage = []
    for mode, seed, condition in product(c.MODES, c.SEEDS, c.CONDITIONS):
        planned = len(sites) * len(c.b.ARMS)
        complete_sites = complete[mode, seed, condition]
        rows = [a for a in attempts if (a["mode"], a["seed"], a["condition"]) == (mode, seed, condition)]
        coverage.append(
            dict(
                mode=mode,
                seed=seed,
                condition=condition,
                planned=planned,
                successes=sum(a["status"] == "ok" for a in rows),
                failures=sum(a["status"] == "failed" for a in rows),
                planned_sites=len(sites),
                complete_sites=len(complete_sites),
                common_sites=len(common[seed]),
            )
        )
    return coverage, common


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    c.parent.trace.batch_parents.check_runtime(args, ids)
    require(
        args.output.resolve() == (args.root / BASE / "archive").resolve()
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B19a archived readback scope",
    )
    code = scripts(source_files())
    archive_path, physical, digest, nodes, node_digest, _, flux_digest, label_record, label_digest = c.sources(
        args.root, ident
    )
    terminal_bound = nodes["summary"]["maxima"]["terminal"]
    require(0 <= terminal_bound <= ATOL, "B19a inherited daily endpoint control")
    jobs, report, width = read_jobs(args.root, physical, digest, node_digest, flux_digest, label_digest)
    official = official_scores(args.root, report)
    soil, labels = open_sources(args.root, archive_path, physical, label_record)
    stamps = {
        path: path.stat().st_mtime_ns
        for path in [
            *(archive_path / (k + ".npy") for k in B8_FIELDS),
            *(args.root / c.b.BASE / "labels" / v["file"] for v in label_record["files"].values()),
        ]
    }
    sites = physical["sites"]
    args.output.mkdir(parents=True, exist_ok=False)
    streams = streams_for(args.output)
    windows, roots, ledger, attempts = [], [], [], []
    current = None
    try:
        for i, site in enumerate(sites):
            current = site
            site_windows, site_roots, site_ledger, site_attempts = site_run(
                site, i, physical, soil, labels, jobs, width, terminal_bound, streams
            )
            windows.extend(site_windows)
            roots.extend(site_roots)
            ledger.extend(site_ledger)
            attempts.extend(site_attempts)
            if i % 10 == 9 or i == len(sites) - 1:
                print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(
                site=current,
                reason=repr(exc),
                completed_attempts=len(attempts),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
            ),
        )
        raise
    finally:
        for a in (*soil.values(), *labels.values()):
            c.archive.close_mapping(a)
        files = {name: stream.close() for name, stream in streams.items()}
    coverage, common = coverage_rows(attempts, jobs, sites, report)
    checked = official_checks(windows, official)
    tables = dict(
        COVERAGE=coverage,
        ATTEMPTS=attempts,
        WINDOWS=summaries(windows, "window", WINDOW_FIELDS, common, len(sites)),
        ROOT_FIRST=summaries(roots, "year", ROOT_FIELDS, common, len(sites)),
        LEDGER=summaries(ledger, "checkpoint", LEDGER_FIELDS, common, len(sites)),
        PAIRS=pair_rows(windows, len(sites)),
        OFFICIAL_CHECKS=checked,
    )
    for name, rows in tables.items():
        files[name] = b8.audit.save(args.output / ("BRIDGE_DRIFT_" + name + ".tsv"), rows)
    for name, rows in (("site_windows", windows), ("root_sites", roots), ("ledger_sites", ledger)):
        files[name] = b8.audit.save(args.output / (name + ".tsv"), rows)
    require(
        scripts(source_files()) == code
        and sha(args.root / c.b.BASE / "report" / "run.json") == REPORT
        and sha(archive_path / "run.json") == digest
        and sha(args.root / c.parent.b.BASE / "archive" / "run.json") == node_digest
        and sha(args.root / c.b.BASE / "archive" / "run.json") == flux_digest
        and sha(args.root / c.b.BASE / "labels" / "run.json") == label_digest
        and all(sha(folder / "run.json") == receipt for folder, _, receipt in jobs.values())
        and all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items())
        and proc.cpu_affinity() == [args.cpu],
        "B19a original source or CPU changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=code,
        report=REPORT,
        archive=digest,
        nodes=node_digest,
        flux=flux_digest,
        labels=label_digest,
        jobs={f"{m}/{s}": v[2] for (m, s), v in jobs.items()},
        windows={k: [v.start + 1, v.stop] for k, v in WINDOWS.items()},
        prefixes={k: [v.start + 1, v.stop] for k, v in PREFIXES.items()},
        source_terminal_bound=terminal_bound,
        official_checks=len(checked),
        official_max_abs=max(
            row[k]
            for row in checked
            for k in ("level_abs_difference", "response_abs_difference", "zero_response_abs_difference")
        ),
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", result["official_checks"], result["official_max_abs"], result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(cli)
