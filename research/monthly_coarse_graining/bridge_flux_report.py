"""B14b independent readback, matched water scores, and flux-feedback diagnostics."""

import argparse
import csv
import os
from pathlib import Path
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
import jax
import numpy as np

from . import bridge_flux_eval as c
from . import bridge_nodes_report as parent
from .compact_audit import array_sha, read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e, b, b8 = c.e, c.b, parent.b8
require = c.require
KEY, COMMON = parent.KEY, parent.COMMON
STAT = {name: i for i, name in enumerate(c.STAT_FIELDS)}
FLOW_FIELDS = (
    "physical_mean",
    "predicted_mean",
    "bias",
    "mae",
    "rmse",
    "physical_abs",
    "predicted_abs",
    "physical_daily_abs",
    "predicted_daily_abs",
    "daily_mae",
    "daily_rmse",
    "error_sum",
    "prefix_max_abs",
    "daily_prefix_max_abs",
    "net_cancellation",
    "daily_cancellation",
    "physical_min",
    "physical_max",
    "predicted_min",
    "predicted_max",
)
BIN_FIELDS = tuple(f"gain_bin_{i}" for i in range(len(c.GAIN_BINS) - 1))
EVENT_FIELDS = (*c.LAYER_EVENTS, *c.COLUMN_EVENTS, "gain_mean", "gain_min", "gain_max", *BIN_FIELDS)
TABLES = dict(
    parent.TABLES,
    fluxes=(
        (*KEY, "window", "variable", "metric", "layer", "count", *FLOW_FIELDS),
        (*COMMON, "variable", "metric", "layer"),
        FLOW_FIELDS,
        "flux_entries",
    ),
    flux_events=(
        (*KEY, "window", "layer", "count", *EVENT_FIELDS),
        (*COMMON, "layer"),
        EVENT_FIELDS,
        "flux_event_entries",
    ),
)
CONTRASTS = (("coupled", "aux"), *((mode, ref) for mode in c.MODES for ref in ("linked", "old")))


def check_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-11)


def check_statistics(value, physical, daily_predicted, *, correction=False):
    """Audit independent source coordinates and the saved daily sums of predictions."""
    require(value.dtype == np.float64 and np.isfinite(value).all(), "B14b flux statistics precision")

    def get(name):
        return value[..., STAT[name]]

    for name in c.STAT_FIELDS[:11]:
        check_close(get(name)[0] + get(name)[1], get(name)[2])
    nonnegative = (
        "physical_abs",
        "predicted_abs",
        "error_abs",
        "error_square",
        "daily_physical_abs",
        "daily_predicted_abs",
        "daily_error_abs",
        "daily_error_square",
        "prefix_max_abs",
        "daily_prefix_max_abs",
    )
    require(all((get(name) >= 0).all() for name in nonnegative), "B14b flux statistics sign")
    check_close(get("error_sum"), get("predicted_sum") - get("physical_sum"))
    for name in ("physical", "predicted", "error"):
        require(
            (abs(get(name + "_sum")) <= get(name + "_abs") + 1e-8).all()
            and (get("daily_" + name + "_abs") <= get(name + "_abs") + 1e-8).all(),
            "B14b cancellation bounds",
        )
    require(
        (get("daily_prefix_max_abs") <= get("prefix_max_abs") + 1e-8).all()
        and (abs(get("error_sum")) <= get("daily_prefix_max_abs") + 1e-8).all(),
        "B14b cumulative error bounds",
    )
    for name in ("physical", "predicted"):
        np.testing.assert_array_equal(get(name + "_min")[2], get(name + "_min")[:2].min(0))
        np.testing.assert_array_equal(get(name + "_max")[2], get(name + "_max")[:2].max(0))
        require((get(name + "_min") <= get(name + "_max")).all(), "B14b flux extrema")
    for w, cut in enumerate(c.WINDOWS.values()):
        if correction:
            for name in ("physical_sum", "physical_abs", "daily_physical_abs", "physical_min", "physical_max"):
                np.testing.assert_array_equal(get(name)[w], 0.0)
            da = 0.0
        else:
            a = physical[cut]
            da = a.sum(1)
            for name, expected in (
                ("physical_sum", a.sum((0, 1))),
                ("physical_abs", abs(a).sum((0, 1))),
                ("daily_physical_abs", abs(da).sum(0)),
                ("physical_min", a.min((0, 1))),
                ("physical_max", a.max((0, 1))),
            ):
                check_close(get(name)[w], expected)
        if daily_predicted is not None:
            dv = daily_predicted[cut]
            de = dv - da
            for name, expected in (
                ("predicted_sum", dv.sum(0)),
                ("error_sum", de.sum(0)),
                ("daily_predicted_abs", abs(dv).sum(0)),
                ("daily_error_abs", abs(de).sum(0)),
                ("daily_error_square", (de * de).sum(0)),
                ("daily_prefix_max_abs", abs(de.cumsum(0)).max(0)),
            ):
                check_close(get(name)[w], expected)


def daily_values(raw):
    return c.columns(raw["daily_q_star"], raw["daily_q_actual"], raw["daily_u"])


def checked_flux(
    folder,
    receipt,
    physical,
    raw_water,
    teacher,
    initial,
    width,
    condition,
    mode,
    proof,
    base_physical=None,
    base_flux=None,
):
    path = folder / receipt["file"]
    require(path.stat().st_size == receipt["bytes"], "B14b flux packet size")
    b8.audit.checked(path, receipt["sha"])
    with np.load(path, allow_pickle=False) as data:
        raw = dict(data)
    n = len(teacher.h)
    stats_shape = {name: (3, size, len(c.STAT_FIELDS)) for name, size in c.SIZES.items()}
    shapes = dict(
        stats_shape,
        entry_us=(n, 11),
        end_us=(n, 11),
        daily_q_star=(n, 11),
        daily_q_actual=(n, 11),
        daily_u=(n, 11),
        layer_events=(3, 11, len(c.LAYER_EVENTS)),
        column_events=(3, len(c.COLUMN_EVENTS)),
        gain_hist=(3, 11, len(BIN_FIELDS)),
        gain_stats=(3, 11, 3),
    )
    if base_physical is not None:
        shapes.update({name + "_response": stats_shape[name] for name in c.FLOW_NAMES})
    require(set(shapes) == set(raw), "B14b flux packet roster")
    for name, shape in shapes.items():
        value = raw[name]
        require(value.shape == shape and np.isfinite(value).all(), ("B14b flux packet", name))
        if name in ("layer_events", "column_events", "gain_hist"):
            require(value.dtype.kind in "iu" and (value >= 0).all(), "B14b integer diagnostics")
            np.testing.assert_array_equal(value[0] + value[1], value[2])
        else:
            require(value.dtype == np.float64, "B14b flux precision")
    daily = daily_values(raw)
    base_daily = daily_values(base_flux) if base_physical is not None else None
    for name in c.FLOW_NAMES:
        check_statistics(raw[name], physical[name], daily[name])
        if base_physical is not None:
            check_statistics(
                raw[name + "_response"],
                physical[name] - base_physical[name],
                daily[name] - base_daily[name],
            )
    for name in c.CORRECTION_NAMES:
        check_statistics(
            raw[name], None, daily["q_actual"] - daily["q_star"] if name == "q_correction" else None, correction=True
        )
    if mode == "aux":
        np.testing.assert_array_equal(raw["state_correction"], 0.0)
        np.testing.assert_array_equal(
            raw["column_events"][:, c.COLUMN_EVENTS.index("anchor_low")],
            raw["column_events"][:, c.COLUMN_EVENTS.index("actual_low")],
        )
    else:
        np.testing.assert_array_equal(raw["candidate_correction"], raw["state_correction"])
        np.testing.assert_array_equal(
            raw["column_events"][:, c.COLUMN_EVENTS.index("candidate_low")],
            raw["column_events"][:, c.COLUMN_EVENTS.index("actual_low")],
        )
    for w, cut in enumerate(c.WINDOWS.values()):
        count = len(teacher.h[cut]) * 48
        source_u = physical["u"][cut]
        source_total = physical["u_total"][cut, :, 0]
        require(
            (raw["layer_events"][w] <= count).all() and (raw["column_events"][w] <= count).all(),
            "B14b event denominators",
        )
        np.testing.assert_array_equal(raw["gain_hist"][w].sum(-1), count)
        summed, low, high = raw["gain_stats"][w].T
        require(
            (low >= 0).all()
            and (high <= 1).all()
            and (low <= high).all()
            and (summed / count >= low - 1e-12).all()
            and (summed / count <= high + 1e-12).all(),
            "B14b gain distribution",
        )
        hist = raw["gain_hist"][w]
        require(
            (summed >= hist @ c.GAIN_BINS[:-1] - 1e-8).all() and (summed <= hist @ c.GAIN_BINS[1:] + 1e-8).all(),
            "B14b gain histogram bounds",
        )
        layer = raw["layer_events"][w]
        ix = c.LAYER_EVENTS.index
        np.testing.assert_array_equal(layer[0, ix("zero_u")], count)
        np.testing.assert_array_equal(layer[:, ix("source_zero_u")], (source_u == 0).sum((0, 1)))
        np.testing.assert_array_equal(layer[:, ix("source_negative_u")], (source_u < 0).sum((0, 1)))
        lo, hi = layer[:, ix("source_zero_u")], layer[:, ix("zero_u")]
        switch = layer[:, ix("uptake_support_switch")]
        require(
            (layer[:, ix("negative_u")] + layer[:, ix("zero_u")] <= count).all()
            and (layer[:, ix("clip_low")] + layer[:, ix("clip_high")] + layer[:, ix("masked")] <= count).all()
            and (switch >= abs(lo - hi)).all()
            and (switch <= np.minimum(lo + hi, 2 * count - lo - hi)).all()
            and (layer[:, ix("uptake_sign_flip")] <= np.minimum(count - lo, count - hi)).all(),
            "B14b event categories",
        )
        column = raw["column_events"][w]
        ix = c.COLUMN_EVENTS.index
        np.testing.assert_array_equal(column[ix("source_no_take")], np.count_nonzero(source_total == 0))
        np.testing.assert_array_equal(column[ix("source_negative_total")], np.count_nonzero(source_total < 0))
        no_supply = c.previous_steps(raw_water["entry_h"], raw_water["h"])[cut] <= e.GATE
        np.testing.assert_array_equal(column[ix("no_supply")], np.count_nonzero(no_supply))
        lo, hi = column[ix("source_no_take")], column[ix("no_take")]
        require(
            abs(lo - hi) <= column[ix("take_support_switch")] <= min(lo + hi, 2 * count - lo - hi)
            and column[ix("take_sign_flip")] <= min(count - lo, count - hi)
            and column[ix("no_supply")] <= hi
            and column[ix("negative_total")] + hi <= count,
            "B14b column uptake categories",
        )
    check_close(raw["gain_stats"][0, :, 0] + raw["gain_stats"][1, :, 0], raw["gain_stats"][2, :, 0])
    np.testing.assert_array_equal(raw["gain_stats"][2, :, 1], raw["gain_stats"][:2, :, 1].min(0))
    np.testing.assert_array_equal(raw["gain_stats"][2, :, 2], raw["gain_stats"][:2, :, 2].max(0))
    # Reconstruct end us directly from the carried root weights and end profile.
    stress = np.clip(raw_water["diagnostic_end"] / e.PCENT, 0, 1)
    stress[:, 0] = 0.0
    independently = raw_water["roots"] * stress
    end = raw["end_us"]
    result = c.compare(end, independently, "saved end us")
    np.testing.assert_array_equal(end > 0, independently > 0)
    np.testing.assert_array_equal(raw["entry_us"][:, 0], 0.0)
    expected = teacher.us if condition == "day" else np.vstack((initial.us, end[:-1]))
    np.testing.assert_array_equal(raw["entry_us"], expected)
    np.testing.assert_array_equal(raw["entry_us"][0], initial.us)
    for name, value in (("entry", raw["entry_us"]), ("end", end)):
        require((value >= 0).all() and (value <= 1).all(), "B14b saved us bounds")
        h = raw_water["entry_h"] if name == "entry" else raw_water["h"][:, -1]
        check_close(value.sum(-1), h)
        np.testing.assert_array_equal(value.sum(-1) > e.GATE, h > e.GATE)
    daily_increment = c.compare(
        raw["daily_q_actual"],
        (raw_water["mc"] - raw_water["entry_mc"]) * width + raw["daily_u"],
        "saved daily increment",
    )
    np.testing.assert_array_equal(raw["daily_u"][:, 0], 0.0)
    check_flux_proof(proof, raw, initial, raw_water)
    return raw, (dict(control="saved_end_us", **result), dict(control="saved_daily_increment", **daily_increment))


def check_flux_proof(proof, raw, initial, water):
    n = len(raw["end_us"])
    controls = {
        "roots": n * 11,
        "h": n * 48,
        "growth": n * 48,
        "end_us": n * 11,
        "entry_h": n,
        "uptake": n * 48 * 11,
        "day_first_u": n * 11,
        "year_first_u": ((n + 364) // 365) * 11,
        "uptake_total": n * 48,
        "candidate": n * 48 * 11,
        "daily_increment": n * 11,
        "first_us": 11,
    }
    require(set(proof) == {*controls, "us_seams", "first"}, "B14b flux proof fields")
    for name, elements in controls.items():
        row = proof[name]
        require(row["elements"] == elements and 0 <= row["max_abs"] <= c.ATOL, ("B14b flux proof", name))
    first = proof["first"]
    require(set(first) == set(b.Output._fields[1:]), "B14b first flux proof")
    for k, row in first.items():
        require(
            row["elements"] == (48 if k == "demand" else 48 * 11) and 0 <= row["max_abs"] <= c.ATOL,
            ("B14b first flux proof", k),
        )
    seams = proof["us_seams"]
    no_supply = raw["column_events"][-1, c.COLUMN_EVENTS.index("no_supply")]
    require(
        seams["days"] == n
        and seams["transitions"] == n - 1
        and seams["year_resets"] == (n + 364) // 365
        and seams["entry_sha"] == array_sha(raw["entry_us"])
        and seams["end_sha"] == array_sha(raw["end_us"])
        and seams["first_sha"] == array_sha(initial.us)
        and seams["no_supply"] == no_supply
        and seams["gates"] + no_supply == n * 48
        and seams["support_mismatch"] == 0,
        "B14b flux seam receipt",
    )
    np.testing.assert_array_equal(raw["entry_us"].sum(-1) > e.GATE, water["entry_h"] > e.GATE)


def measure_row(values, days):
    v = dict(zip(c.STAT_FIELDS, values, strict=True))
    step = days * 48
    absolute = v["error_abs"]
    return dict(
        physical_mean=float(v["physical_sum"] / step),
        predicted_mean=float(v["predicted_sum"] / step),
        bias=float(v["error_sum"] / step),
        mae=float(absolute / step),
        rmse=float(np.sqrt(v["error_square"] / step)),
        physical_abs=float(v["physical_abs"] / step),
        predicted_abs=float(v["predicted_abs"] / step),
        physical_daily_abs=float(v["daily_physical_abs"] / days),
        predicted_daily_abs=float(v["daily_predicted_abs"] / days),
        daily_mae=float(v["daily_error_abs"] / days),
        daily_rmse=float(np.sqrt(v["daily_error_square"] / days)),
        error_sum=float(v["error_sum"]),
        prefix_max_abs=float(v["prefix_max_abs"]),
        daily_prefix_max_abs=float(v["daily_prefix_max_abs"]),
        net_cancellation=float(np.clip(1 - abs(v["error_sum"]) / absolute, 0, 1)) if absolute else None,
        daily_cancellation=float(np.clip(1 - v["daily_error_abs"] / absolute, 0, 1)) if absolute else None,
        **{name: float(v[name]) for name in ("physical_min", "physical_max", "predicted_min", "predicted_max")},
    )


def flux_rows(key, raw, n):
    rows, events = [], []
    for w, (window, cut) in enumerate(c.WINDOWS.items()):
        days = len(range(n)[cut])
        count = days * 48
        for name, size in c.SIZES.items():
            for metric, raw_name in (("level", name), ("response", name + "_response")):
                if raw_name not in raw:
                    continue
                for j, values in enumerate(raw[raw_name][w]):
                    rows.append(
                        dict(
                            **key,
                            window=window,
                            variable=name,
                            metric=metric,
                            layer=j + 1 if size == 11 else 0,
                            count=count,
                            **measure_row(values, days),
                        )
                    )
        for j, values in enumerate(raw["layer_events"][w]):
            summed, low, high = raw["gain_stats"][w, j]
            events.append(
                dict(
                    **key,
                    window=window,
                    layer=j + 1,
                    count=count,
                    **{name: float(value / count) for name, value in zip(c.LAYER_EVENTS, values, strict=True)},
                    gain_mean=float(summed / count),
                    gain_min=float(low),
                    gain_max=float(high),
                    **{
                        name: float(value / count)
                        for name, value in zip(BIN_FIELDS, raw["gain_hist"][w, j], strict=True)
                    },
                )
            )
        events.append(
            dict(
                **key,
                window=window,
                layer=0,
                count=count,
                **{
                    name: float(value / count)
                    for name, value in zip(c.COLUMN_EVENTS, raw["column_events"][w], strict=True)
                },
            )
        )
    return rows, events


def comparisons(supply, soil, expected=58, minimum=30):
    rows = []
    for variable, primary in (("h", supply), ("soil_end", soil)):
        contrasts = CONTRASTS if variable == "h" else (("coupled", "aux"),)
        for seed in b.SEEDS:
            for window in c.WINDOWS:
                for condition in c.CONDITIONS:
                    for mode, ref in contrasts:
                        if ref == "old" and condition != "free":
                            continue
                        for metric in ("level", "response"):
                            rows.append(
                                dict(
                                    variable=variable,
                                    **b8.pair(
                                        primary,
                                        mode,
                                        seed,
                                        condition,
                                        ref,
                                        condition,
                                        window,
                                        metric,
                                        expected,
                                        minimum,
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


def decisions(rows, expected=58):
    def select(variable, mode, ref):
        metrics = ("response",) if ref == "zero_response" else ("level", "response")
        selected = [
            r
            for r in rows
            if (r["variable"], r["mode"], r["reference"], r["condition"], r["window"])
            == (variable, mode, ref, "free", "late")
        ]
        require(
            len(selected) == 2 * len(metrics)
            and {(r["seed"], r["metric"]) for r in selected} == {(s, m) for s in b.SEEDS for m in metrics},
            "B14b registered comparison denominator",
        )
        return selected

    gains = {f"{m}_vs_{r}": all(v["passed"] for v in select("h", m, r)) for m, r in CONTRASTS}
    zero = {m: all(v["passed"] for v in select("h", m, "zero_response")) for m in c.MODES}
    storage = all(v["common"] == expected and v["delta"] < 0 for v in select("soil_end", "coupled", "aux"))
    eligible = {m: gains[m + "_vs_old"] for m in c.MODES}
    return dict(
        supply_stable=gains,
        storage_mean_improvement=storage,
        better_zero=zero,
        eligible=eligible,
        selected_for_carbon_feedback=next((m for m in ("coupled", "aux") if eligible[m]), None),
    )


def linked_reference(root, physical, digest, node_digest):
    from . import bridge_nodes_fit as fit

    folder = root / parent.b.BASE / "report"
    marker = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", marker["run"])
    require(
        record["archive"] == digest
        and record["nodes"] == node_digest
        and record["runtime"] == physical["runtime"]
        and record["protocol"] == parent.b.PROTOCOL
        and record["source"] == scripts(tuple(record["source"])),
        "B13b reference ancestry",
    )
    complete = set()
    for seed in c.SEEDS:
        job_folder = root / parent.b.BASE / "eval" / "linked" / str(seed)
        job, job_sha = parent.c.sealed(job_folder)
        _, fit_sha = fit.sealed(root / parent.b.BASE / "fit" / "linked" / str(seed), "linked", seed)
        require(
            record["jobs"][f"linked/{seed}"]["report"] == job_sha
            and job["checkpoint"]["report"] == fit_sha
            and job["archive"] == digest
            and job["nodes"] == node_digest
            and job["sites"] == physical["sites"]
            and job["mode"] == "linked"
            and job["seed"] == seed
            and not job["pilot"],
            "B13b linked reference weight",
        )
        for site in physical["sites"]:
            ticket = read_json(job_folder / site / "site.json", job["receipts"][site])
            require(
                ticket["site"] == site and tuple(ticket["conditions"]) == c.CONDITIONS, "B13b linked reference ticket"
            )
            for condition, arms in ticket["conditions"].items():
                require(tuple(arms) == b.ARMS, "B13b linked reference arms")
                if all(arm["status"] == "ok" for arm in arms.values()):
                    complete.add((seed, condition, site))
    path = folder / "BRIDGE_NODES_EVAL_SITES.tsv"
    if "sites" not in record["files"]:
        require(not complete, "missing B13b reference station scores")
        return {}, marker["run"]
    b8.audit.checked(path, record["files"]["sites"]["sha"])
    out = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["mode"] == "linked":
                key = ("linked", int(row["seed"]), row["condition"], row["window"], row["site"])
                require(
                    key not in out
                    and key[1] in c.SEEDS
                    and key[2] in c.CONDITIONS
                    and key[3] in c.WINDOWS
                    and (key[1], key[2], key[4]) in complete,
                    "B13b linked reference roster",
                )
                out[key] = {k: float(row[k]) for k in ("level", "response", "zero_response")}
                require(all(np.isfinite(v) and v >= 0 for v in out[key].values()), "B13b linked score")
    return out, marker["run"]


def read_jobs(root, physical, digest, node_digest, flux_digest, label_digest):
    from . import bridge_flux_fit as fit

    jobs, tickets, attempts = {}, {}, []
    for mode in c.MODES:
        for seed in c.SEEDS:
            folder = root / b.BASE / "eval" / mode / str(seed)
            r, receipt = c.sealed(folder)
            meta, fit_digest, _ = fit.verified(root, mode, seed)
            require(
                (r["mode"], r["seed"]) == (mode, seed)
                and not r["pilot"]
                and r["archive"] == meta["archive"] == digest
                and r["nodes"] == meta["nodes"] == node_digest
                and r["flux"] == flux_digest
                and r["labels"] == meta["labels"] == label_digest
                and r["parent"] == meta["parent"]
                and r["dz"] == meta["dz"]
                and r["sites"] == physical["sites"]
                and r["runtime"] == physical["runtime"]
                and r["checkpoint"] == dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
                "B14b evaluation ancestry",
            )
            jobs[mode, seed] = (folder, r, receipt)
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
                    "B14b site identity",
                )
                tickets[mode, seed, site] = ticket
                for condition, arms in ticket["conditions"].items():
                    require(tuple(arms) == b.ARMS, "B14b attempt arms")
                    for arm, a in arms.items():
                        require(
                            a["status"] in ("ok", "failed") and (a["status"] == "ok" or a.get("reason")),
                            "B14b attempt status",
                        )
                        successes += a["status"] == "ok"
                        failures += a["status"] == "failed"
                        attempts.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                condition=condition,
                                site=site,
                                arm=arm,
                                status=a["status"],
                                reason=a.get("reason"),
                                cpu_s=a.get("cpu_s"),
                                wall_s=a.get("wall_s"),
                            )
                        )
            require((successes, failures) == (r["successes"], r["failures"]), "B14b job count")
    require(len(attempts) == 58 * 5 * len(c.CONDITIONS) * len(c.MODES) * len(c.SEEDS), "B14b planned attempts")
    return jobs, tickets, attempts


def site_rows(site, index, payload, node_maps, label_maps, jobs, tickets, batch):
    light = e.next_light(payload["swdown"])
    tables = {k: [] for k in TABLES}
    controls, shapes, history = [], [], []
    targets = {arm: e.site_target(payload, i) for i, arm in enumerate(b.ARMS)}
    for (mode, seed), (folder, r, _) in jobs.items():
        dz = np.asarray(r["dz"])
        width = c.thickness(dz)
        for condition in c.CONDITIONS:
            base = base_target = base_nodes = base_physical = base_flux = None
            for i, arm in enumerate(b.ARMS):
                attempt = tickets[mode, seed, site]["conditions"][condition][arm]
                if attempt["status"] != "ok":
                    continue
                key = dict(mode=mode, seed=seed, condition=condition, site=site, arm=arm)
                # B14b always consumes the diagnostic profile; preserve B13b's
                # linked-specific readback and score formulas under the new mode name.
                linked_key = dict(key, mode="linked")
                target = targets[arm]
                teacher_nodes = np.asarray(node_maps[index, i])
                teacher_u, teacher_us = (np.asarray(label_maps[k][index, i]) for k in ("u", "us"))
                initial = c.initial_state(payload, teacher_us)
                teacher = c.teacher_state(initial, target, teacher_us)
                physical = c.source_values(target, teacher_nodes, teacher_u, initial, width)
                raw = parent.checked_packet(
                    folder / site, attempt["raw"], target, teacher_nodes, True, base_target, base_nodes
                )
                control = parent.controls_for(
                    linked_key,
                    attempt["checks"],
                    raw,
                    initial,
                    target,
                    payload["plant"][i],
                    payload["reset"],
                    dz,
                    batch,
                    batch,
                )
                controls.extend(dict(row, mode=mode) for row in control)
                flux_raw, check = checked_flux(
                    folder / site,
                    attempt["flux_raw"],
                    physical,
                    raw,
                    teacher,
                    initial,
                    width,
                    condition,
                    mode,
                    attempt["checks"]["flux"],
                    base_physical,
                    base_flux,
                )
                controls.extend(dict(**key, **row) for row in check)
                for name, check in attempt["checks"]["flux"].items():
                    if name == "first":
                        controls.extend(dict(**key, control="flux/first/" + k, **v) for k, v in check.items())
                    else:
                        controls.append(dict(**key, control="flux/" + name, **check))
                level, layers = parent.level_rows(key, target, raw, light, width)
                tables["levels"].extend(level)
                tables["layers"].extend(layers)
                shapes.extend(parent.shape_rows(key, raw))
                history.extend(parent.root_history(key, target.roots, raw["roots"], payload["reset"]))
                flows, events = flux_rows(key, flux_raw, len(target.h))
                tables["fluxes"].extend(flows)
                tables["flux_events"].extend(events)
                if arm == "base":
                    base, base_target, base_nodes, base_physical, base_flux = (
                        raw,
                        target,
                        teacher_nodes,
                        physical,
                        flux_raw,
                    )
                elif base is not None:
                    response, layer_changes = parent.response_rows(
                        linked_key, target, raw, base_target, base, width, light
                    )
                    tables["responses"].extend(dict(row, mode=mode) for row in response)
                    tables["layers"].extend(dict(row, mode=mode) for row in layer_changes)
    return tables, controls, shapes, history


def source_files():
    return tuple(
        dict.fromkeys(
            (
                *c.source_files(),
                "bridge_budget_report",
                "bridge_soil_error",
                "bridge_conductance_report",
                "bridge_nodes_report",
                "bridge_flux_report",
            )
        )
    )


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    parent.trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B14b report runtime")
    require(args.output.resolve() == (args.root / b.BASE / "report").resolve(), "B14b report path")
    code = scripts(source_files())
    archive_path, physical, digest, node_record, node_digest, records, flux_digest, label_record, label_digest = (
        c.sources(args.root, ident)
    )
    soil = c.archive.arrays(archive_path, physical)
    for value in soil.values():
        c.archive.close_mapping(value)
    refs, ref_digest, old_digest = parent.budget_report.references(
        args.root / c.archive.BASE / "roll" / "report", digest, physical["sites"]
    )
    linked, linked_digest = linked_reference(args.root, physical, digest, node_digest)
    jobs, tickets, attempts = read_jobs(args.root, physical, digest, node_digest, flux_digest, label_digest)
    complete = b8.complete_sites(attempts)
    common = {s: set.intersection(*(v for k, v in complete.items() if k[1] == s)) for s in b.SEEDS}
    coverage = [
        dict(mode=m, seed=s, condition=k, planned=58, complete=len(v), common=len(common[s]))
        for (m, s, k), v in complete.items()
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    streams = {
        name: parent.streaming.Stream(args.output, raw_name, columns)
        for name, (columns, _, _, raw_name) in TABLES.items()
    }
    summaries = {
        name: parent.streaming.StationSummary(dimensions, measures)
        for name, (_, dimensions, measures, _) in TABLES.items()
    }
    node_maps = c.nodes.arrays(args.root, node_record, records)
    label_maps = c.labels.arrays(args.root, label_record)
    stamps = {
        file: file.stat().st_mtime_ns
        for folder in (archive_path, args.root / parent.b.BASE / "capture", args.root / b.BASE / "labels")
        for file in folder.rglob("*.npy")
    }
    primary, storage, controls, shapes, history = {}, {}, [], [], []
    batch = jax.jit(c.independent_profile)
    try:
        for i, site in enumerate(physical["sites"]):
            payload = e.read_site(archive_path, physical, i)
            tables, proof, shape_rows, root_rows = site_rows(
                site, i, payload, node_maps, label_maps, jobs, tickets, batch
            )
            controls.extend(proof)
            shapes.extend(shape_rows)
            history.extend(root_rows)
            primary.update(b8.station_primary(tables["levels"], tables["responses"], complete))
            storage.update(parent.budget_report.soil_primary(tables["levels"], tables["responses"], complete))
            for name, rows in tables.items():
                streams[name].add(rows)
                selected = [r for r in rows if site in complete[r["mode"], r["seed"], r["condition"]]]
                summaries[name].add(selected, "complete")
                summaries[name].add([r for r in selected if site in common[r["seed"]]], "common")
            del payload, tables
            if i % 10 == 9 or i == 57:
                print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    finally:
        for value in (*node_maps.values(), *label_maps.values()):
            c.archive.close_mapping(value)
        files = {TABLES[name][3]: stream.close() for name, stream in streams.items()}
    for (_, seed, _, window, site), row in {**primary, **linked}.items():
        np.testing.assert_allclose(
            row["zero_response"], refs["paired", seed, "free", window, site]["zero_response"], atol=1e-13, rtol=1e-11
        )
    pairs = comparisons({**refs, **linked, **primary}, storage)
    gate = decisions(pairs)
    sites = [
        dict(variable=variable, **dict(zip(("mode", "seed", "condition", "window", "site"), k, strict=True)), **v)
        for variable, scores in (("h", primary), ("soil_end", storage))
        for k, v in scores.items()
    ]
    extras = {"shapes": [], "root_history": []}
    shape_measures = tuple(k + "_rate" for k in (*parent.c.SHAPE_COUNTS, *parent.c.HINT_COUNTS))
    root_measures = (
        "teacher_pos",
        "pred_pos",
        "early_end_rate",
        "late_end_rate",
        "mismatch_rate",
        "first_early_rate",
        "first_late_rate",
        "teacher_day",
        "pred_day",
        "timing_bias",
        "timing_mae",
    )
    for scope in ("complete", "common"):

        def accept(row):
            return row["site"] in (
                complete[row["mode"], row["seed"], row["condition"]] if scope == "complete" else common[row["seed"]]
            )

        for name, rows, dimensions, measures, minima, maxima, counts in (
            (
                "shapes",
                shapes,
                COMMON,
                shape_measures,
                ("minimum",),
                ("maximum", "low_spread_max"),
                (*parent.c.SHAPE_COUNTS, *parent.c.HINT_COUNTS),
            ),
            (
                "root_history",
                history,
                (*COMMON, "layer"),
                root_measures,
                (),
                (),
                (
                    "years",
                    "both_observed",
                    "early_end",
                    "late_end",
                    "first_early",
                    "first_late",
                    "first_same",
                    "neither",
                    "pred_only",
                    "teacher_only",
                ),
            ),
        ):
            extras[name].extend(
                dict(scope=scope, **r)
                for r in parent.budget_report.summaries_with_extremes(
                    [row for row in rows if accept(row)], dimensions, measures, minima, maxima, counts
                )
            )
    tables = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        sites=sites,
        pairs=pairs,
        **extras,
        **{k: v.rows() for k, v in summaries.items()},
    )
    files.update(
        {
            k: b8.audit.save(args.output / ("BRIDGE_FLUX_EVAL_" + k.upper() + ".tsv"), rows)
            for k, rows in tables.items()
            if rows
        }
    )
    files.update(
        {
            k: b8.audit.save(args.output / (k + ".tsv"), rows)
            for k, rows in (("shape_entries", shapes), ("root_history_entries", history))
            if rows
        }
    )
    require(
        scripts(source_files()) == code
        and sha(archive_path / "run.json") == digest
        and sha(args.root / parent.b.BASE / "archive" / "run.json") == node_digest
        and sha(args.root / b.BASE / "archive" / "run.json") == flux_digest
        and sha(args.root / b.BASE / "labels" / "run.json") == label_digest
        and sha(args.root / parent.b.BASE / "report" / "run.json") == linked_digest
        and sha(args.root / c.archive.BASE / "roll" / "report" / "run.json") == ref_digest
        and sha(args.root / c.archive.BASE / "report" / "run.json") == old_digest
        and all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items())
        and all(sha(folder / "run.json") == receipt for folder, _, receipt in jobs.values())
        and proc.cpu_affinity() == [args.cpu],
        "B14b report source or CPU changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=b.PROTOCOL,
        archive=digest,
        nodes=node_digest,
        flux=flux_digest,
        labels=label_digest,
        reference=ref_digest,
        old_reference=old_digest,
        linked_reference=linked_digest,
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
            for (m, s), (_, r, receipt) in jobs.items()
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
