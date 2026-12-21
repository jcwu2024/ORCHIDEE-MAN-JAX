"""Read B11c raw corrections, match B8's old supply, and make paired process decisions."""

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
    for name in ("root", "archive", "proposal", "input", "reference", "output", "cache"):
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

from . import bridge_conductance_eval as c
from . import bridge_humidity as scale
from . import bridge_soil_report as b8
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = c.require
e, b = c.e, c.b
PROCESSES = ("h", "dq")
MODES = (*c.MODES, "old")
CONTRASTS = (
    ("joint", "response"),
    ("joint", "signal"),
    ("signal", "plain"),
    ("response", "plain"),
    ("joint", "plain"),
    *((m, "old") for m in c.MODES),
)
LEVEL_FIELDS = (
    "bias",
    "mae",
    "rmse",
    "physical_mean",
    "predicted_mean",
    "target_zero",
    "predicted_zero",
    "zero_switch",
    "root_support_miss",
    "root_missing",
    "root_extra",
    "root_tv",
)
CHANGE_FIELDS = (*scale.MOMENTS, "same_direction")
LAYER_FIELDS = tuple(dict.fromkeys((*LEVEL_FIELDS, *CHANGE_FIELDS)))
SCALE_FIELDS = (*CHANGE_FIELDS, "windows")


def checked_packet(folder, receipt, target, reset, use_response, target_base=None):
    file = folder / receipt["file"]
    require(file.stat().st_size == receipt["bytes"], "B11 raw size")
    b8.audit.checked(file, receipt["sha"])
    with np.load(file, allow_pickle=False) as data:
        p = dict(data)
    shape = dict(
        h=(b.N_DAYS, 48),
        dq=(b.N_DAYS, 48),
        transpir=(b.N_DAYS, 48),
        roots=(b.N_DAYS, 11),
        growth=(3, 3),
        profile=(3, 11, 3),
        profile_zero=(3, 11),
        profile_switch=(3, 11),
    )
    if use_response:
        shape["profile_response"] = (3, 11, 6)
    require(set(shape) == set(p), "B11 raw fields")
    for name, expected in shape.items():
        value = p[name]
        require(value.shape == expected and np.isfinite(value).all(), (name, "raw shape/finite"))
        if name in ("profile_zero", "profile_switch"):
            require(value.dtype.kind in "iu" and value.min() >= 0, "profile counts")
            np.testing.assert_array_equal(value[0] + value[1], value[2])
        else:
            require(value.dtype == np.float64, "raw precision")
        if name in ("growth", "profile", "profile_response"):
            np.testing.assert_allclose(value[0] + value[1], value[2], atol=1e-8, rtol=1e-11)
            require((value[..., 3 if name == "profile_response" else 1 :] >= 0).all(), "positive moments")
    require(
        p["h"].min() >= -c.ATOL
        and p["h"].max() <= 1 + c.ATOL
        and p["dq"].min() >= 0
        and p["roots"].min() >= 0
        and p["roots"].max() <= 1 + c.ATOL,
        "raw range",
    )
    np.testing.assert_allclose(p["roots"].sum(axis=1), 1, rtol=0, atol=c.ATOL)
    np.testing.assert_array_equal(p["roots"][:, 0], 0)
    entering = c.entering_roots(reset, p["roots"], np.arange(b.N_DAYS) % 365 == 0)
    require(not ((p["roots"] > 0) & ~(entering > 0)).any(), "root support on raw readback")
    for i, cut in enumerate(c.WINDOWS.values()):
        n = target.h[cut].size
        actual = (target.profile[cut] == 0).sum(axis=(0, 1))
        predicted, changed = p["profile_zero"][i], p["profile_switch"][i]
        require(
            (predicted <= n).all()
            and (changed >= abs(actual - predicted)).all()
            and (changed <= np.minimum(actual + predicted, 2 * n - actual - predicted)).all(),
            "profile zero-count feasibility",
        )
        if use_response:
            v = p["profile_response"][i]
            physical = target.profile[cut] - target_base.profile[cut]
            np.testing.assert_allclose(v[:, 0], physical.sum(axis=(0, 1)), atol=1e-8, rtol=1e-11)
            np.testing.assert_allclose(v[:, 3], abs(physical).sum(axis=(0, 1)), atol=1e-8, rtol=1e-11)
            np.testing.assert_allclose(v[:, 2], v[:, 1] - v[:, 0], atol=1e-8, rtol=1e-11)
    return p


def controls_for(key, check, use_gs):
    require(
        check["days"] == b.N_DAYS and check["year_resets"] == 6 and check["root_support_reactivation"] == 0,
        "B11 control clock and roots",
    )
    elements = 48 * 5 + 48 * 11 * 3 + 11
    require(check["first"]["elements"] == elements and check["first"]["max_abs"] <= c.ATOL, "B11 first day")
    rows = [dict(**key, control="first", **check["first"])]
    if use_gs:
        require(check["masked"] is None, "active gs mask")
    else:
        require(check["masked"]["elements"] == elements and check["masked"]["max_abs"] == 0, "zero gs control")
        rows.append(dict(**key, control="masked", **check["masked"]))
    require(set(check["replay"]) == {"h", "growth", "roots"}, "B11 recurrence controls")
    for name, proof in check["replay"].items():
        require(
            proof["max_abs"] <= c.ATOL
            and proof["gate_mismatch"] == 0
            and proof["elements"] == b.N_DAYS * (11 if name == "roots" else 48),
            "B11 recurrence",
        )
        rows.append(dict(**key, control="replay/" + name, **proof))
    rows.append(
        dict(**key, control="logit_vs_supply", elements=b.N_DAYS * 48, gate_mismatch=check["gate_logit_disagreement"])
    )
    return rows


def old_packet(first, target, old_base=None, target_base=None):
    profile = np.where(first.wet > 0, first.amount, 0)
    growth = first.growth - target.growth
    error = profile - target.profile
    zero, teacher_zero = profile == 0, target.profile == 0
    p = dict(
        h=first.h,
        dq=first.dq,
        growth=np.stack([e.error_moments(growth[cut], (0, 1)) for cut in c.WINDOWS.values()]),
        profile=np.stack([e.error_moments(error[cut], (0, 1)) for cut in c.WINDOWS.values()]),
        profile_zero=np.stack([zero[cut].sum(axis=(0, 1)) for cut in c.WINDOWS.values()]),
        profile_switch=np.stack([(zero[cut] != teacher_zero[cut]).sum(axis=(0, 1)) for cut in c.WINDOWS.values()]),
    )
    if old_base is not None:
        p["profile_response"] = c.profile_response(target.profile, profile, target_base.profile, old_base)
    return p, profile


def level_rows(key, target, pred, light):
    levels, layers = [], []
    for i, (window, cut) in enumerate(c.WINDOWS.items()):
        start = dict(**key, window=window)
        n = target.h[cut].size
        for variable in ("h", "dq", "transpir"):
            if variable not in pred:
                continue
            a, p = getattr(target, variable)[cut], pred[variable][cut]
            for period, mask in (("all", np.ones(a.shape, bool)), ("lit", light[cut])):
                count = int(mask.sum())
                extra = {}
                if variable == "h":
                    actual, modeled = a > c.GATE, p > c.GATE
                    extra = dict(
                        target_zero=e.ratio((~actual & mask).sum(), count),
                        predicted_zero=e.ratio((~modeled & mask).sum(), count),
                        zero_switch=e.ratio(((actual != modeled) & mask).sum(), count),
                    )
                levels.append(
                    dict(
                        **start,
                        variable=variable,
                        period=period,
                        count=count,
                        **e.metric_row(p - a, mask),
                        physical_mean=float(a[mask].mean()) if count else None,
                        predicted_mean=float(p[mask].mean()) if count else None,
                        **extra,
                    )
                )
        levels.append(dict(**start, variable="growth", period="all", count=n, **e.moment_row(pred["growth"][i], n)))
        actual_zero = (target.profile[cut] == 0).sum(axis=(0, 1))
        for layer in range(11):
            layers.append(
                dict(
                    **start,
                    variable="profile",
                    metric="level",
                    layer=layer + 1,
                    count=n,
                    **e.moment_row(pred["profile"][i, layer], n),
                    target_zero=e.ratio(actual_zero[layer], n),
                    predicted_zero=e.ratio(pred["profile_zero"][i, layer], n),
                    zero_switch=e.ratio(pred["profile_switch"][i, layer], n),
                )
            )
        levels.append(
            dict(
                **start,
                variable="profile",
                period="all",
                count=n * 11,
                **e.moment_row(pred["profile"][i].sum(axis=0), n * 11),
                target_zero=e.ratio(actual_zero.sum(), n * 11),
                predicted_zero=e.ratio(pred["profile_zero"][i].sum(), n * 11),
                zero_switch=e.ratio(pred["profile_switch"][i].sum(), n * 11),
            )
        )
        if "roots" in pred:
            actual, modeled = target.roots[cut], pred["roots"][cut]
            error = modeled - actual
            missing = (actual > 0) & (modeled == 0)
            extra = (actual == 0) & (modeled > 0)
            levels.append(
                dict(
                    **start,
                    variable="roots",
                    period="all",
                    count=error.size,
                    **e.metric_row(error),
                    root_support_miss=float((missing | extra).any(axis=1).mean()),
                    root_missing=float(missing.sum(axis=1).mean()),
                    root_extra=float(extra.sum(axis=1).mean()),
                    root_tv=float(abs(error).sum(axis=1).mean() / 2),
                )
            )
            for layer in range(11):
                layers.append(
                    dict(
                        **start,
                        variable="roots",
                        metric="level",
                        layer=layer + 1,
                        count=len(error),
                        **e.metric_row(error[:, layer]),
                        target_zero=float((actual[:, layer] == 0).mean()),
                        predicted_zero=float((modeled[:, layer] == 0).mean()),
                        zero_switch=float((missing[:, layer] | extra[:, layer]).mean()),
                    )
                )
    return levels, layers


def change_rows(key, target, pred, target_base, pred_base, light):
    rows, layers = [], []
    for variable in ("h", "dq", "transpir"):
        if variable not in pred:
            continue
        values = e.change_rows(
            dict(**key, variable=variable),
            getattr(target, variable),
            pred[variable],
            getattr(target_base, variable),
            pred_base[variable],
            light,
        )
        for row in values:
            row["same_direction"] = (
                float(np.sign(row["physical"]) == np.sign(row["predicted"])) if row["count"] else None
            )
        rows.extend(values)
    require("profile_response" in pred, "complete base/arm profile moments")
    for i, (window, cut) in enumerate(c.WINDOWS.items()):
        n = target.h[cut].size
        values = pred["profile_response"][i]
        for layer in range(11):
            moments = dict(zip(scale.MOMENTS, (values[layer] / n).tolist(), strict=True))
            layers.append(
                dict(**key, window=window, metric="response", variable="profile", layer=layer + 1, count=n, **moments)
            )
        moments = dict(zip(scale.MOMENTS, (values.sum(axis=0) / (n * 11)).tolist(), strict=True))
        rows.append(dict(**key, window=window, variable="profile", period="all", count=n * 11, **moments))
    return rows, layers


def temporal_rows(key, target, pred, light, level, changes, target_base=None, pred_base=None):
    rows = []
    for variable in PROCESSES:
        for metric in ("level", "response") if target_base is not None else ("level",):
            a, p = getattr(target, variable), pred[variable]
            if metric == "response":
                a = a - getattr(target_base, variable)
                p = p - pred_base[variable]
            for segment, cut in c.WINDOWS.items():
                part = scale.multiscale(
                    dict(**key, segment=segment, metric=metric), variable, a[cut], p[cut], light[cut]
                )
                reference = level if metric == "level" else changes
                reference = next(
                    r for r in reference if (r["variable"], r["window"], r["period"]) == (variable, segment, "lit")
                )
                np.testing.assert_allclose(
                    part[0]["error_abs"], reference["mae" if metric == "level" else "error_abs"], atol=1e-12, rtol=1e-11
                )
                require(part[0]["steps"] == reference["count"], "B11 scale denominator")
                for row in part:
                    row["scale"] = row.pop("window")
                    row["count"] = row.pop("steps")
                    row["same_direction"] = float(np.sign(row["physical"]) == np.sign(row["predicted"]))
                    rows.append(row)
    return rows


def station_scores(levels, changes, complete):
    scores = defaultdict(dict)
    for rows, field in ((levels, "level"), (changes, "response")):
        for row in rows:
            mode, seed, site = (row[k] for k in ("mode", "seed", "site"))
            if row["variable"] not in PROCESSES or row["period"] != "lit" or site not in complete[mode, seed, "free"]:
                continue
            key = (row["variable"], mode, seed, "free", row["window"], site)
            item = scores[key]
            item.setdefault(field, {})[row["arm"]] = row["mae" if field == "level" else "error_abs"]
            if field == "response":
                item.setdefault("zero_response", {})[row["arm"]] = row["physical_abs"]
    result = {}
    for key, item in scores.items():
        require(
            set(item) == {"level", "response", "zero_response"}
            and set(item["level"]) == set(b.ARMS)
            and set(item["response"]) == set(b.ARMS[1:]),
            "B11 primary arm denominator",
        )
        if all(v is not None for part in item.values() for v in part.values()):
            result[key] = {name: mean(arms.values()) for name, arms in item.items()}
    return result


def comparisons(primary, expected=58, minimum=30):
    pairs = []
    for variable in PROCESSES:
        scores = {key[1:]: v for key, v in primary.items() if key[0] == variable}
        for seed in b.SEEDS:
            for window in c.WINDOWS:
                for mode, ref in CONTRASTS:
                    for metric in ("level", "response"):
                        pairs.append(
                            dict(
                                variable=variable,
                                **b8.pair(scores, mode, seed, "free", ref, "free", window, metric, expected, minimum),
                            )
                        )
                for mode in MODES:
                    pairs.append(
                        dict(
                            variable=variable,
                            **b8.pair(
                                scores,
                                mode,
                                seed,
                                "free",
                                "zero_response",
                                "none",
                                window,
                                "response",
                                expected,
                                minimum,
                            ),
                        )
                    )
    return pairs


def interactions(primary):
    rows = []
    for variable in PROCESSES:
        for seed in b.SEEDS:
            for window in c.WINDOWS:
                for metric in ("level", "response"):
                    items = {
                        m: {
                            k[-1]: v[metric] for k, v in primary.items() if k[:5] == (variable, m, seed, "free", window)
                        }
                        for m in c.MODES
                    }
                    common = sorted(set.intersection(*(set(x) for x in items.values())))
                    values = [
                        (items["joint"][s] - items["response"][s]) - (items["signal"][s] - items["plain"][s])
                        for s in common
                    ]
                    rows.append(
                        dict(
                            variable=variable,
                            seed=seed,
                            window=window,
                            metric=metric,
                            planned=58,
                            common=len(common),
                            interaction=mean(values) if values else None,
                            negative=sum(v < 0 for v in values),
                            positive=sum(v > 0 for v in values),
                            equal=sum(v == 0 for v in values),
                        )
                    )
    return rows


def decisions(pairs):
    def stable(variable, mode, ref):
        selected = [
            r for r in pairs if (r["variable"], r["mode"], r["reference"], r["window"]) == (variable, mode, ref, "late")
        ]
        metrics = ("response",) if ref == "zero_response" else ("level", "response")
        require(
            len(selected) == 2 * len(metrics)
            and {(r["seed"], r["metric"]) for r in selected} == {(s, m) for s in b.SEEDS for m in metrics},
            "B11 registered decision rows",
        )
        return all(r["passed"] for r in selected)

    result = {}
    for field in PROCESSES:
        gains = {f"{m}_vs_{r}": stable(field, m, r) for m, r in CONTRASTS}
        result[field] = dict(
            stable=gains,
            better_zero={m: stable(field, m, "zero_response") for m in MODES},
            eligible=gains["joint_vs_old"],
        )
    return dict(processes=result, selected_for_carbon_feedback=[k for k, v in result.items() if v["eligible"]])


def old_reference(folder, digest, roster):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(
        r["archive"] == digest
        and r["protocol"] == e.PROTOCOL
        and r["gate"]["teacher_replay"]
        and r["source"] == scripts((*e.source_files(), "bridge_soil_report")),
        "B8 baseline reference",
    )
    path = folder / "BRIDGE_SOIL_EVAL_SITES.tsv"
    b8.audit.checked(path, r["files"]["sites"]["sha"])
    scores = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["mode"] != "old":
                continue
            k = ("h", "old", int(row["seed"]), row["condition"], row["window"], row["site"])
            require(k not in scores, "duplicate old B8 station score")
            scores[k] = {f: float(row[f]) for f in ("level", "response", "zero_response")}
    require(
        set(scores) == {("h", "old", s, "free", w, site) for s in b.SEEDS for w in c.WINDOWS for site in roster},
        "B8 reference coverage",
    )
    return scores, seal["run"]


def gs_rows(seed, site, x, proof):
    """First-pass C3 inputs are shared by all four correction models for this seed."""
    rows = []
    for i, arm in enumerate(b.ARMS):
        gs = x.first.gs[:, i]
        require(gs.shape == (b.N_DAYS, 48) and gs.dtype == np.float64 and np.isfinite(gs).all(), "B11 gs cache")
        for window, cut in c.WINDOWS.items():
            values = gs[cut]
            transformed = np.arctan(values / 0.25)
            derivative = 4 / (1 + (values / 0.25) ** 2)
            row = dict(
                seed=seed,
                site=site,
                arm=arm,
                window=window,
                count=values.size,
                minimum=float(values.min()),
                maximum=float(values.max()),
                negative=int((values < 0).sum()),
                zeros=int((values == 0).sum()),
                transformed_min=float(transformed.min()),
                transformed_max=float(transformed.max()),
                derivative_min=float(derivative.min()),
                derivative_max=float(derivative.max()),
                **{f"above_{k}": int((abs(values) > k).sum()) for k in (1, 100, 10000, 1000000)},
            )
            require(np.isfinite(derivative).all() and np.isfinite(transformed).all(), "B11 gs feature")
            if window == "full":
                saved = proof["arms"][arm]["seeds"][str(seed)]["gs"]
                require(
                    saved["steps"] == row["count"]
                    and all(saved[k] == row[k] for k in ("negative", "zeros"))
                    and all(saved["above"][str(k)] == row[f"above_{k}"] for k in (1, 100, 10000, 1000000)),
                    "cached gs counts",
                )
                np.testing.assert_allclose(
                    [saved["minimum"], saved["maximum"]], [row["minimum"], row["maximum"]], atol=0, rtol=0
                )
            rows.append(row)
    return rows


def gs_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["window"]].append(row)
    return [
        dict(
            seed=seed,
            window=window,
            sites=len({x["site"] for x in part}),
            arms=len(part),
            **{
                k: sum(x[k] for x in part)
                for k in ("count", "negative", "zeros", "above_1", "above_100", "above_10000", "above_1000000")
            },
            **{k: min(x[k] for x in part) for k in ("minimum", "transformed_min", "derivative_min")},
            **{k: max(x[k] for x in part) for k in ("maximum", "transformed_max", "derivative_max")},
        )
        for (seed, window), part in groups.items()
    ]


class Stream:
    def __init__(self, folder, name, fields):
        self.path = folder / (name + ".tsv")
        self.file = self.path.open("x", encoding="utf8", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fields, delimiter="\t", lineterminator="\n")
        self.writer.writeheader()
        self.count = 0

    def add(self, rows):
        for row in rows:
            self.writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
        self.count += len(rows)

    def close(self):
        self.file.close()
        return dict(count=self.count, sha=sha(self.path))


class StationSummary:
    """Consume one site's rows at a time and preserve equal-station means."""

    def __init__(self, dimensions, measures):
        self.dimensions, self.measures = dimensions, measures
        self.groups = {}

    def add(self, rows, scope):
        for row in b8.group_rows(rows, self.dimensions, self.measures):
            key = (scope, *(row[k] for k in (*self.dimensions, "arm")))
            if key not in self.groups:
                self.groups[key] = dict(
                    scope=scope,
                    **{k: row[k] for k in (*self.dimensions, "arm")},
                    **{k: 0 for k in ("sites", "rows", "count")},
                    **{m: 0.0 for m in self.measures},
                    **{m + suffix: 0 for m in self.measures for suffix in ("_sites", "_rows")},
                )
            dest = self.groups[key]
            for k in ("sites", "rows", "count", *(m + s for m in self.measures for s in ("_sites", "_rows"))):
                dest[k] += row[k]
            for k in self.measures:
                if row[k] is not None:
                    dest[k] += row[k]

    def rows(self):
        return [
            dict(row, **{k: row[k] / row[k + "_sites"] if row[k + "_sites"] else None for k in self.measures})
            for row in self.groups.values()
        ]


KEY = ("mode", "seed", "condition", "site", "arm")
COMMON = ("mode", "seed", "condition", "window")
TABLES = {
    "levels": (
        (*KEY, "window", "variable", "period", "count", *LEVEL_FIELDS),
        (*COMMON, "variable", "period"),
        LEVEL_FIELDS,
    ),
    "layers": (
        (*KEY, "window", "variable", "metric", "layer", "count", *LAYER_FIELDS),
        (*COMMON, "variable", "metric", "layer"),
        LAYER_FIELDS,
    ),
    "responses": (
        (*KEY, "window", "variable", "period", "count", *CHANGE_FIELDS),
        (*COMMON, "variable", "period"),
        CHANGE_FIELDS,
    ),
    "scales": (
        (*KEY, "segment", "metric", "variable", "scale", "count", *SCALE_FIELDS),
        ("mode", "seed", "condition", "segment", "metric", "variable", "scale"),
        SCALE_FIELDS,
    ),
}
RAW_NAMES = dict(levels="level_entries", layers="layer_entries", responses="response_entries", scales="scale_entries")


def read_jobs(args, physical, digest, proposal_digest):
    from . import bridge_conductance_fit as fit

    jobs, attempts, tickets = {}, [], {}
    for mode in c.MODES:
        for seed in c.SEEDS:
            folder = args.input / mode / str(seed)
            r, proof = c.sealed(folder)
            meta, fit_digest = fit.verified(args.root, mode, seed)
            require(
                (r["mode"], r["seed"]) == (mode, seed)
                and not r["pilot"]
                and r["archive"] == meta["archive"] == digest
                and r["proposal"] == meta["proposal"] == proposal_digest
                and r["sites"] == physical["sites"]
                and r["runtime"] == physical["runtime"]
                and r["checkpoint"] == dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
                "B11 evaluation/fit provenance",
            )
            jobs[mode, seed] = (folder, r, proof)
            successes = failures = 0
            for site in physical["sites"]:
                original = physical["receipts"][site]
                ticket = read_json(folder / site / "site.json", r["receipts"][site])
                require(
                    ticket["site"] == site
                    and ticket["case"] == original["case"]
                    and ticket["teacher"] == original["report"]
                    and ticket["reference"] == original["reference"]
                    and tuple(ticket["arms"]) == b.ARMS,
                    "B11 site/arm roster",
                )
                tickets[mode, seed, site] = ticket
                for arm, a in ticket["arms"].items():
                    require(
                        a["status"] in ("ok", "failed") and (a["status"] == "ok" or a.get("reason")),
                        "B11 attempt status",
                    )
                    successes += a["status"] == "ok"
                    failures += a["status"] == "failed"
                    attempts.append(
                        dict(
                            mode=mode,
                            seed=seed,
                            condition="free",
                            site=site,
                            arm=arm,
                            status=a["status"],
                            reason=a.get("reason"),
                            cpu_s=a.get("cpu_s"),
                            wall_s=a.get("wall_s"),
                        )
                    )
            require((successes, failures) == (r["successes"], r["failures"]), "B11 job attempt counts")
    for seed in c.SEEDS:
        for site in physical["sites"]:
            attempts.extend(
                dict(mode="old", seed=seed, condition="free", site=site, arm=a, status="ok") for a in b.ARMS
            )
    require(len(attempts) == len(MODES) * 2 * b.N_SITES * len(b.ARMS), "B11 full attempt denominator")
    return jobs, tickets, attempts


def site_rows(site, seed, x, y, light, jobs, tickets):
    rows = {k: [] for k in TABLES}
    controls = []
    targets = {arm: b.Target(*(v[:, i] for v in y)) for i, arm in enumerate(b.ARMS)}
    for mode in MODES:
        base = base_profile = None
        for i, arm in enumerate(b.ARMS):
            key = dict(mode=mode, seed=seed, condition="free", site=site, arm=arm)
            target = targets[arm]
            if mode == "old":
                first = b.First(*(v[:, i] for v in x.first))
                pred, profile = old_packet(first, target, base_profile, targets["base"])
                if i == 0:
                    base_profile = profile
            else:
                a = tickets[mode, seed, site]["arms"][arm]
                if a["status"] != "ok":
                    continue
                controls.extend(controls_for(key, a["checks"], b.MODES[mode][0]))
                pred = checked_packet(
                    jobs[mode, seed][0] / site, a["raw"], target, x.reset, i != 0 and base is not None, targets["base"]
                )
            level, layers = level_rows(key, target, pred, light)
            rows["levels"].extend(level)
            rows["layers"].extend(layers)
            changes = []
            if i == 0:
                base = pred
            elif base is not None:
                changes, layer_change = change_rows(key, target, pred, targets["base"], base, light)
                rows["responses"].extend(changes)
                rows["layers"].extend(layer_change)
            rows["scales"].extend(
                temporal_rows(
                    key,
                    target,
                    pred,
                    light,
                    level,
                    changes,
                    targets["base"] if i and base is not None else None,
                    base if i else None,
                )
            )
    return rows, controls


def run(args):
    from . import bridge_conductance_cache as cache
    from . import bridge_conductance_fit as fit

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    code = scripts(
        tuple(dict.fromkeys((*c.source_files(), "bridge_soil_report", "bridge_humidity", "bridge_conductance_report")))
    )
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B11 report runtime")
    require(args.output.resolve().is_relative_to((args.root / fit.BASE).resolve()), "B11 report directory")
    physical, digest = c.archive.sealed(args.archive)
    proposal, proposal_digest = cache.sealed(args.proposal)
    require(
        physical["runtime"] == proposal["runtime"] == ident
        and proposal["archive"] == digest
        and proposal["sites"] == physical["sites"]
        and tuple(proposal["arms"]) == b.ARMS,
        "B11 report cache provenance",
    )
    old_scores, old_digest = old_reference(args.reference, digest, physical["sites"])
    jobs, tickets, attempts = read_jobs(args, physical, digest, proposal_digest)
    complete = b8.complete_sites(attempts)
    common = {seed: set.intersection(*(v for k, v in complete.items() if k[1] == seed)) for seed in c.SEEDS}
    coverage = [
        dict(mode=m, seed=s, condition=condition, planned=b.N_SITES, complete=len(v), common=len(common[s]))
        for (m, s, condition), v in complete.items()
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    streams = {name: Stream(args.output, RAW_NAMES[name], fields) for name, (fields, _, _) in TABLES.items()}
    summaries = {name: StationSummary(dimensions, measures) for name, (_, dimensions, measures) in TABLES.items()}
    primary, controls, conductance = {}, [], []
    stamps = c.input_stamps(args.archive, args.proposal)
    soil = c.archive.arrays(args.archive, physical)
    try:
        for seed in c.SEEDS:
            mapped = cache.arrays(args.proposal, proposal, seed)
            try:
                for i, site in enumerate(physical["sites"]):
                    x, y = b.extract(soil, mapped, i, 0, b.N_DAYS)
                    light = e.next_light(soil["swdown"][i])
                    conductance.extend(gs_rows(seed, site, x, proposal["receipts"][site]))
                    rows, proof = site_rows(site, seed, x, y, light, jobs, tickets)
                    controls.extend(proof)
                    primary.update(station_scores(rows["levels"], rows["responses"], complete))
                    for name, collection in rows.items():
                        streams[name].add(collection)
                        selected = [r for r in collection if site in complete[r["mode"], seed, "free"]]
                        summaries[name].add(selected, "complete")
                        if site in common[seed]:
                            summaries[name].add(selected, "common")
                    del x, y, rows
                    if i % 10 == 9 or i == b.N_SITES - 1:
                        print(seed, i + 1, site, round(process_time() - cpu, 2), flush=True)
            finally:
                c.close_maps(mapped)
    finally:
        c.close_maps(soil)
        files = {RAW_NAMES[name]: stream.close() for name, stream in streams.items()}
    require(set(k for k in primary if k[:2] == ("h", "old")) == set(old_scores), "old B8 supply coverage")
    maximum = 0.0
    for key, saved in old_scores.items():
        seed, site = key[2], key[-1]
        bound = max(v["seeds"][str(seed)]["replay"]["h"] for v in proposal["receipts"][site]["arms"].values())
        require(bound <= 1e-8, "B8 old input replay gate")
        for field, v in saved.items():
            actual = primary[key][field]
            factor = {"level": 1, "response": 2, "zero_response": 0}[field]
            np.testing.assert_allclose(actual, v, atol=1e-13 + factor * bound, rtol=1e-11)
            maximum = max(maximum, abs(actual - v))
    pairs = comparisons(primary)
    gate = decisions(pairs)
    station = [
        dict(zip(("variable", "mode", "seed", "condition", "window", "site"), k, strict=True), **v)
        for k, v in primary.items()
    ]
    files["gs_entries"] = b8.audit.save(args.output / "gs_entries.tsv", conductance)
    table_rows = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        sites=station,
        pairs=pairs,
        interactions=interactions(primary),
        gs=gs_summary(conductance),
        **{name: summary.rows() for name, summary in summaries.items()},
    )
    files.update(
        {
            name: b8.audit.save(args.output / ("BRIDGE_CONDUCTANCE_EVAL_" + name.upper() + ".tsv"), rows)
            for name, rows in table_rows.items()
            if rows
        }
    )
    require(
        scripts(tuple(code)) == code
        and sha(args.archive / "run.json") == digest
        and sha(args.proposal / "run.json") == proposal_digest
        and sha(args.reference / "run.json") == old_digest
        and all(p.stat().st_mtime_ns == v for p, v in stamps.items())
        and all(sha(folder / "run.json") == proof for folder, _, proof in jobs.values()),
        "B11 report sources changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=b.PROTOCOL,
        archive=digest,
        proposal=proposal_digest,
        reference=old_digest,
        old_supply_max_abs=maximum,
        files=files,
        gate=gate,
        jobs={
            f"{m}/{s}": dict(
                report=proof,
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
                peak_private_mib=r["peak_private_mib"],
            )
            for (m, s), (_, r, proof) in jobs.items()
        },
        common={str(s): sorted(v) for s, v in common.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(gate, maximum, result["cpu_s"], result["peak_private_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
