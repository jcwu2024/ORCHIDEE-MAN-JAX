"""Descriptive strata on already scored development sites. No fits, corrections or target-based sample changes."""

import argparse
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean, median, quantiles

from . import replicate_tables as tb
from .delivery_capture import verify

CLIMATE = ("full_temp_C", "full_rain_mm_y", "full_days_lt1_mm")
PERIODS = ("temp_C", "rain_mm_y", "days_lt1_mm")
AGES = ("1995_AGB", "change_AGB")
BINS = ("low", "middle", "high")


def conditions(review):
    """Read the assigned F4 driver's signed summary. No copied or refilled weather."""
    folder = review / "s43-m96-F4"
    record = json.loads((folder / "verified.json").read_bytes())
    rows = tb.read(folder / "eval/release/conditions.tsv", record["tables"]["conditions"])
    verify(len(rows) == 68 and {r["site"] for r in rows} == set(tb.data.plan.DEV), "weather cohort")
    values = {}
    for r in rows:
        s = r["site"]
        if r["unavailable"] == "True":
            verify(s == tb.data.MISSING, "unavailable weather")
            continue
        verify(r["unavailable"] == "False", "weather flag")
        x = {k: float(v) for k, v in r.items() if k not in ("site", "unavailable") and v}
        verify(
            all(isfinite(v) for v in x.values())
            and 0 <= x["full_days_lt1_mm"] <= 365
            and x["full_rain_mm_y"] >= 0
            and 0 < x["full_temp_C"] < 50,
            "climate fields",
        )
        for key in PERIODS:
            verify(
                isclose(x["full_" + key], 0.7 * x["early_" + key] + 0.3 * x["late_" + key], abs_tol=1e-9, rel_tol=0),
                "period mean",
            )
        for ref in tb.REFS:
            for k in ("AGB", "BGB"):
                if ref + "_change_" + k in x:
                    verify(
                        isclose(
                            x[ref + "_change_" + k],
                            x[ref + "_2010_" + k] - x[ref + "_1995_" + k],
                            rel_tol=0,
                            abs_tol=1e-10,
                        ),
                        "late growth",
                    )
        values[s] = x
    verify(
        len(values) == 67 and [sum(ref + "_1995_AGB" in x for x in values.values()) for ref in tb.REFS] == [63, 18],
        "reference counts",
    )
    return values


def classify(v, bounds):
    a, b = bounds
    return BINS[int(v > a) + int(v > b)]


def strata(values, reference):
    strata = {}
    for axis in (*CLIMATE, *(reference + "_" + k for k in AGES)):
        v = {s: r[axis] for s, r in values.items() if axis in r}
        cut = quantiles(v.values(), n=3, method="inclusive")
        strata[axis] = dict(cuts=cut, groups={s: classify(x, cut) for s, x in v.items()})
    strata["soil"] = dict(cuts=[], groups={s: str(tb.data.plan.SITES[s]) for s in values})
    return strata


def describe(x):
    """Mean across seed-specific absolute errors per site before summarizing across sites."""
    if not x:
        return dict()
    largest = max(sorted(x), key=lambda s: x[s][0])
    residual = [v[0] for s, v in x.items() if s != largest]
    scale = fsum(abs(y) for _, _, y in x.values())
    total = fsum(v for v, _, _ in x.values())
    return dict(
        mae=fmean(v for v, _, _ in x.values()),
        bias=fmean(v for _, v, _ in x.values()),
        median_abs=median(v for v, _, _ in x.values()),
        under=sum(v < 0 for _, v, _ in x.values()),
        mean_reference=fmean(v for _, _, v in x.values()),
        absolute_ratio=total / scale if scale else None,
        largest=largest,
        largest_mae=x[largest][0],
        largest_share=x[largest][0] / total if total else None,
        without_largest=fmean(residual) if residual else None,
    )


def check_targets(panels, values):
    """Each successful forecast is identical across reference ledgers, even if its errors differ."""
    for gate in tb.GATES:
        for name, compact in panels["compact", gate].items():
            native = panels["native", gate][name]
            for s, weather in values.items():
                for ref, d in (("compact", compact), ("native", native)):
                    for tag in ("1995", "2010", "change"):
                        for stock in ("AGB", "BGB"):
                            verify((f"{ref}_{tag}_{stock}" in weather) == d[s]["observed"], "reference membership")
                if not compact[s]["both"] or not compact[s]["ok"]:
                    continue
                for stock in ("AGB", "BGB"):
                    for period, field in (("change", "late_net_bias"), ("2010", "end_bias")):
                        k = f"{field}_{stock}"
                        y = [
                            weather[f"{ref}_{period}_{stock}"] + d[s]["values"][k]
                            for ref, d in (("compact", compact), ("native", native))
                        ]
                        verify(isclose(*y, rel_tol=1e-12, abs_tol=1e-8), "inconsistent signed residuals")


def make(rows, values):
    panels = tb.panel_index(rows)
    check_targets(panels, values)
    totals, sites, cuts = [], [], {}
    for ref in tb.REFS:
        bins = strata(values, ref)
        cuts[ref] = {k: d["cuts"] for k, d in bins.items()}
        for mode in tb.GATES:
            panel = panels[ref, mode]
            for label, seeds, key in (("F5", (43,), "F5"), ("initF3", tb.SEEDS, "F3")):
                models = [f"s{n}-{arm}-{key}" for n in seeds for arm in tb.ARMS]
                if not set(models) <= panel.keys():
                    continue
                shared = sorted(s for s in values if all(panel[m][s]["values"] for m in models))
                for arm in tb.ARMS:
                    members = [f"s{n}-{arm}-{key}" for n in seeds]
                    for stock in ("AGB", "BGB"):
                        group = dict(
                            reference=ref,
                            mode=mode,
                            scope=label,
                            arm=arm,
                            stock=stock,
                            seeds=",".join(map(str, seeds)),
                            common=len(shared),
                        )
                        err = {}
                        for s in shared:
                            parts = [panel[m][s]["values"] for m in members]
                            mae = fmean(p["late_net_abs_" + stock] for p in parts)
                            bias = fmean(p["late_net_bias_" + stock] for p in parts)
                            target = values[s][f"{ref}_change_{stock}"]
                            err[s] = mae, bias, target
                            sites.append(
                                dict(
                                    **group,
                                    site=s,
                                    soil=tb.data.plan.SITES[s],
                                    reference_change=target,
                                    mean_simulated=target + bias,
                                    mae=mae,
                                    bias=bias,
                                    under_seeds=sum(p["late_net_bias_" + stock] < 0 for p in parts),
                                    stock_mae=fmean(p["mae_" + stock] for p in parts),
                                    **{k: values[s][k] for k in CLIMATE},
                                    initial_1995=values[s][f"{ref}_1995_{stock}"],
                                )
                            )
                        for axis, d in bins.items():
                            for level in sorted(set(d["groups"].values())):
                                cohort = [s for s, v in d["groups"].items() if v == level]
                                chosen = {s: err[s] for s in cohort if s in err}
                                totals.append(
                                    dict(
                                        **group,
                                        axis=axis,
                                        level=level,
                                        sites=len(cohort),
                                        measured=sum(panel[members[0]][s]["observed"] for s in cohort),
                                        n=len(chosen),
                                        failed_runs=sum(not panel[m][s]["ok"] for m in members for s in cohort),
                                        runs=len(cohort) * len(members),
                                        **describe(chosen),
                                    )
                                )
    return totals, sites, cuts


def run(review, summary, dest):
    doc = json.loads((summary / "summary.json").read_bytes())
    verify(doc["protocol"] == tb.plan.PLAN and doc["execution"] == tb.rx.EXECUTION, "source")
    rows = tb.read(summary / "stations.tsv", doc["tables"]["stations"])
    values = conditions(review)
    verify(
        doc["packages"]["s43-m96-F4"]["tables"]["conditions"]
        == tb.pool.digest(review / "s43-m96-F4/eval/release/conditions.tsv"),
        "unbound climate table",
    )
    totals, sites, cuts = make(rows, values)
    dest.mkdir(parents=True)
    pins = {k: tb.save(dest / (k + ".tsv"), v) for k, v in (("groups", totals), ("stations", sites))}
    tb.rx.write_once(
        dest / "source.json",
        dict(
            summary=tb.pool.digest(summary / "summary.json"),
            tables=pins,
            weather=doc["packages"]["s43-m96-F4"]["tables"]["conditions"],
            thresholds=cuts,
        ),
    )
    print(len(values), len(totals), len(sites), cuts["compact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "summary", "dest"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    run(a.review, a.summary, a.dest)
