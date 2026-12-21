"""Descriptive reductions of sealed A2/A5 results, preserving the two kinds of evidence."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean, median
from time import perf_counter, process_time

from . import batch_summary as source
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write

TABLES = ("pairs", "decisions", "forecast", "windows", "annual")
STRATA = (
    ("more", "core29", "new", 12),
    ("more", "expanded", "new", 12),
    ("extended", "expanded", "prior", 4),
    ("extended", "expanded", "new", 8),
)
STOCKS = ("AGB", "BGB")


def read(folder):
    record, receipt = source.review.weak_directions.complete_report(folder)
    verify(
        record["protocol"] == source.review.parents.PLAN_SHA
        and record["source"] == source.scripts(source.SOURCES)
        and record["counts"]["work"] == 60,
        "different summary inputs",
    )
    seal = source.review.fit.replay.read(folder / "complete.json")
    tables = {}
    for name in TABLES:
        path = folder / (name + ".tsv")
        verify(sha(path) == seal[name], f"changed {name}")
        with path.open(encoding="utf8", newline="") as f:
            tables[name] = list(csv.DictReader(f, delimiter="\t"))
        verify(len(tables[name]) == record["counts"][name], f"missing {name}")
    return tables, record, receipt


def flag(row, key):
    verify(row[key] in ("True", "False"), "missing binary field " + key)
    return row[key] == "True"


def cases(table, group, backend):
    mode, task, evidence, n = group
    selected = defaultdict(dict)
    for row in table:
        if row["aggregation"] == "seed" and (row["candidate_mode"], row["task"], row["evidence"], row["backend"]) == (
            *group[:3],
            backend,
        ):
            case = (row["family"], row["seed"])
            verify(
                row["metric"] not in selected[case] and row["reference_mode"] == "short", "duplicate or unpaired run"
            )
            selected[case][row["metric"]] = row
    seeds = ("17",) if evidence == "prior" else ("43", "71") if mode == "extended" else ("17", "43", "71")
    verify(
        len(selected) == n
        and set(selected) == {(f, s) for f in source.compare.FAMILIES for s in seeds}
        and all(set(r) == set(source.compare.METRICS) for r in selected.values()),
        "wrong comparison group",
    )
    return dict(mode=mode, task=task, evidence=evidence, backend=backend), selected


def mean(values):
    return fmean(values) if values else None


def effects(pairs, metric):
    """Model counts describe repeated fits on a fixed panel. Never pool sites as replicates."""
    planned = [v[metric] for v in pairs.values()]
    full = [r for r in planned if int(r["n"]) == int(r["expected"])]
    deltas = [float(r["delta_mean"]) for r in full]
    changes = [float(r["relative_pct"]) for r in full if r["relative_pct"]]
    first = [float(r["before_mean"]) for r in full]
    last = [float(r["after_mean"]) for r in full]
    return dict(
        metric=metric,
        planned=len(planned),
        complete=len(full),
        before=mean(first),
        after=mean(last),
        improved=sum(v < 0 for v in deltas),
        majority_improved=sum(int(r["improved"]) >= (4 if metric in source.compare.DEV_METRICS else 5) for r in full),
        unstable=sum(flag(r, "unstable") for r in full),
        pct_n=len(changes),
        median_pct=median(changes) if changes else None,
        min_pct=min(changes, default=None),
        max_pct=max(changes, default=None),
        dev_n=sum(flag(r, "dev_complete") for r in planned),
        dev_pass=sum(flag(r, "dev_eligible") for r in planned),
        time_n=sum(flag(r, "time_complete") for r in planned),
        time_pass=sum(flag(r, "time_eligible") for r in planned),
        joint_n=sum(flag(r, "dev_complete") and flag(r, "time_complete") for r in planned),
        joint_pass=sum(flag(r, "joint_eligible") for r in planned),
    )


def transfers(table, group, pairs):
    groups = defaultdict(list)
    for r in table:
        if all(r[k] == v for k, v in group.items()):
            groups[r["band"], r["truth"], r["method"]].append(r)
    verify(len(groups) == 16, "decision subgroups")
    for (band, truth, method), rows in groups.items():
        verify(
            len(rows) == len(pairs) and {(r["family"], r["seed"]) for r in rows} == pairs.keys(),
            "missing paired decision",
        )
        totals = {
            k: sum(int(r[k]) for r in rows)
            for k in rows[0]
            if k not in {*group, "experiment", "family", "seed", "band", "truth", "method"}
        }
        if band == "all7":
            verify(
                totals["common"] == sum(int(r["D"]["n"]) for r in pairs.values()) * (1 if truth == "base" else 2),
                "decision comparison differs from D coverage",
            )
        yield dict(**group, band=band, truth=truth, method=method, **totals)


def index(data):
    by_model = defaultdict(lambda: defaultdict(list))
    for name in ("forecast", "windows", "annual"):
        for row in data[name]:
            if name == "windows" and row["period"] != "future24":
                continue
            by_model[source.decision.model(row)][name].append(row)
    return by_model


def paired_sources(index, group, pairs):
    for (family, seed), results in pairs.items():

        def get(mode, family=family, seed=seed):
            return index[(family, group["task"], seed, mode, group["backend"])]

        yield results, get("short"), get(group["mode"])


def channels(index, group, pairs):
    """Only complete pairs. Equal arm, site and fit weights, checked against the main table."""
    for metric in ("A", "B", "D", "T"):
        expected = source.compare.EXPECTED[metric]
        cohort = [
            (r[metric], x, y) for r, x, y in paired_sources(index, group, pairs) if int(r[metric]["n"]) == expected
        ]
        arm_count = {"A": 3, "B": 1, "D": 2, "T": 1}[metric]
        values = defaultdict(list)
        for r, x, y in cohort:
            for side, model in (("before", x), ("after", y)):
                if metric == "T":
                    selected = [v for v in model["windows"] if v["role"] == "main"]
                else:
                    selected = [
                        v
                        for v in model["forecast"]
                        if v["metric"] == ("D" if metric == "D" else "A") and (metric != "B" or v["arm"] == "base")
                    ]
                parts = []
                for channel in source.extract.OBS:
                    raw = [
                        float(v["normalized" if metric == "T" else "value"])
                        for v in selected
                        if v["channel"] == channel
                    ]
                    verify(len(raw) == expected * arm_count, "missing component")
                    values[side, channel].append(fmean(raw))
                    parts.append(fmean(raw))
                verify(
                    isclose(fmean(parts), float(r[side + "_mean"]), abs_tol=1e-12, rel_tol=1e-12), "channel reduction"
                )
        for channel in source.extract.OBS:
            a, b = (mean(values[s, channel]) for s in ("before", "after"))
            yield dict(
                **group,
                metric=metric,
                channel=channel,
                complete=len(cohort),
                sites=expected,
                before=a,
                after=b,
                delta=b - a if cohort else None,
            )


def stocks(index, group, pairs):
    """Keep a constant matched panel through 48 years. Separate 249 from the eight scored sites."""
    years = range(1963, 2011)
    for role, sites in (("main", source.window_long.MAIN), ("additional", (source.window_long.EXTRA,))):
        values = defaultdict(list)
        complete = 0
        for comparisons, left, right in paired_sources(index, group, pairs):

            def get(model, role=role):
                return {(v["site"], int(v["year"])): v for v in model["annual"] if v["role"] == role}

            a, b = get(left), get(right)
            expected = {(s, y) for s in sites for y in years}
            if role == "main":
                verify((set(a) == set(b) == expected) == (int(comparisons["T"]["n"]) == 8), "unmatched annual panel")
            if set(a) != expected or set(b) != expected:
                continue
            complete += 1
            for channel in STOCKS:
                for year in years:
                    for site in sites:
                        x, y = a[site, year], b[site, year]
                        reference = float(x[channel + "_physical"])
                        verify(float(y[channel + "_physical"]) == reference, "different biomass teacher")
                        values[channel, year].append(
                            (
                                reference,
                                float(x[channel + "_predicted"]) - reference,
                                float(y[channel + "_predicted"]) - reference,
                            )
                        )
                if role == "main":
                    for side, i in (("before", 1), ("after", 2)):
                        last = values[channel, 2010][-len(sites) :]
                        verify(
                            isclose(
                                fmean(abs(r[i]) for r in last),
                                float(comparisons[channel][side + "_mean"]),
                                abs_tol=1e-12,
                                rel_tol=1e-12,
                            ),
                            "different endpoint error",
                        )
        for channel in STOCKS:
            for y in years:
                series = values[channel, y]
                verify(len(series) == complete * len(sites), "unequal station weights")
                result = dict(
                    **group,
                    role=role,
                    channel=channel,
                    year=y,
                    complete=complete,
                    sites=len(sites),
                    physical=mean([r[0] for r in series]),
                )
                for side, i in (("before", 1), ("after", 2)):
                    result[side + "_bias"] = mean([r[i] for r in series])
                    result[side + "_mae"] = mean([abs(r[i]) for r in series])
                yield result


def reduce_tables(data):
    out = defaultdict(list)
    models = index(data)
    for group in STRATA:
        for backend in source.BACKENDS:
            header, pairs = cases(data["pairs"], group, backend)
            for metric in source.compare.METRICS:
                out["effects"].append(dict(**header, **effects(pairs, metric)))
            out["transfer"].extend(transfers(data["decisions"], header, pairs))
            out["channels"].extend(channels(models, header, pairs))
            out["biomass"].extend(stocks(models, header, pairs))
    verify(
        {k: len(v) for k, v in out.items()} == dict(effects=48, transfer=128, channels=192, biomass=1536), "report rows"
    )
    return out


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = source.runtime(args)
    ids = source.identity(args)
    source.review.parents.check_runtime(args, ids)
    names = source.SOURCES + ("batch_report",)
    scripts = source.scripts(names)
    data, summary, digest = read(args.summary)
    verify(ident == summary["runtime"], "different summary environment")
    rows = reduce_tables(data)
    verify(source.scripts(names) == scripts and sha(args.summary / "run.json") == digest, "changed summary")
    signatures = source.repeat.scale.export(args.output, rows)
    write(
        args.output / "run.json",
        dict(
            **ids,
            runtime=ident,
            source=scripts,
            summary=digest,
            tables={k: len(v) for k, v in rows.items()},
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        ),
    )
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **signatures))
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "summary", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
