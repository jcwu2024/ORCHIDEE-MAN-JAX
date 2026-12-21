"""Post-hoc stock and growth diagnostics on the same 48-year forecasts as the A7 figures.

Keep the frozen scores unchanged. Signed errors use hybrid minus physical stock.
Every statistic is computed within a site before any pooling across fitted networks.
"""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

FAMILIES = ("m48", "m96", "attention", "timescale")
SEEDS = ("43", "71")
MODES = ("short", "more", "extended")
ENTRIES = ("strict", "signed")
STOCKS = ("AGB", "BGB")
YEARS = tuple(range(1963, 2011))
FUTURE = tuple(range(1987, 2011))


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def errors(series):
    """Use end-1986 for the first 1987 increment. No reset or adjustment to the trajectory."""
    require(set(series) == set(YEARS), "incomplete years")
    require(all(isfinite(x) for pair in series.values() for x in pair), "non-finite stock")
    e = {y: h - p for y, (p, h) in series.items()}
    increments = [abs((series[y][1] - series[y - 1][1]) - (series[y][0] - series[y - 1][0])) for y in FUTURE]
    net = (series[2010][1] - series[1986][1]) - (series[2010][0] - series[1986][0])
    require(isclose(e[1986] + net, e[2010], rel_tol=1e-12, abs_tol=1e-12), "stock identity")
    return dict(
        start_error=e[1986],
        end_error=e[2010],
        net_error=net,
        annual_change_mae=fmean(increments),
        stock_mae=fmean(abs(e[y]) for y in FUTURE),
        physical_net=series[2010][0] - series[1986][0],
        physical_annual_abs=fmean(abs(series[y][0] - series[y - 1][0]) for y in FUTURE),
        physical_stock=fmean(series[y][0] for y in FUTURE),
    )


def selected(table):
    for r in table:
        if r["task"] == "expanded" and r["role"] == "main" and r["seed"] in SEEDS:
            yield (r["backend"], r["family"], r["seed"], r["mode"], r["site"]), r


def reduce_growth(annual, endpoints, main):
    """Keep failed rows, station-level matches and the stricter full eight-site matches."""
    require(len(set(main)) == len(main) == 8, "eight sites required")
    states = {}
    for key, r in selected(endpoints):
        require(key not in states and r["status"] in ("ok", "failed"), "invalid endpoint")
        states[key] = r
    require(set(states) == set(product(ENTRIES, FAMILIES, SEEDS, MODES, main)), "incomplete grid")
    reference = {}
    values = defaultdict(dict)
    for key, r in selected(annual):
        y = int(r["year"])
        require(key in states and states[key]["status"] == "ok", "unavailable trajectory")
        for k in STOCKS:
            p, h = (float(r[k + "_" + v]) for v in ("physical", "predicted"))
            require(reference.setdefault((key[-1], y, k), p) == p, "different physical stock")
            data = values[key, k]
            require(y not in data, "duplicate year")
            data[y] = (p, h)
    rows = []
    for group in product(ENTRIES, FAMILIES, SEEDS):
        matched = {s: all(states[(*group, m, s)]["status"] == "ok" for m in MODES) for s in main}
        for mode, site, k in product(MODES, main, STOCKS):
            key = (*group, mode, site)
            state = states[key]
            stats = {}
            if state["status"] == "ok":
                stats = errors(values[key, k])
                require(
                    isclose(stats["end_error"], float(state[k + "_error"]), abs_tol=1e-12, rel_tol=1e-12),
                    "endpoint mismatch",
                )
            rows.append(
                dict(
                    backend=group[0],
                    family=group[1],
                    seed=group[2],
                    mode=mode,
                    site=site,
                    channel=k,
                    status=state["status"],
                    site_matched=matched[site],
                    panel_complete=all(matched.values()),
                    **stats,
                )
            )
    return rows


def read(folder):
    seal = json.loads((folder / "complete.json").read_bytes())
    run = (folder / "run.json").read_bytes()
    require(sha256(run).hexdigest() == seal["run"], "changed run")
    metadata = json.loads(run)
    require(metadata["counts"]["work"] == 60, "unfinished batch")
    tables = {}
    for name in ("annual", "endpoints"):
        path = folder / (name + ".tsv")
        require(sha256(path.read_bytes()).hexdigest() == seal[name], "changed " + name)
        with path.open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f, delimiter="\t"))
        require(len(records) == metadata["counts"][name], "row count")
        tables[name] = records
    return reduce_growth(**tables, main=metadata["main"]), seal["run"]


def save(rows, digest, output):
    require(any(r["status"] == "ok" for r in rows), "no predictions")
    fields = list(next(r for r in rows if r["status"] == "ok"))
    with output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*fields, "summary_sha256"], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(**r, summary_sha256=digest))
    print(len(rows), sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(*read(args.summary), args.output)
