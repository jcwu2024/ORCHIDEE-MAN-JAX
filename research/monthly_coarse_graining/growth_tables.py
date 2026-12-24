"""Portable extracts of the signed D4 review. No grading logic or selection of weights."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from . import growth_readback as read

SCORES = dict(early=("early", "mae"), full=("full", "mae"), late=("late", "mae"), end=("end", "mae"),
              annual=("late", "annual_growth_mae"), net=("late", "net_growth_abs"), physical_late=("late", "ref"),
              physical_end=("end", "ref"))
PAIRS = ("before", "after", "gain", "improved", "worse", "min_loo", "max_loo", "omit_min", "omit_max")


def project(row, names):
    return {field: row.get(field, "") for field in names.split()}


def stock(results):
    if not results:
        return {}
    read.require(set(results) == set(read.WINDOWS), "incomplete periods")
    return {k + "_" + p: results[when][field + "_" + p]
            for k, (when, field) in SCORES.items() for p in read.POOLS}


def collapse(rows, names):
    result = {}
    for r in rows:
        key = tuple(r[k] for k in names.split())
        parts = result.setdefault(key, {})
        read.require(r["period"] not in parts, "duplicate period")
        parts[r["period"]] = r
    return result


def select(rows):
    group_keys = "group mode panel model"
    panel = collapse(rows("averages"), group_keys)
    failures, averages, comparisons, development = [], [], [], []
    for windows in panel.values():
        r = windows["late"]
        meta = project(r, group_keys + " total reference failed ok n")
        averages.append({**meta, **(stock(windows) if int(r["n"]) else {})})
    for r in rows("comparisons"):
        if r["period"] == "late":
            fields = project(r, "group mode panel before after total reference reference_failed before_ok after_ok "
                                "before_failed after_failed paired lost regained metric n both_improved both_worse")
            values = {k + "_" + pool: r.get(k + "_" + pool, "") for pool in read.POOLS for k in PAIRS}
            comparisons.append(dict(**fields, **values, no_worse=r["no_worse"], stable=r["stable"]))
    individual = collapse(rows("site_scores"), "group mode model site")
    coverage = rows("coverage")
    modes = Counter()
    for item in coverage:
        fields = project(item, "group mode model site")
        k = tuple(fields.values())
        valid = item["status"] == "ok"
        read.require(valid == (k in individual), "different site status")
        if not valid:
            failures.append(dict(**fields, **project(item, "status phase last_physical_clock first_failure_clock "
                                                     "first_invalid_carbon_clock first_invalid_carbon_gpp reason")))
        if item["group"] == "dev":
            stats = stock(individual.get(k))
            development.append(dict(**fields, **stats, status=item["status"]))
            modes[item["mode"], item["model"]] += 1
    read.require(all(n == 8 for n in modes.values()), "development roster")
    return dict(METRICS=averages, MATCHED=comparisons, FAILURES=failures, DEVELOPMENT=development,
                RESPONSE=rows("response"))


def main(args):
    info = read.locked(args.yearly / "audit.json", args.audit)
    report = read.receipt(args.review, info["report"])

    def rows(k):
        spec = report["files"][k]
        t = read.locked(args.review / (k + ".tsv"), spec["sha256"])
        read.require(len(t) == spec["rows"], "table count")
        return t

    tables = select(rows)
    if report["phase"] == "complete":
        read.require(len(tables["DEVELOPMENT"]) == 80, "development registrations")
    args.output.mkdir(parents=True, exist_ok=False)
    emitted = {}
    for name, data in tables.items():
        if not data:
            continue
        tail = {"DEVELOPMENT": "status", "FAILURES": "reason"}.get(name, next(reversed(data[0])))
        keys = dict.fromkeys(k for r in data for k in r if k != tail)
        keys[tail] = None
        path = args.output / ("GROWTH_" + name + ".tsv")
        with path.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        emitted[path.name] = dict(rows=len(data), sha256=read.digest(path))
    result = dict(phase=report["phase"], audit=args.audit, report=info["report"], code=read.digest(Path(__file__)),
                  reader=read.digest(Path(read.__file__)), files=emitted)
    out = args.output / "index.json"
    out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(read.digest(out), emitted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "yearly", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--audit", required=True)
    args = p.parse_args()
    main(args)
