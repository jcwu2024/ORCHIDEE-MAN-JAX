"""Make a local reader for the audited D4 annual biomass series, without any services."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import growth_readback as check

ORDER = ("m48", "m96", "m96-18", "lstm", "lstm-18")
MODES = ("strict", "signed")
METRICS = (("early", "mae"), ("full", "mae"), ("late", "mae"), ("end", "mae"),
           ("late", "annual_growth_mae"), ("late", "net_growth_abs"))


def numbers(scores, key):
    return [[float(scores[(*key, period)][metric + "_" + pool]) for pool in check.POOLS]
            for period, metric in METRICS]


def one_series(rows):
    check.require([int(r["year"]) for r in rows] == list(range(1961, 2011)), "year order")
    result = []
    for prefix in ("ref_", ""):
        xy = np.array([[float(r[prefix + p]) for r in rows] for p in check.POOLS])
        check.require(xy.shape == (2, 50) and np.isfinite(xy).all(), "bad series")
        result.append(xy)
    return result


def pack(coverage, years, averages, scores, members, labels):
    status = {(r["group"], r["mode"], r["model"], r["site"]): r for r in coverage}
    check.require(len(status) == len(coverage), "duplicate status")
    by_site = defaultdict(list)
    for r in years:
        by_site[r["group"], r["mode"], r["model"], r["site"]].append(r)
    check.require(set(by_site) == {k for k, v in status.items() if v["status"] == "ok"}, "trajectory admission")
    site_scores = {(r["group"], r["mode"], r["model"], r["site"], r["period"]): r for r in scores}
    stats = {(r["group"], r["mode"], r["model"], r["period"]): r for r in averages if r["panel"] == "common"}
    data = {}
    for group in dict.fromkeys(r["group"] for r in coverage):
        stations = sorted({s for g, _, _, s in status if g == group})
        for mode in MODES:
            ids = [s for s in stations if all((group, mode, m, s) in by_site for m in labels)]
            check.require(len(ids) > 0, "no paired stations")
            block = dict(sites={}, common=ids, summary={})
            data.setdefault(group, {})[mode] = block
            for s in stations:
                rec = block["sites"][s] = dict(series={}, scores={}, failures={})
                for model in labels:
                    k = (group, mode, model, s)
                    row = status[k]
                    if row["status"] == "reference_failed":
                        rec["physical_failure"] = row["reason"]
                    elif row["status"] == "failed":
                        rec["failures"][model] = {f: row.get(f) for f in
                                                  ("first_failure_clock", "first_invalid_carbon_gpp", "reason")}
                    else:
                        ref, y = one_series(by_site[k])
                        if "ref" in rec["series"]:
                            np.testing.assert_array_equal(ref, rec["series"]["ref"])
                        rec["series"].update(ref=ref.tolist())
                        rec["series"][model] = y.tolist()
                        rec["scores"][model] = numbers(site_scores, k)
                check.require(("physical_failure" not in rec) == ("ref" in rec["series"]), "missing reference")
            for model in labels:
                k = (group, mode, model)
                r = stats[(*k, "late")]
                verified = sorted(v["site"] for v in members
                                  if v["panel"] == "common" and (v["group"], v["mode"], v["model"]) == k)
                check.require(verified == ids and len(ids) == int(r["n"]) and len(stations) == int(r["total"]), "cohort")
                baseline = numbers(stats, k)
                check.close(baseline, np.mean([block["sites"][s]["scores"][model] for s in ids], axis=0), "averages")
                passed = sum(model in rec["scores"] for rec in block["sites"].values())
                check.require(passed == int(r["ok"]), "throughput")
                block["summary"][model] = dict(scores=baseline, ok=passed, total=len(stations),
                                               ref=int(r["reference"]))
    return data


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    audit = check.locked(args.yearly / "audit.json", args.audit)
    info = check.receipt(args.review, audit["report"])
    labels = tuple(k for k in ORDER if k in info["training_evaluations"])
    check.require(info["phase"] == ("d3" if args.d3_preview else "complete"), "report phase")
    check.require(len(labels) == (3 if args.d3_preview else 5), "weight set")

    def rows(name):
        return check.locked(args.review / (name + ".tsv"), info["files"][name]["sha256"])

    years = check.locked(args.yearly / "year_ends.tsv", audit["data"])
    data = pack(rows("coverage"), years, rows("averages"), rows("site_scores"), rows("membership"), labels)
    check.require(len(data) == (2 if args.d3_preview else 3), "group count")
    source = Path(__file__).with_suffix(".html")
    template = source.read_text(encoding="utf8")
    check.require(template.count("__TRAJECTORIES__") == 1, "template slot")
    body = dict(data=data, models=labels, phase=info["phase"], review=audit["report"], audit=args.audit)
    encoded = json.dumps(body, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    args.output.mkdir(parents=True, exist_ok=False)
    html = args.output / "biomass.html"
    html.write_bytes(template.replace("__TRAJECTORIES__", encoded).encode())
    record = dict(cmd=sys.orig_argv, source=check.digest(Path(__file__)), template=check.digest(source),
                  reader=check.digest(Path(check.__file__)), review=audit["report"], audit=args.audit,
                  rows=len(years), accepted=audit["admitted"], file=check.digest(html))
    target = args.output / "run.json"
    target.write_bytes((json.dumps(record, indent=2) + "\n").encode())
    print(check.digest(target), html, record["file"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("yearly", "review", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--d3-preview", action="store_true", help="Use only the three earlier endpoints for interface checks.")
    main(p.parse_args())
