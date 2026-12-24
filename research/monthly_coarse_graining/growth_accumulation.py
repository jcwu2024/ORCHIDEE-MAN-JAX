"""Descriptive split by how much physical biomass accumulated in the last 15 years.

Only the assessment trajectories are read. These flags depend on future physical
states and are never inputs, weights, or selection criteria for any fit.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import growth_readback as read
from . import growth_training as logs

CENSUS = "88e3e5f3b591fb39e3d600980cdb995897799e9df9e21492dde7d698c81e9d5b"


def describe(ref, pred):
    """Station by 16 years (including the previous year-end) by pool."""
    read.require(ref.ndim == 3 and ref.shape[1:] == (16, 2) and ref.shape == pred.shape, "15-year period")
    read.require(np.isfinite(ref).all() and np.isfinite(pred).all() and (ref[:, -1].sum(1) > 0).all(), "physical stocks")
    contribution = 1 - ref[:, 0].sum(1) / ref[:, -1].sum(1)
    e = pred - ref
    net = e[:, -1] - e[:, 0]
    return contribution, dict(
        physical=np.abs(ref[:, -1] - ref[:, 0]), net=np.abs(net), bias=net, offset=np.abs(e[:, 0]),
        path=np.abs(e[:, 1:] - e[:, :1]).mean(1), annual=np.abs(np.diff(e, axis=1)).mean(1),
        stock=np.abs(e[:, 1:]).mean(1), end=np.abs(e[:, -1]),
    )


def aggregate(values, mask):
    """Use ratios of sums for a common group. No division by individual small increments."""
    total = values["net"].sum(0)
    rows = []
    for j, pool in enumerate(read.POOLS):
        x = {k: v[mask, j].mean() for k, v in values.items()}
        den = x["physical"]
        part = values["net"][mask, j]
        rows.append(dict(pool=pool, **x, median_net=np.median(part),
                         fraction_of_error=part.sum()/total[j] if total[j] > 0 else None,
                         net_over_physical=x["net"]/den if den > 0 else None))
    return rows


def compute(annual, membership, exposure):
    seq, panels = defaultdict(list), defaultdict(list)
    for v in annual:
        if v["group"] in ("long", "dev"):
            seq[v["mode"], v["model"], v["site"]].append(v)
    for v in membership:
        if v["group"] in ("long", "dev"):
            panels[v["group"], v["mode"], v["model"], v["panel"]].append(v["site"])
    groups, station_rows = [], []
    for (group, mode, model, panel), sites in panels.items():
        a = [seq[mode, model, site] for site in sites]
        read.require(all([int(r["year"]) for r in rows] == list(range(1961, 2011)) for rows in a), "calendar")
        ref, pred = [np.array([[[float(r[p + k]) for k in read.POOLS] for r in rows] for rows in a])
                     for p in ("ref_", "")]
        for base in (1980, 1995):
            span = slice(base - 1961, base - 1961 + 16)
            ratio, vals = describe(ref[:, span], pred[:, span])
            info = dict(group=group, mode=mode, model=model, panel=panel, start=base, stop=base+15)
            for i, site in enumerate(sites):
                if group == "long" and base == 1995:
                    read.require((ratio[i] > .5) == exposure[site], "exposure split")
                station_rows.append(dict(**info, site=site, share=ratio[i], **{
                    k+"_"+p: v[i, j] for k, v in vals.items() for j, p in enumerate(read.POOLS)}))
            for subset in ("all", "other") if group == "long" else ("all",):
                idx = np.array([s not in logs.EXAMPLES or subset == "all" for s in sites])
                selected = {k: v[idx] for k, v in vals.items()}
                for threshold in (.40, .50, .60):
                    high = ratio[idx] > threshold
                    for above, mask in ((True, high), (False, ~high)):
                        if not mask.any():
                            continue
                        for row in aggregate(selected, mask):
                            groups.append(dict(**info, subset=subset, threshold=threshold, above=above,
                                               total=len(mask), n=int(mask.sum()), **row))
    return station_rows, groups


def main(args):
    audit = read.locked(args.yearly / "audit.json", args.audit)
    report = read.receipt(args.review, audit["report"])
    data = read.locked(args.yearly / "year_ends.tsv", audit["data"])
    panel = read.locked(args.review / "membership.tsv", report["files"]["membership"]["sha256"])
    pin = read.locked(args.exposure / "run.json", CENSUS)["files"]["sites"]["sha256"]
    split = {r["site"]: r["half"] == "True" for r in read.locked(args.exposure / "sites.tsv", pin)}
    rows, group = compute(data, panel, split)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: logs.write(args.output / (k + ".tsv"), v) for k, v in (("sites", rows), ("groups", group))}
    meta = dict(cmd=sys.orig_argv, report=audit["report"], audit=args.audit, census=CENSUS, files=files,
                code=read.digest(Path(__file__)), reader=read.digest(Path(read.__file__)), writer=read.digest(Path(logs.__file__)))
    out = args.output / "run.json"
    out.write_bytes((json.dumps(meta, indent=2, allow_nan=False) + "\n").encode())
    print(read.digest(out), files)


if __name__ == "__main__":
    import psutil

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("yearly", "review", "output", "exposure"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--audit", required=True)
    args = p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    main(args)
