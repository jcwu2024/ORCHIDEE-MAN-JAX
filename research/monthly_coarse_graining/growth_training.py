"""Relate repeated training windows to long-term physical growth and forecast errors.

This post-hoc analysis reads only registered logs and annual endpoints. It cannot
identify the effect of changing the optimizer, forecast inputs or loss weights.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import growth_readback as check

EXAMPLES = {"293.0-085.0", "301.0-081.0", "305.0-087.0"}


def logs(path, pin):
    record = check.receipt(path, pin)
    steps = [json.loads(r) for r in (path / "history.jsonl").read_bytes().splitlines()]
    data = json.dumps(steps, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    check.require(len(steps) == 702 and hashlib.sha256(data.encode("ascii")).hexdigest()
                  == record["last"]["history"], "training history changed")
    return steps


def balance(steps):
    """Mean over visits to each configuration, then configurations per station."""
    by_site = defaultdict(lambda: defaultdict(list))
    for row in steps:
        _, site, arm = row["key"]
        terms = np.asarray(row["terms"])
        check.require(terms.shape == (15,) and np.isfinite(terms).all(), "training loss terms")
        carb, aux = terms[:5].mean(), terms[5:].mean()
        check.close(row["loss"], carb + aux, "total loss")
        by_site[site][arm].append([carb, aux, (terms[3] + terms[4])/5, terms[10], terms[11]])
    values = []
    for site, arms in by_site.items():
        check.require("base" in arms and len(arms) in (5, 9) and sum(map(len, arms.values())) == 9, "partial training site")
        carb, aux, stock, soil_t, soil_h = np.mean([np.mean(x, 0) for x in arms.values()], axis=0)
        values.append(dict(site=site, configurations=len(arms), original_visits=len(arms["base"]),
                           total=carb+aux, carbon=carb, water=aux, stock_share=stock/(carb+aux) if carb+aux > 0 else 0.,
                           temperature_term=soil_t, moisture_term=soil_h))
    return values


def endpoint_index(x, y):
    """One-pool year-end component of daily_joint.carbon_terms at nominal parameters."""
    check.require(x.shape == y.shape == (50,), "expected all 50 year ends")
    err = x-y
    scale = np.maximum(.25, abs(y[:35]) * .05)
    u = abs(err[:35])/scale
    huber = np.where(u <= 1, .5*u**2, u-.5)
    return dict(
        end_term=huber.mean(), ceiling_1961_65=np.median(1/scale[:5]), ceiling_1981_95=np.median(1/scale[20:]),
        offset=abs(err[34]), late_net=abs(err[-1] - err[34]), early_mae=abs(err[:35]).mean(),
        late_mae=abs(err[35:]).mean(), end=abs(err[-1]),
        train_gain5=abs(np.diff(err[4:35:5])).mean(),
    )


def paired_histories(root, review, arms):
    old = ("m96", "lstm")
    table = []
    for arch in old:
        labels = (arch, arch+"-18") if review["phase"] == "complete" else (arch,)
        for name in labels:
            path = root / check.BASE / arch / "joint-01"
            if name != arch:
                path, = [p for p in (root / check.D4 / arch).glob("fit-??") if (p / "complete.json").is_file()]
            steps = logs(path, review["endpoints"][name]["report"])
            seen = {(r["key"][1], r["key"][2]) for r in steps}
            check.require(len(steps) == 702 and seen == arms, "unequal configuration coverage")
            values = balance(steps)
            check.require(len(values) == 78, "training roster")
            clipped = [int(r["grad_norm"] > 1) for r in steps]
            for row in values:
                ii = [i for i, r in enumerate(steps) if r["key"][1] == row["site"]]
                table.append(dict(model=name, **row, clipped=sum(clipped[i] for i in ii),
                                  raw_total=np.mean([steps[i]["loss"] for i in ii])))
    return table


def stratified(years, labels, physical):
    """Use the same long-site intersection for each entrance and model."""
    q = defaultdict(list)
    for r in years:
        if r["group"] == "long":
            q[r["mode"], r["model"], r["site"]].append(r)
    by_site, summary = [], []
    for mode in ("strict", "signed"):
        sites = [s for s in physical if all((mode, k, s) in q for k in labels)]
        for model in labels:
            for pool in check.POOLS:
                rows = []
                stamp = dict(mode=mode, model=model, pool=pool)
                for s in sites:
                    seq = q[mode, model, s]
                    check.require([int(r["year"]) for r in seq] == list(range(1961, 2011)), "year order")
                    x, y = [np.array([float(r[k]) for r in seq]) for k in (pool, "ref_"+pool)]
                    tgt = physical[s]
                    check.close([sum(float(seq[i]["ref_"+v]) for v in check.POOLS) for i in (34, 49)],
                                [float(tgt[k]) for k in ("total1995", "total2010")], "nominal history")
                    row = endpoint_index(x, y)
                    rows.append(row)
                    by_site.append(dict(**stamp, site=s, **row))
                for panel, subset in (("common", sites), ("others", [s for s in sites if s not in EXAMPLES])):
                    for key in ("all", "above_site", "within_site"):
                        keep = [i for i, s in enumerate(sites) if s in subset
                                and (key == "all" or (physical[s]["above_site"] == "True") == (key == "above_site"))]
                        if not keep:
                            continue
                        entry = dict(**stamp, panel=panel, stratum=key, n=len(keep))
                        for name in rows[0]:
                            v = [rows[i][name] for i in keep]
                            entry["mean_"+name] = np.mean(v)
                            entry["median_"+name] = np.median(v)
                        if key == "all":
                            for name in ("end_term", "offset", "train_gain5"):
                                for target in ("late_mae", "late_net"):
                                    u, v = [[rows[i][k] for i in keep] for k in (name, target)]
                                    entry["rho_"+name+"_"+target] = spearmanr(u, v).statistic
                        summary.append(entry)
    return by_site, summary


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(sha256=check.digest(path), rows=len(rows))


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    info = check.locked(args.yearly / "audit.json", args.audit)
    review = check.receipt(args.review, info["report"])
    years = check.locked(args.yearly / "year_ends.tsv", info["data"])
    exposure = check.locked(args.exposure / "run.json", args.census)

    def get(name):
        return check.locked(args.exposure / (name+".tsv"), exposure["files"][name]["sha256"])

    site = {x["site"]: x for x in get("sites")}
    arms = {(x["site"], x["arm"]) for x in get("arms")}
    check.require(len(arms) == 470 and set(review["selection"]["long"]) == set(site), "training sites")
    table = paired_histories(args.root, review, arms)
    rows, groups = stratified(years, review["training_evaluations"], site)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: write(args.output / (k+".tsv"), v) for k, v in
             (("visits", table), ("stations", rows), ("groups", groups))}
    receipt = dict(cmd=sys.orig_argv, audit=args.audit, exposure=args.census, report=info["report"],
                   script=check.digest(Path(__file__)), helper=check.digest(Path(check.__file__)), files=files)
    target = args.output / "run.json"
    target.write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    print(check.digest(target), files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "review", "yearly", "exposure", "output"):
        parser.add_argument("--"+k, type=Path, required=True)
    for k in ("audit", "census"):
        parser.add_argument("--"+k, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    main(args)
