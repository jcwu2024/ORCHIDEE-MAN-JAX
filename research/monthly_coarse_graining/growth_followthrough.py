"""Describe how changes in standing biomass relate to subsequent growth.

Uses the independently verified yearly series and the same comparisons as
growth_review. The arithmetic is descriptive and does not re-initialize or
rerun a trajectory. Error compensation is not a process intervention.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import growth_readback as read
from .growth_training import write

FLUX = ("GPP", "resp_maint", "resp_growth", "NPP")
WATER = ("humrel", "shumdiag", "stempdiag", "qsurf")
NAMES = ("offset", "path", "cancellation", "stock", "net", "annual")


def components(e):
    """Signed forecast errors, 1995 through 2010, shape (16, 2)."""
    read.require(e.shape == (16, 2) and np.isfinite(e).all(), "1995–2010 errors")
    offset = np.abs(e[0])
    path = np.abs(e[1:] - e[0])
    stock = np.abs(e[1:])
    cancel = 2 * np.minimum(offset, path) * (e[0] * (e[1:] - e[0]) < 0)
    read.close(offset + path - cancel, stock, "late accumulation identity")
    return np.stack((offset, path.mean(0), cancel.mean(0), stock.mean(0),
                     path[-1], np.abs(np.diff(e, axis=0)).mean(0)))


def station(rows, score):
    read.require([int(r["year"]) for r in rows] == list(range(1961, 2011)), "annual order")
    e = np.array([[float(r[k]) - float(r["ref_" + k]) for k in read.POOLS] for r in rows[34:]])
    terms = components(e)
    for x, key in zip(terms[[0, 3, 4, 5]], ("start_bias", "mae", "net_growth_abs", "annual_growth_mae"), strict=True):
        read.close(x, [abs(float(score[key + "_" + k])) for k in read.POOLS], "stock metrics")
    return terms


def contrast(before, after):
    """Compare the same complete stations. The third term is positive for *more* cancellation."""
    read.require(before.shape == after.shape and before.shape[1:] == (6, 2) and len(before), "paired stock terms")
    changes = before - after
    changes[:, 2] *= -1
    read.close(changes[:, :3].sum(axis=1), changes[:, 3], "gain identity")
    rows = []
    for j, pool in enumerate(read.POOLS):
        row = dict(pool=pool)
        for idx, key in enumerate(NAMES):
            row["before_" + key] = before[:, idx, j].mean()
            row["after_" + key] = after[:, idx, j].mean()
            row["gain_" + key] = changes[:, idx, j].mean()
        better = changes[:, :, j] > read.EPS
        rows.append(dict(**row, stock_and_path=int((better[:, 3] & better[:, 1]).sum()),
                         stock_and_net=int((better[:, 3] & better[:, 4]).sum()),
                         stock_improved_path_worse=int((better[:, 3] & (changes[:, 1, j] < -read.EPS)).sum()),
                         stock_improved_net_worse=int((better[:, 3] & (changes[:, 4, j] < -read.EPS)).sum())))
    return rows, np.all(changes > read.EPS, axis=2)


def processes(rows_a, rows_b, both, group):
    """Per channel count simultaneous improvements. No water supervision on development sites."""
    keys = ["mae_" + k for k in WATER] if group != "dev" else []
    keys += [kind + "_" + k for k in FLUX for kind in ("mae", "persistent")]
    rows = []
    for key in keys:
        x, y = [np.array([float(r[key]) for r in rows]) for rows in (rows_a, rows_b)]
        read.require(np.isfinite([x, y]).all() and len(x) == len(y) == len(both), "process samples")
        improved = x - y > read.EPS
        rows.append(dict(metric=key, before_mean=x.mean(), after_mean=y.mean(), improved=int(improved.sum()),
                         also_stock_both=int((improved & both[:, 3]).sum()),
                         also_net_both=int((improved & both[:, 4]).sum())))
    return rows


def summarize(years, scores, pairs):
    late = {(r["group"], r["mode"], r["model"], r["site"]): r for r in scores if r["period"] == "late"}
    by_key = defaultdict(list)
    for r in years:
        by_key[r["group"], r["mode"], r["model"], r["site"]].append(r)
    read.require(set(by_key) == set(late), "stock and process sites differ")
    data = {key: station(by_key[key], r) for key, r in late.items()}
    members = defaultdict(lambda: defaultdict(set))
    for group, mode, model, site in data:
        members[group, mode][model].add(site)
    balance, channels = [], []
    for r in pairs:
        if (r["period"], r["metric"]) != ("late", "mae") or not int(r["n"]):
            continue
        row = {k: r[k] for k in ("group", "mode", "panel", "before", "after")}
        g, m = row["group"], row["mode"]
        labels = row["before"], row["after"]
        roster = members[g, m]
        selected = labels if row["panel"] == "paired" else roster
        sites = sorted(set.intersection(*(roster[k] for k in selected)))
        read.require(len(sites) == int(r["n"]), "comparison membership")
        keys = [[(g, m, k, s) for s in sites] for k in labels]
        values, both = contrast(*(np.stack([data[x] for x in entries]) for entries in keys))
        read.close([v["gain_stock"] for v in values], [float(r["gain_" + k]) for k in read.POOLS], "stock gain")
        read.require(int(both[:, 3].sum()) == int(r["both_improved"]), "joint gain count")
        row.update(n=len(sites), stock_both=int(both[:, 3].sum()), net_both=int(both[:, 4].sum()),
                   stock_and_net_both=int((both[:, 3] & both[:, 4]).sum()))
        balance.extend(dict(**row, **v) for v in values)
        a, b = [[late[x] for x in entries] for entries in keys]
        channels.extend(dict(**row, **v) for v in processes(a, b, both, g))
    return balance, channels


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    audit = read.locked(args.yearly / "audit.json", args.audit)
    report = read.receipt(args.review, audit["report"])

    def rows(name):
        return read.locked(args.review / (name + ".tsv"), report["files"][name]["sha256"])

    series = read.locked(args.yearly / "year_ends.tsv", audit["data"])
    result = summarize(series, rows("site_scores"), rows("comparisons"))
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: write(args.output / (k + ".tsv"), v) for k, v in zip(("balance", "process"), result, strict=True)}
    record = dict(cmd=sys.orig_argv, audit=args.audit, report=audit["report"], script=read.digest(Path(__file__)),
                  helper=read.digest(Path(read.__file__)), writer=read.digest(Path(__file__).with_name("growth_training.py")),
                  files=files)
    target = args.output / "run.json"
    target.write_bytes((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    print(read.digest(target), files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "yearly", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    main(parser.parse_args())
