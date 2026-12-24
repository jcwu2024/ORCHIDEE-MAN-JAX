"""Audit the registered training windows, without changing training or its normalization.

Only reference trajectories are inspected. A later peak may be new to this site
while lying within the absolute range seen at other sites. These are separate
diagnostics. No threshold from this analysis is applied to fit or select weights.
"""

import argparse
import csv
import io
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import growth_plan as plan
from . import large_reference as ref
from .delivery_capture import sha, verify

BASIC = ("lai", "vcmax", "temp_growth")
LABELS = (*BASIC, "clock", "obs")
TOTAL = "AGB_BGB"
EPS = 1e-9


def peak5(x):
    """Largest change between two year ends five years apart. Return the end year index."""
    verify(x.ndim == 1 and len(x) > 5 and np.isfinite(x).all(), "year end series")
    gain = x[5:] - x[:-5]
    return float(gain.max()), int(np.argmax(gain)) + 5


def above(x, largest):
    return int(np.count_nonzero(x > largest + EPS))


def profile(z, *, late=False):
    carbon = z["obs"][:, 2:4]
    n = len(carbon) // 365
    verify(n in (6, 35, 50) and (n == 50) == late and len(carbon) == 365*n, "window")
    block = slice(35*365 if late else 0, n*365)
    obs = carbon[364::365]
    bio = obs.sum(axis=1)
    # 1965->1970 through 1990->1995, or 1995->2000 through 2005->2010.
    start = 34 if late else 4
    high, end = peak5(bio[start:]) if n != 6 else (None, None)
    row = dict(years=15 if late else n, gain5=high, last5=1961 + start + end if end is not None else None,
               AGB=float(obs[-1, 0]), BGB=float(obs[-1, 1]), AGB_BGB=float(bio[-1]))
    for name in BASIC:
        a = z[name][block]
        verify(len(a) == row["years"] * 365 and np.isfinite(a).all(), "physical predictor")
        row[name + "_low"] = float(a.min())
        row[name + "_high"] = float(a.max())
        row[name + "_max_year_mean"] = float(a.reshape(-1, 365).mean(axis=1).max())
    return row


def extract(w, arm):
    """Follow the same sealed links as large_data.example, decompress just five fields."""
    data = plan.data
    previous, items = w.receipt, []
    total = 0
    for key, pin in w.index["blocks"][arm].items():
        if key == "1966":
            verify(w.last == 1966 and len(items) == 1, "short horizon")
            file = w.window / f"{arm}-1966.npz"
        else:
            dest = w.archive / arm / key
            meta, current = data.store.sealed(dest, pin)
            verify(meta["header"] == data.kernel.header(w.links[arm], int(key), previous), "broken trajectory")
            file, pin, previous = dest / "labels.npz", meta["labels"], current
        raw = data.store.origin.verified(file, pin)
        total += len(raw)
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            verify(len(f.files) == len(set(f.files)) == 54 and set(LABELS) <= set(f.files), "incorrect schema")
            items.append({k: f[k] for k in LABELS})
    out = {k: np.concatenate([part[k] for part in items]) for k in LABELS}
    np.testing.assert_array_equal(out["clock"], w.days.end_clock)
    verify(len(out["clock"]) == (w.last - 1960) * 365, "non-training dates")
    return out, total


def write(folder, name, rows):
    path = folder / (name + ".tsv")
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(sha256=sha(path.read_bytes()), rows=len(rows))


def summarize(arms, refs):
    maxima = {k: max(r[k] for r in arms if r[k] is not None) for k in ("gain5", *(x + "_high" for x in BASIC))}
    out = []
    for site, (late, predictors) in refs.items():
        local = [r for r in arms if r["site"] == site]
        base = next(r for r in local if r["arm"] == "base")
        verify(all(x["years"] == 35 for x in local), "short site entered long analysis")
        peak = max(local, key=lambda x: x["gain5"])
        row = dict(site=site, configurations=len(local), total1995=base[TOTAL], total2010=late[TOTAL],
                   nominal_peak=base["gain5"], train_peak=peak["gain5"], train_arm=peak["arm"],
                   train_end=peak["last5"], late_peak=late["gain5"], late_end=late["last5"],
                   above_nominal=late["gain5"] > base["gain5"] + EPS,
                   above_site=late["gain5"] > peak["gain5"] + EPS,
                   above_all=late["gain5"] > maxima["gain5"] + EPS,
                   half=base[TOTAL] < late[TOTAL] / 2)
        for name in BASIC:
            x = predictors[name]
            high = max(a[name + "_high"] for a in local)
            low = min(a[name + "_low"] for a in local)
            row[name + "_days_high"] = above(x, high)
            row[name + "_days_low"] = above(-x, -low)
            row[name + "_days_high_all"] = above(x, maxima[name + "_high"])
            row[name + "_days_low_all"] = above(-x, -min(a[name + "_low"] for a in arms))
            for field in ("high", "max_year_mean"):
                k = name + "_" + field
                row[k + "_base"] = base[k]
                row[k + "_train"] = max(a[k] for a in local)
                row[k + "_late"] = late[k]
        out.append(row)
    return out, maxima


def main(args):
    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    start = perf_counter(), process_time()
    release = plan.manifest()["release"]
    ds = plan.data.Dataset(args.root, "P3", release)
    schedule = plan.extension(ds.roster)
    expected = {(s, k) for _, s, k in schedule}
    verify(len(expected) == 470 and len(ds.roster) == 78, "original training population")
    args.output.mkdir(parents=True, exist_ok=False)
    arms, refs, amount = [], {}, 0
    for ix, (s, spec) in enumerate(ds.roster.items(), 1):
        for group in spec["groups"]:
            w = ds.window(s, group)
            for arm in w.index["blocks"]:
                verify((s, arm) in expected, "out-of-scope arm")
                z, size = extract(w, arm)
                amount += size
                arms.append(dict(site=s, arm=arm, **profile(z)))
                if arm == "base" and spec["last"] == 1995:
                    case, y = ref.physical(args.root, s, spec)
                    for k in LABELS:
                        np.testing.assert_array_equal(z[k], y[k][:35*365])
                    refs[s] = (profile(y, late=True), {k: y[k][35*365:].copy() for k in BASIC})
                    del y, case
            del w
        print(ix, s, len(arms), len(refs), round(perf_counter() - start[0], 2), flush=True)
    verify(len(arms) == 470 and {(r["site"], r["arm"]) for r in arms} == expected, "missing variant")
    verify(len(refs) == 74 and sum(r["years"] for r in arms) == 15522, "training window mismatch")
    sites, maxima = summarize(arms, refs)
    report = dict(
        cmd=sys.orig_argv, python=sys.version, numpy=np.__version__, platform=platform.platform(), p3=release,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), d3=plan.D3,
        sources={Path(p).name: sha(Path(p).read_bytes()) for p in (__file__, plan.__file__, plan.data.__file__, ref.__file__)},
        files=dict(arms=write(args.output, "arms", arms), sites=write(args.output, "sites", sites)),
        maxima=maxima, matching_nominal_prefixes=len(refs), training_label_bytes=amount,
        wall_s=perf_counter() - start[0], cpu_s=process_time() - start[1], memory_mib=proc.memory_info().peak_wset/2**20,
    )
    receipt = args.output / "run.json"
    receipt.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(sha(receipt.read_bytes()), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    main(parser.parse_args())
