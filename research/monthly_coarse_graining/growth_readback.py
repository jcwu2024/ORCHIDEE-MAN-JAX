"""Index accepted site trajectories directly from day records. No model or Teacher import.

Use the locked growth_review report to locate immutable outputs. Independently
read year ends and recompute all site, pair and leave-one-out stock metrics.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

D4 = Path("outputs/research/monthly_coarse_graining/growth_a9103e80")
BASE = D4.parent / "large_f660541f/P3"
DEV_PIN = "b822d74815a0d3a4c1d9cb9bf869b1e9d207cd754f566f34ea26fa0f2a80819c"
WINDOWS = {"early": (0, 35), "late": (35, 50), "full": (0, 50), "end": (49, 50)}
POOLS = ("AGB", "BGB")
EPS = 1e-9


def require(valid, label):
    if not valid:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked(path, key):
    require(digest(path) == key, str(path))
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    if path.suffix == ".tsv":
        with path.open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with np.load(path, allow_pickle=False) as data:
        y = data["obs"]
        require(y.shape == (18250, 6) and np.isfinite(y).all(), "daily carbon outputs")
        return y[np.arange(1, 51) * 365 - 1, 2:4]


def receipt(folder, key):
    require(json.loads((folder / "complete.json").read_bytes()) == dict(report=key), "completion receipt")
    return locked(folder / "run.json", key)


def stage(root, report, model, cross):
    if cross:
        path = root / D4 / model
        tag, key = "cross", report["extension"]["cross"][model]
    else:
        key = report["training_evaluations"][model]
        if model.endswith("-18"):
            path, tag = root / D4 / model, "train-eval"
        else:
            path, tag = root / BASE / model, "eval"
    folders = [p for p in path.glob(tag + "-[0-9][0-9]") if (p / "complete.json").exists()]
    require(len(folders) == 1, "expected exactly one complete evaluation")
    return folders[0], receipt(folders[0], key)


def direct_metrics(pred, ref, period):
    """Get endpoint growth errors directly, without the reported increment arrays."""
    i, j = WINDOWS[period]
    e = pred - ref
    padded = np.concatenate([np.zeros((1, 2)), e], axis=0)
    return dict(
        mae=np.mean(abs(e[i:j]), axis=0), bias=np.mean(e[i:j], axis=0),
        annual_growth_mae=np.mean(abs(padded[i + 1:j + 1] - padded[i:j]), axis=0),
        net_growth_abs=abs(padded[j] - padded[i]), net_growth_bias=padded[j] - padded[i],
        start_bias=padded[i], end_bias=padded[j],
    )


def close(actual, expected, what):
    if not np.allclose(actual, expected, rtol=2e-12, atol=1e-10):
        raise ValueError((what, actual, expected))


def survey(root, report, coverage):
    labels = report["training_evaluations"]
    groups = dict(report["selection"])
    if report["phase"] == "complete":
        dev = locked(Path(__file__).with_name("GROWTH_DEV_MANIFEST.json"), DEV_PIN)
        groups["dev"] = dev["order"]
        for s, x in dev["sites"].items():
            require(report["development"][s]["report"] == x["report"], "changed reference")
    else:
        require(report["phase"] == "d3" and report["extension"] is None, "scope")
    population = [s for group in groups.values() for s in group]
    require(len(set(population)) == len(population), "overlapping sites")
    require(len(coverage) == 2 * len(labels) * len(population), "coverage")
    refs, forecasts, annual = {}, {}, []
    for model in labels:
        training = stage(root, report, model, False)
        for group, sites in groups.items():
            path, runs = stage(root, report, model, True) if group == "dev" else training
            for s in sites:
                key = runs["sites"][s]
                if key is None:
                    require(group == "dev" and dev["sites"][s]["status"] == "failed", "missing target")
                    for mode in ("strict", "signed"):
                        require(coverage[group, mode, model, s] == "reference_failed", "physical rejection")
                    continue
                entry = receipt(path / s, key)
                require(entry["site"] == s, "station identity")
                if s not in refs:
                    refs[s] = entry["physical"], locked(path / s / "physical.npz", entry["physical"])
                pin, truth = refs[s]
                require(entry["physical"] == pin and digest(path / s / "physical.npz") == pin, "different target")
                for mode in ("strict", "signed"):
                    result = entry["modes"][mode]
                    status = result["calls"]["full"]["status"]
                    k = (group, mode, model, s)
                    require(status in ("ok", "failed") and coverage[k] == status, "model admission")
                    if status != "ok":
                        continue
                    est = locked(path / s / (mode + ".npz"), result["checksum"])
                    forecasts[k] = {w: direct_metrics(est, truth, w) for w in WINDOWS}
                    for year, (a, b) in enumerate(zip(est, truth, strict=True), 1961):
                        annual.append((group, mode, model, s, year, *a, *b))
    return forecasts, annual


def compare(rows, coverage, estimates):
    """Check all comparisons on their own intersection, including any stations lost."""
    panels = {}
    for (g, mode, model, s), status in coverage.items():
        panel = panels.setdefault((g, mode), {})
        panel.setdefault(model, set())
        if status == "ok":
            panel[model].add(s)
    for row in rows:
        g, mode = row["group"], row["mode"]
        a, b = row["before"], row["after"]
        panel = panels[g, mode]
        members = panel[a] & panel[b]
        lost = panel[a] - panel[b]
        recovered = panel[b] - panel[a]
        require(lost == set(filter(None, row["lost"].split(","))), "lost site")
        require(recovered == set(filter(None, row["regained"].split(","))), "regained site")
        require(len(members) == int(row["paired"]), "pair count")
        if row["panel"] == "common":
            members = set.intersection(*panel.values())
        require(len(members) == int(row["n"]), "panel count")
        if not members:
            continue
        before, after = [np.stack([estimates[g, mode, m, s][row["period"]][row["metric"]]
                                   for s in sorted(members)]) for m in (a, b)]
        gain = before - after
        for field, x in (("before", before), ("after", after), ("gain", gain)):
            close(x.mean(axis=0), [float(row[field + "_" + k]) for k in POOLS], field)
        stable = False
        if len(gain) > 1:
            omitted = np.stack([np.delete(gain, i, axis=0).mean(axis=0) for i in range(len(gain))])
            for key, x in (("min_loo", omitted.min(axis=0)), ("max_loo", omitted.max(axis=0))):
                close(x, [float(row[key + "_" + k]) for k in POOLS], key)
            stable = not lost and bool(np.all(omitted > EPS) and np.all(gain.mean(axis=0) > EPS))
        require(str(stable) == row["stable"], "unstable leave-one-out")
        require(str(not lost and bool(np.all(gain.mean(axis=0) >= -EPS))) == row["no_worse"], "no worse")


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    start = perf_counter()
    report = receipt(args.review, args.pin)

    def rows(name):
        spec = report["files"][name]
        t = locked(args.review / (name + ".tsv"), spec["sha256"])
        require(len(t) == spec["rows"], "table size")
        return t

    columns = ("group", "mode", "model", "site")
    registered = rows("coverage")
    coverage = {tuple(row[k] for k in columns): row["status"] for row in registered}
    require(len(coverage) == len(registered), "duplicate registration")
    forecasts, annual = survey(args.root, report, coverage)
    scores = rows("site_scores")
    require(len(scores) == len(forecasts) * 4, "window count")
    require(len({tuple(r[k] for k in (*columns, "period")) for r in scores}) == len(scores), "duplicate metric row")
    for row in scores:
        record = forecasts[tuple(row[k] for k in columns)][row["period"]]
        left = [a for vals in record.values() for a in vals]
        right = [float(row[key + "_" + pool]) for key in record for pool in POOLS]
        close(left, right, "per-site score")
    comparisons = rows("comparisons")
    compare(comparisons, coverage, forecasts)
    args.output.mkdir(parents=True, exist_ok=False)
    result = args.output / "year_ends.tsv"
    with result.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow((*columns, "year", *POOLS, "ref_AGB", "ref_BGB"))
        writer.writerows(annual)
    audit = dict(cmd=sys.orig_argv, source=digest(Path(__file__)), report=args.pin, data=digest(result),
                 admitted=len(forecasts), rows=len(annual), site_windows=len(scores), comparisons=len(comparisons),
                 elapsed_s=perf_counter() - start)
    dest = args.output / "audit.json"
    dest.write_bytes((json.dumps(audit, indent=2, allow_nan=False) + "\n").encode())
    print(digest(dest), audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "review", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--cpu", type=int, required=True)
    main(p.parse_args())
