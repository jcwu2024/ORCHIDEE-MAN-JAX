"""D4 cross-site coverage check. No fitting, scoring, threshold or selection decisions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import growth_climate as climate
from . import growth_readback as read

CLIMATE = "475e582ecfeedf1aab728a2a14a9694c2b1b05d22fbe3147282927a5c363049d"


def cell(record):
    pair = np.ravel(record["forcing_indices"])
    read.require(pair.shape == (2,) and pair.dtype.kind in "iu" and (pair >= 0).all(), "forcing indices")
    return tuple(map(int, pair))


def separate(train, dev):
    """An unused identifier is insufficient if it references the same meteorological cell."""
    read.require(set(train).isdisjoint(dev), "station reuse")
    all_cells = [*train.values(), *dev.values()]
    read.require(len(set(all_cells)) == len(all_cells), "forcing cell reuse")


def context(path, record, training):
    """Full-period climate and nominal parameters only. Never an input to the network."""
    atm = path / "input/atmosphere.npz"
    read.require(read.digest(atm) == record["atmosphere"], "weather blob")
    with np.load(atm, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["istp"], np.arange(1, 876001).reshape(18250, 48))
        fields = climate.climate({k: f[k] for k in climate.WEATHER})
        fields["salinity_native"] = f["salinity"].item()
    paper = record["paper"]
    fields.update(zip(climate.PARAMS, (*paper["parameter_readback"], paper["arjv"]), strict=True))
    outside = []
    for k, x in fields.items():
        reference = np.asarray([float(r[k]) for r in training])
        read.require(np.isfinite(x) and np.isfinite(reference).all(), "nonfinite descriptor")
        if not reference.min() <= x <= reference.max():
            outside.append(k)
    fields["outside_long_site_range"] = ",".join(outside)
    for k in ("rain_mm_year", "vpd_kPa"):
        fields["long_sites_below_" + k] = sum(float(r[k]) < fields[k] for r in training)
    return fields


def describe_transfer(root, output):
    base = root / read.D4
    report = read.locked(base / "climate/run.json", CLIMATE)
    train = read.receipt(root / read.BASE / "m96/eval-01", report["evaluation"])["roster"]
    sites = read.locked(base / "climate/site_features.tsv", report["outputs"]["site_features.tsv"])
    grid = {r["site"]: (int(r["forcing_i"]), int(r["forcing_j"])) for r in sites}
    read.require(len(train) == 78 and len(grid) == len(sites) == 74, "training panel")
    for s, entry in train.items():
        spec = climate.teacher_bulk_inputs.inputs(root, s)
        rec = read.receipt(spec, entry["inputs"])
        read.require(rec["paper"]["site"] == s, "input site")
        loc = cell(rec)
        read.require((entry["last"] == 1995 and grid.get(s) == loc)
                     or (entry["last"] == 1966 and s not in grid), "training groups")
        grid[s] = loc
    dev = read.locked(Path(__file__).with_name("GROWTH_DEV_MANIFEST.json"), read.DEV_PIN)
    held, rows = {}, []
    for s in dev["order"]:
        path = base / "dev" / s / "attempt-01"
        item = dev["sites"][s]
        ok = item["status"] == "ok"
        info = read.locked(path / ("run.json" if ok else "failure.json"), item["report"])
        read.require(info["site"] == s == info["paper"]["site"], "development site")
        i, j = held[s] = cell(info)
        row = dict(site=s, forcing_i=i, forcing_j=j)
        if ok:
            row.update(context(path, info, sites))
        rows.append(dict(**row, status=item["status"], report=item["report"]))
    separate(grid, held)
    read.require(len(held) == 8 and len(grid) == 78, "grid coverage")
    with output.open("x", encoding="utf8", newline="") as stream:
        fields = dict.fromkeys(k for r in rows for k in r if k not in ("status", "report"))
        fields.update(status=None, report=None)
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("training cells", len(grid), "development cells", len(held), "summary", read.digest(output))


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    describe_transfer(args.root, args.output)
