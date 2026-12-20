"""Cross-check the sealed TRAIN-only event totals and partition daily errors. No predictions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import intraday_labels as records
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

READBACK = "dfdb1eb2db3576dee37125204c9233f8ce57aee8ebbb1e2fa4a0f6eecb4cdd2c"
STATS = (
    "spans",
    "more",
    "eligible",
    "less001",
    "less01",
    "less05",
    "less01_gpp",
    "lost",
    "gained",
    "lost_after",
    "gained_after",
    "lost_after_gpp",
)
SOURCES = (*records.SOURCES, "intraday_audit")


def read_table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def aggregate(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("high", "low", "group", "boundary"))
        verify(r["site"] not in groups[key], "duplicate half-day count")
        groups[key][r["site"]] = r
    out = []
    for (high, low, group, boundary), sites in groups.items():
        totals = {k: sum(int(r[k]) for r in sites.values()) for k in STATS}
        verify(
            totals["lost_after_gpp"] <= totals["lost_after"] <= totals["eligible"] <= totals["more"] <= totals["spans"]
            and totals["less05"] <= totals["less01"] <= totals["less001"] <= totals["more"],
            "inconsistent event counts",
        )
        out.append(
            dict(
                high=high,
                low=low,
                group=group,
                boundary=boundary,
                sites=len(sites),
                observed=sum(int(r["spans"]) > 0 for r in sites.values()),
                **totals,
            )
        )
    return out


def day_partition(sw, higher, lower):
    """Three disjoint day types. Count a gate difference first, regardless of amplitude."""
    lit = sw > 1e-8
    gate = np.any(lit & ((higher > 1e-8) ^ (lower > 1e-8)), axis=1)
    size = np.any(lit & (np.abs(higher - lower) > 0.01), axis=1)
    return dict(any_gate=gate, magnitude_only=~gate & size, other=~(gate | size)), size


def fractions(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["error_abs"] not in ("", None):
            groups[(r["high"], r["low"], r["event"])].append(r)
    out = []
    for (high, low, event), values in groups.items():
        keys = [r["site"] for r in values]
        verify(len(keys) == len(set(keys)), "duplicate error share")
        row = dict(high=high, low=low, event=event, stations=len(values))
        for name in ("day_fraction", "error_fraction"):
            valid = [r for r in values if r[name] not in ("", None)]
            x = np.array([float(r[name]) for r in valid])
            verify(((x >= 0) & (x <= 1 + 1e-12)).all(), "invalid share")
            for metric, fn in (("mean", np.mean), ("median", np.median), ("min", np.min), ("max", np.max)):
                row[name + "_" + metric] = float(fn(x)) if len(x) else None
            row[name + "_n"] = len(x)
            row[name + "_maxsite"] = valid[np.argmax(x)]["site"] if len(x) else None
        out.append(row)
    return out


def check_steps(sw, high, low, forecast, reference):
    groups, size = day_partition(sw, high["humrel"], low["humrel"])
    truth = high["obs"][:, 0] - low["obs"][:, 0]
    error = np.abs(forecast - truth)
    for key, mask in (("any_gate", groups["any_gate"]), ("any_size01", size)):
        rr = reference[key]
        verify(
            int(rr["affected"]) == mask.sum()
            and float(rr["error_abs"]) == error.sum()
            and float(rr["error_abs_here"]) == error[mask].sum(),
            "daily error does not reproduce",
        )
    # The independent counts above use full days. Check the three categories are exhaustive too.
    rows = records.analysis.contributions(groups, truth, forecast)
    verify(sum(r["affected"] for r in rows) == len(truth), "overlapping categories")
    np.testing.assert_allclose(sum(r["error_abs_here"] for r in rows), float(error.sum()), rtol=1e-12, atol=1e-12)
    return rows


def first_flux(high, low):
    """Post hoc check of multiple water paths in the first divergence, including small residuals."""
    row = {}
    for field in ("gsmean", "transpir", "wet", "bare", "temp_sol", "humrel", "qsurf", "gpp"):
        delta = (high[field] - low[field]).ravel()
        change = np.flatnonzero(delta)
        material = np.flatnonzero(np.abs(delta) > 1e-8)
        row[field + "_first"] = int(change[0]) + 1 if len(change) else None
        row[field + "_delta"] = float(delta[change[0]]) if len(change) else None
        row[field + "_above_1e_minus_8"] = int(material[0]) + 1 if len(material) else None
    return row


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    folder = args.readback
    verify(sha(folder / "run.json") == READBACK, "different source")
    report = records.read(folder / "run.json")
    proof = records.read(folder / "complete.json")
    verify(
        proof == dict(run=READBACK, **report["artifacts"])
        and report["source"] == scripts(records.SOURCES)
        and all(sha(folder / k) == v for k, v in report["artifacts"].items()),
        "changed record",
    )
    source = scripts(SOURCES)
    catalog, _, admitted, archive = records.inputs(args.root, ident)
    pooled = aggregate(read_table(folder / "halves.tsv"))
    verify(len(pooled) == 18 and all(r["sites"] == 58 for r in pooled), "half-day coverage")
    days = read_table(folder / "days.tsv")
    reference = defaultdict(dict)
    for r in days:
        reference[(r["site"], r["high"], r["low"])][r["event"]] = r
    split, first = [], []
    for row in admitted:
        site = row["site"]
        sw, _, observed, predicted, _, _ = records.station(args.root, ident, catalog, row, archive)
        for high, low in records.analysis.PAIRS:
            key = dict(site=site, high=high, low=low)
            a, b = observed[high], observed[low]
            first.append(dict(**key, **first_flux(a, b)))
            if predicted:
                data = check_steps(sw, a, b, predicted[high] - predicted[low], reference[site, high, low])
                split.extend(dict(**key, **v) for v in data if v["event"] != "any_gate")
    shares = fractions([*days, *split])
    verify(len(first) == 174 and len(shares) == 18 and all(r["stations"] == 29 for r in shares), "error shares")
    args.output.mkdir(parents=True, exist_ok=False)
    tables = dict(pooled=pooled, shares=shares, split=split, first=first)
    proof = {k + ".tsv": records.save_table(args.output / (k + ".tsv"), v) for k, v in tables.items()}
    verify(source == scripts(SOURCES) and sha(folder / "run.json") == READBACK, "changed audit")
    summary = dict(
        **identity(args),
        readback=READBACK,
        source=source,
        runtime=ident,
        artifacts=proof,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", summary)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **proof))
    print("archive audit", summary["cpu_s"], "CPU seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "readback", "cache", "output"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    run(parser.parse_args())
