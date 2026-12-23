"""Descriptive D3 single-core costs from existing synchronized calls, without any model executions."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import large_eval as ev
from . import large_results as res
from . import large_run as run
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_controls as controls
from . import teacher_bulk_inputs as inputs
from .delivery_capture import verify

CLOCK = 365 * 48
TIMERS = ("wall_s", "cpu_s")


def physical_seconds(row):
    """Include the first day, the other 364 days and 49 complete years. Exclude compilation."""
    calls = row["calls"]
    verify([s["clock"] for s in calls] == [48, *(i * CLOCK for i in range(1, 51))], "physical clocks")
    verify([s["kernel"] for s in calls] == ["cold", "364", *(["365"] * 49)], "physical segments")
    seconds = {}
    for k in TIMERS:
        parts = [s[k] for s in calls]
        # Single-day CPU durations may be zero at the Windows timer resolution.
        verify(all(np.isfinite(t) and t >= 0 for t in parts), "physical timing")
        verify(sum(parts) == row["simulate_" + k] > 0, "physical sum")
        seconds[k] = sum(parts)
    return seconds


def hybrid_seconds(entry, params, mode):
    call = entry["calls"]["full"]
    verify(call["signed"] == (mode == "signed") and call["parameters"] == params, "parameter or entrance mismatch")
    verify(call["initial_clock"] == 0 and call["days"] == 18250, "hybrid start or duration")
    if call["status"] == "failed":
        verify(entry["outcome"] is None, "rejected trajectory has a score")
        return None
    verify(call["status"] == "ok" and entry["outcome"] is not None, "unknown trial status")
    verify(call["last_clock"] == 50 * CLOCK and call["first_day_clock"] == 48, "hybrid clock")
    seconds = {k: call["call"][k] for k in TIMERS}
    verify(all(np.isfinite(t) and t > 0 for t in seconds.values()), "hybrid timing")
    return seconds


def summarize(physical, timings):
    """Use exactly the same successful sites across all reported endpoints for each mode."""
    verify(physical and timings and all(tuple(v) == tuple(physical) for v in timings.values()), "unmatched stations")
    common = [s for s in physical if all(v[s] is not None for v in timings.values())]
    for model, values in timings.items():
        rejected = [s for s in physical if values[s] is None]
        for k in TIMERS:
            p = np.array([physical[s][k] for s in common])
            h = np.array([values[s][k] for s in common])
            yield dict(
                model=model,
                timer=k,
                eligible=len(physical),
                passed=len(physical) - len(rejected),
                failed=",".join(rejected) or "-",
                common=len(common),
                physical_sum=float(p.sum()) if common else None,
                hybrid_sum=float(h.sum()) if common else None,
                ratio_of_sums=float(p.sum() / h.sum()) if common else None,
                physical_median=float(np.median(p)) if common else None,
                hybrid_median=float(np.median(h)) if common else None,
                median_ratio=float(np.median(p / h)) if common else None,
            )


def pairs(root, release, eval_pins):
    roster = run.data.Dataset(root, "P3", release).roster
    physical, params, arjv = {}, {}, {}
    for site, spec in roster.items():
        if site in store.SITES:  # Earlier D2 pilots with a separate acquisition protocol.
            continue
        directory = inputs.successful(root, site, "accept")
        record, _ = bulk.receipt(directory, "accept", site, accept.SOURCES, spec["groups"]["base"])
        control, pin = controls.read(root, site, spec["inputs"])
        verify(record["physical"] == pin and record["inputs"] == spec["inputs"], "unmatched physical control")
        arm = record["arms"]["base"]
        verify(arm["link"]["scales"] == [1.0] * 4 and arm["daily"]["max_abs"] == 0, "nominal identity")
        params[site] = arm["link"]["params"]
        arjv[site] = record["arjv"]
        physical[site] = physical_seconds(control)
    groups = {mode: {} for mode in res.score.MODES}
    for key, pin in eval_pins.items():
        verify(key in res.MODELS, "unknown fit")
        cohort, arch = key.split("-")
        folder, r, _ = run.read(root, cohort, arch, "eval", ev.SOURCES, pin=pin)
        verify(
            r["release"] == release and r["roster"] == roster and tuple(r["sites"]) == tuple(roster),
            "evaluation roster",
        )
        for site in physical:
            row, _ = store.sealed(folder / site, r["sites"][site])
            verify(
                row["site"] == site
                and row["spec"] == roster[site]
                and row["params"] == params[site]
                and row["ARJV"] == arjv[site],
                "case mismatch",
            )
            for mode, members in groups.items():
                members.setdefault(key, {})[site] = hybrid_seconds(row["modes"][mode], params[site], mode)
    return [dict(mode=mode, **v) for mode, g in groups.items() for v in summarize(physical, g)]


def render(root):
    teacher = json.loads((bulk.HERE / "TEACHER_BULK_MANIFEST.json").read_bytes())
    fits = json.loads((bulk.HERE / "LARGE_MANIFEST.json").read_bytes())
    verify(fits["release"] == teacher["P3"] and fits["method"] == ev.contract(), "wrong comparison")
    pins = {k: v["evaluation"]["report"] for k, v in fits["models"].items()}
    verify([k for k in res.MODELS if k not in pins] == fits["absent"], "unreported models")
    rows = pairs(root, fits["release"], pins)
    return {"LARGE_PAIRED_TIME.tsv": res._table(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    tables = render(args.root)
    res.files.output(bulk.HERE, tables, create=args.create)
    print(tables["LARGE_PAIRED_TIME.tsv"])
