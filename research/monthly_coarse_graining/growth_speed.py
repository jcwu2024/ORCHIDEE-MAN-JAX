"""Match saved physical and hybrid execution times. This reader never launches a simulation."""

import argparse
import csv
from pathlib import Path

from . import growth_plan as plan
from . import growth_readback as read
from . import large_paired_time as timing
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_controls as controls
from . import teacher_bulk_inputs as inputs
from .growth_readback import require


def physical(root, site, spec):
    """Match the checked nominal trajectory to its original simulation receipt."""
    directory = inputs.successful(root, site, "accept")
    source, _ = bulk.receipt(directory, "accept", site, accept.SOURCES, spec["groups"]["base"])
    trial, pin = controls.read(root, site, spec["inputs"])
    require(source["physical"] == pin and source["inputs"] == spec["inputs"], "physical inputs")
    base = source["arms"]["base"]
    require(base["link"]["scales"] == [1.0] * 4 and base["daily"]["max_abs"] == 0, "nominal identity")
    return timing.physical_seconds(trial), base["link"]["params"], source["arjv"]


def matched_call(row, site, spec, params, arjv, mode, registration):
    require(row["site"] == site and row["spec"] == spec, "station identity")
    require(row["params"] == params and row["ARJV"] == arjv, "ecological parameters")
    seconds = timing.hybrid_seconds(row["modes"][mode], params, mode)
    require(registration["status"] == ("failed" if seconds is None else "ok"), "status")
    if seconds is not None:
        require(float(registration["hot_call_s"]) == seconds["wall_s"], "published duration")
    return seconds


def pairs(root, review, pin):
    report = read.receipt(review, pin)
    labels = report["training_evaluations"]
    require(report["phase"] == "complete" and set(labels) == {"m48", "m96", "lstm", "m96-18", "lstm-18"}, "review")
    rows = read.locked(review / "coverage.tsv", report["files"]["coverage"]["sha256"])
    registry = {(r["site"], r["mode"], r["model"]): r for r in rows if r["group"] in ("long", "short")}
    require(len(registry) == 78 * 2 * len(labels), "training registrations")
    roster = plan.data.Dataset(root, "P3", plan.manifest()["release"]).roster
    # Two prior pilot sites use a different timing protocol. Do not impute their costs.
    reference = {s: physical(root, s, spec) for s, spec in roster.items() if s not in store.SITES}
    require(len(reference) == 76, "timing cohort")
    groups = {"strict": {}, "signed": {}}
    for label in labels:
        folder, run = read.stage(root, report, label, False)
        require(run["roster"] == roster and tuple(run["sites"]) == tuple(roster), "evaluation roster")
        for site, (_, params, arjv) in reference.items():
            row = read.receipt(folder / site, run["sites"][site])
            for mode, members in groups.items():
                members.setdefault(label, {})[site] = matched_call(
                    row, site, roster[site], params, arjv, mode, registry[site, mode, label]
                )
    times = {s: ref[0] for s, ref in reference.items()}
    return [dict(mode=m, **r) for m, g in groups.items() for r in timing.summarize(times, g)]


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "review", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    results = pairs(args.root, args.review, args.pin)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(len(results), read.digest(args.output))
