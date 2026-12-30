"""Account for D15 by closed epoch. Measure serial I/O once per batch, not per update."""

import argparse
import json
import tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import d15_archive as archive
from . import d15_plan as plan
from . import replicate_tables as tables
from .delivery_capture import sha, verify


def observed(home, key):
    release = home / "review" / key
    row = plan.jread(release / "verified.json")
    job = plan.jread(plan.data.checked(release / "fit/release/run.json", row["fit"]))
    meta = job["runtime"]
    duration = (datetime.fromisoformat(meta["finished"]) - datetime.fromisoformat(meta["timestamp"])).total_seconds()
    builds = job["timings"]["build"]
    verify(meta["job"] in archive.JOBS and meta["git"] == archive.BASE, "job identity")
    verify(meta["restored"] == 0, "resumed jobs need a separate time ledger")
    times = Counter()
    previous = None
    spec, order = plan.schedule(key)
    with tarfile.open(home / "archive" / key / (key + ".tar"), "r:") as src:
        for i, sites in enumerate(order, 1):
            with src.extractfile(archive.RUN + key + f"/fit/batch-{i:03}.json") as f:
                raw = f.read()
            batch = json.loads(raw)
            verify(batch["sites"] == sites and batch["previous"] == previous, "changed batch")
            previous = sha(raw)
            detail = batch["detail"]
            times["input_s"] += batch["read_s"]
            times["batch_s"] += batch["wall_s"]
            for seg in detail["segments"]:
                times["compute_s"] += seg["compute_s"]
                times["cold_s" if seg["cold"] else "warm_s"] += seg["compute_s"]
                times["segment_wait_s"] += seg["waiting_s"]
            for event in detail["intervals"]:
                times["adam_s"] += event.get("adam_s", 0.0)
            if len(sites) == 8 and batch["updates"] == spec.years // spec.step_years:
                times["full_s"] += sum(v["compute_s"] for v in detail["segments"])
                times["full_s"] += sum(v["adam_s"] for v in detail["intervals"])
                times["full_steps"] += batch["updates"]
    verify(previous == job["last"] and times["batch_s"] == row["summary"]["wall_s"], "epoch ledger")
    return dict(
        key=key,
        fit=row["fit"],
        coverage=row["summary"]["complete"],
        updates=row["updates"],
        rejects=row["summary"]["rejected"],
        fit_runtime_s=duration,
        input_s=times["input_s"],
        lower_compile_s=sum(v["lower_s"] + v["compile_s"] for v in builds.values()),
        first_segment_s=times["cold_s"],
        continuous_segments_s=times["warm_s"],
        adam_s=times["adam_s"],
        mean_full_update_s=times["full_s"] / times["full_steps"] if times["full_steps"] else None,
        segment_wait_s=times["segment_wait_s"],
        outside_batch_s=duration - times["batch_s"],
        eval_s=row.get("eval_s", 0.0),
    )


def project(cpu, probe):
    """One forecast scenario, not a measurement or a guarantee of accepted updates.

    Use one eight-station step as proxy also for the three-station tail.
    Count separate cold compilations for the two shapes. Keep CPU data
    preparation, setup and evaluation; add probe transfer/packing without
    overlap. Neither compiler caching nor unseen failures are assumed.
    """
    phase = cpu["key"][0]
    verify(probe["phase"] == phase and int(probe["width"]) == 8 and int(probe["models"]) == 1, "different task")
    per_batch = 50 if phase == "P" else 10
    verify(int(probe["years"]) * per_batch == 50, "different update interval")
    updates = 46 * per_batch
    run = float(probe["hot_s"]) * updates
    pack = (float(probe["pack_s"]) + float(probe["transfer_s"])) * updates
    build = 2 * (float(probe["lower_s"]) + float(probe["compile_s"]))
    total = run + pack + build + cpu["input_s"] + cpu["outside_batch_s"] + cpu["eval_s"]
    return dict(
        key=cpu["key"],
        probe=probe["probe"],
        updates=updates,
        compute_est_s=run,
        pack_transfer_est_s=pack,
        lower_compile_est_s=build,
        total_est_s=total,
        cpu_over_est=(cpu["fit_runtime_s"] + cpu["eval_s"]) / total if not cpu["rejects"] else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("device_report", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    actual = []
    for key in plan.STAGES:
        if not (args.home / "review" / key / "verified.json").is_file():
            break
        actual.append(observed(args.home, key))
    refs = plan.jread(args.device_report / "index.json")["tables"]
    probes = tables.read(args.device_report / "timings.tsv", refs["timings"])
    pairs = tables.read(args.device_report / "pairs.tsv", refs["pairs"]) if "pairs" in refs else []
    confirmed = {v["test"] for v in pairs if "-cpu-base-" in v["control"] and v["passed"] == "True"}
    scaled = [
        project(cpu, v)
        for cpu in actual
        for v in probes
        if v["width"] == "8" and v["phase"] == cpu["key"][0] and v["device"] != "cpu" and v["probe"] in confirmed
    ]
    args.dest.mkdir()
    print("production", tables.save(args.dest / "production.tsv", actual))
    if scaled:
        print("extrapolations", tables.save(args.dest / "extrapolations.tsv", scaled))
