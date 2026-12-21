"""Read back the fixed CPU probe, including snapshots and overlapping worker clocks."""

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

from . import batch_probe as probe
from .delivery_capture import sha, verify

SCRIPT = "7cf2c0a5fbf6b4a1061f8bea689112a071f2cdf77f2f8541ac0a07457cb0efb2"
DEPLOYED = "7df74b0bf08b02fbcc45fabc5df5415e0a618380"
INPUT = "7286e5d57157a6e47b7ca57ced0597a86e62273c4f92bd192e1c2d70211bc595"
CONTROL = "cad0e9e5b0d01c20bcc7a1ac8b3997144b9405fed9b19ed8e7e856eea5f7a90f"
SLURM = "bbf62edfc89d55792830c1087b86fb1db7934aeddb89e000b0bfbc5ca90dd78c"
JOB = "17629817"
PROBES = [
    ("windows", 20),
    ("windows-fast", 8),
    ("free/single-r2", 6),
    *((f"free/four/core-{i}", i) for i in range(6, 10)),
    ("cacheoff/single", 6),
    (f"paid-{JOB}/single", 24),
    *((f"paid-{JOB}/core-{i}", i) for i in range(24, 28)),
]


def charge(row):
    job, part, status, code, cores, elapsed, submitted, start, end, host = row.split("|")
    q, s, t = map(datetime.fromisoformat, (submitted, start, end))
    seconds = int(elapsed)
    verify(
        (job, part, status, code, cores) == (JOB, "cnall", "COMPLETED", "0:0", "4")
        and q <= s < t
        and 0 < seconds == (t - s).total_seconds() <= 900
        and host,
        "paid job record",
    )
    return dict(
        host=host,
        queue_s=(s - q).total_seconds(),
        seconds=seconds,
        core_hours=4 * seconds / 3600,
        estimated_yuan=4 * seconds / 3600 * 0.05,
    )


def duration(r, stage):
    t = r["timing"][stage]
    begin, end = t["warm_begin"], t["warm_end"]
    wall = [v["wall_s"] for v in t["warm"]]
    verify(
        len(wall) == 3
        and min(wall) > 0
        and r["begin"] <= begin < end <= r["end"]
        and abs(end - begin - sum(wall)) < 0.1
        and statistics.median(wall) == t["stats"]["wall_s"]["median"],
        "invalid warm timing",
    )
    return begin, end, statistics.median(wall)


def concurrency(single, workers, stage):
    """Count completed batches over the union span, including worker skew."""
    group = [single, *workers]
    verify(
        len(workers) == 4
        and len({w["cpu"] for w in workers}) == 4
        and all(len({v[k] for v in group}) == 1 for k in ("host", "job", "inputs")),
        "different probe groups or repeated CPUs",
    )
    start, end, _ = zip(*(duration(w, stage) for w in workers), strict=True)
    overlap = min(end) - max(start)
    span = max(end) - min(start)
    verify(overlap > 0, "no four-way overlap")
    a, b, _ = duration(single, stage)
    return dict(
        stage=stage,
        single_s=b - a,
        four_s=span,
        overlap_s=overlap,
        steps_per_hour=12 * 3600 / span,
        workers_over_single=4 * (b - a) / span,
    )


def check_case(folder, label, cpu, baseline, paid):
    r, digest, values = probe.reference(folder / label)
    windows = label.startswith("windows")
    multi = "/core-" in label
    is_paid = label.startswith("paid-")
    verify(
        r["cpu"] == cpu
        and r["cpus"] == [cpu]
        and r["inputs"] == INPUT
        and r["threads"] == probe.training_replay.ENV
        and r["job"] == (JOB if is_paid else None)
        and r["allocated"] == ("4" if is_paid else None)
        and (not is_paid or r["host"] == paid["host"])
        and (windows or r["git"] == DEPLOYED)
        and r["jax"] == r["jaxlib"] == "0.10.1"
        and r["optax"] == "0.2.8"
        and r["version"] == "3.11.15"
        and r["numpy"] == ("2.4.6" if windows else "2.2.6")
        and (multi or r["rejected"] == ["USDA2", "non-consecutive source clock"]),
        "device, runtime, job or invalid cases",
    )
    check = probe.core.compare(baseline, values)
    if label == "windows":
        verify(digest == CONTROL, "primary comparison")
    else:
        verify(r["reference"] == CONTROL and r["comparison"] == check, "stored comparison")
    verify(
        check["passed"]
        and values["adam_0"].item() == 1451
        and values["obs"].shape == (2, 2190, 6)
        and float(np.mean(values["loss"])) == r["loss"]
        and list(values["norms"]) == [r["gradient_norm"], r["update_norm"]]
        and 0 <= r["max_live"] == float(np.max(values["stats"][:, 7])) < 1e-8,
        "snapshot or physical diagnostics",
    )
    log = (folder / label).with_suffix(".log")
    warnings = log.read_text(encoding="utf8").count("cpu_aot_loader") if log.is_file() else None
    if label == "cacheoff/single":
        verify(warnings == 0, "cache disabled log")
    row = dict(
        case=label,
        cpu=cpu,
        run=digest,
        git=r["git"],
        worker_s=r["wall_s"],
        cpu_s=r["cpu_s"],
        peak_mib=r["mem"]["peak_mib"],
        aot_warnings=warnings,
    )
    for stage in ("forward", "step"):
        stage_info = r["timing"][stage]
        row[stage + "_build_s"] = sum(stage_info["build"][k]["wall_s"] for k in ("lower", "compile"))
        row[stage + "_first_s"] = stage_info["first"]["wall_s"]
        row[stage + "_median_s"] = duration(r, stage)[2]
    row.update({"max_abs_" + k: v for k, v in check["errors"].items()})
    return r, row


def review(folder):
    folder = Path(folder)
    scheduler = (folder / "scheduler.txt").read_bytes()
    verify(
        sha(scheduler) == SLURM
        and sha((folder / "batch_probe_cnall.sh").read_bytes()) == SCRIPT
        and sha(Path(__file__).with_name("batch_probe_cnall.sh").read_bytes()) == SCRIPT,
        "scheduler provenance",
    )
    paid = charge(scheduler.decode().splitlines()[-1])
    failed = json.loads((folder / "free/single/run.json").read_bytes())
    verify(
        failed["status"] == "failed"
        and failed["failed_at"] == "started"
        and not failed["timing"]
        and not (folder / "free/single/complete.json").exists(),
        "first preflight",
    )
    before, after = [(folder / f"free/refs.{suffix}").read_text().splitlines() for suffix in ("before", "after")]
    verify(
        sorted(before + [DEPLOYED + " refs/heads/research/efficient-differentiable-hybrid"]) == sorted(after),
        "unrelated branch changed",
    )
    verify(probe.load(folder / "inputs")[-1] == INPUT, "probe data")
    _, _, baseline = probe.reference(folder / "windows")
    runs, rows = {}, []
    for label, cpu in PROBES:
        runs[label], row = check_case(folder, label, cpu, baseline, paid)
        rows.append(row)
    overlap = []
    for label, one, prefix in (
        ("free", "free/single-r2", "free/four/core-"),
        ("cnall", f"paid-{JOB}/single", f"paid-{JOB}/core-"),
    ):
        workers = [r for k, r in runs.items() if k.startswith(prefix)]
        for stage in ("forward", "step"):
            overlap.append(dict(resource=label, **concurrency(runs[one], workers, stage)))
    return rows, overlap, paid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    rows, overlap, paid = review(args.probe)
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, items in (("runs", rows), ("overlap", overlap), ("paid", [paid])):
        with (args.output / (filename + ".tsv")).open("x", encoding="utf8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(items[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(items)
    print("verified", len(rows), "snapshots", paid, overlap)


if __name__ == "__main__":
    main()
