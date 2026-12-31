"""Verify the actual r12 allocation and derive conservative, explicitly projected epoch costs."""

import argparse
import csv
import json
from datetime import datetime
from math import ceil
from pathlib import Path

import numpy as np

from . import isolation, route, speed
from .optimize_audit import JOB, REFS, read
from .split import require, sha


def cost(ledger, grant):
    rows = list(csv.DictReader((ledger / "sacct.psv").read_text().splitlines(), delimiter="|"))
    require(len(rows) == 1 and rows[0]["JobID"] == JOB, "job count")
    job = rows[0]
    require(job["State"] not in ("RUNNING", "PENDING", "COMPLETING"), "open allocation")
    requested = grant["billable_cpus_max"]
    cores = int(job["AllocCPUS"])
    seconds = int(job["ElapsedRaw"])
    require(
        job["Partition"] == grant["partition"] == "gnall"
        and 0 <= cores <= requested
        and 0 <= seconds <= grant["reserved_minutes"] * 60,
        "resources",
    )
    if seconds:
        resources = dict(s.split("=") for s in job["AllocTRES"].split(","))
        require(resources["node"] == resources["gres/gpu"] == "1" and int(resources["billing"]) <= requested, "billing")
        require(job["WorkDir"] == grant["cwd"] and job["JobName"] == "orchid-d17-speed", "allocation identity")
    wait = (
        (datetime.fromisoformat(job["Start"]) - datetime.fromisoformat(job["Submit"])).total_seconds()
        if seconds
        else None
    )
    cpu = seconds * cores * 0.05 / 3600
    gpu = seconds * 2.20 / 3600
    require(cpu + gpu <= grant["cost_cny_max"] == 1.80, "exceeded")
    return dict(
        job=JOB,
        state=job["State"],
        exit=job["ExitCode"],
        host=job["NodeList"],
        wait_s=wait,
        seconds=seconds,
        cores=cores,
        cpu_yuan=cpu,
        gpu_yuan=gpu,
        estimate_yuan=cpu + gpu,
        cap=grant["cost_cny_max"],
        retry=False,
    )


def projection(r):
    """Include first read once. B64 has no pair of consecutive full batches in the main sample."""
    t = r["timing"]
    n = t["batches"]
    io = t["read_s"] / n
    service = (t["wall_s"] - t["wait_s"]) / n
    wait = t["uncovered_s"] / max(1, n - 1)
    width = r["width"]
    period = max(io, service + wait)
    steps = ceil(5350 / width)
    # The old r09 budget allowed 1338.66 s for statistics, 680 s for validation and 120 s for persistence.
    fixed = dict(
        stats=1338.6613799507418,
        validation=680.0,
        persistence=120.0,
        cold_and_guard=r["elapsed_primary_s"] - t["wall_s"],
    )
    epoch = t["first_wait_s"] + steps * period
    hours = (epoch + sum(fixed.values())) / 3600
    return dict(
        projection_only=True,
        full_epoch_steps=steps,
        tail=5350 % width or width,
        read_per_batch_s=io,
        service_per_batch_s=service,
        postfill_samples=n - 1,
        increment_s=period,
        full_fit_s=epoch,
        warm_epoch_h=(epoch + fixed["validation"] + fixed["persistence"]) / 3600,
        assumed_s=fixed,
        first_hours=hours,
        first_yuan=hours * (2.2 + 4 * 0.05),
        serial_io_first_hours=(steps * (io + service) + sum(fixed.values())) / 3600,
    )


def verify_one(folder, cpu, manifest):
    r = speed.read_trial(folder)
    require(
        r["code"] == REFS["r12"] and r["jax"] == cpu["jax"] and r["x64"] and r["job"] == JOB and "V100" in r["device"],
        "platform",
    )
    require(
        r["stats"] == cpu["stats"]
        and r["initial"] == cpu["initial"]
        and r["weights"] == [0.2] * 5
        and r["work"] == speed.WORK,
        "inputs",
    )
    require(
        r["memory_guard"]["allow"] and 0 < r["memory"]["peak_bytes_in_use"] <= r["memory_guard"]["limit"],
        "device memory",
    )
    check = speed.rows_equal(cpu["rows"][0], r["gate"])
    require(check == {k: r["agreement"][k] for k in check}, "CPU comparison")
    require(max(r["agreement"].values()) <= speed.TOL and r["gate"]["accepted"], "edge match")
    seen = bad = 0
    rows = r["rows"]
    require(r["timing"] == speed.timed(rows, r["timing"]["wall_s"]), "timing")
    work = [k for row in rows for k in row["attempted"]]
    require(
        work == manifest["keys"] and sha(route.encode(work)) == speed.WORK and len(work) == 64,
        "64 distinct train windows",
    )
    require([t["receipt"] for row in rows for t in row["teacher"]] == manifest["receipts"], "changed teacher")
    with np.load(folder / "proof.npz", allow_pickle=False) as z:
        total = 0.0
        for i, row in enumerate(rows):
            bad += isolation.confirm(row, bad, seen)
            seen += len(row["supported"])
            require(
                row["step"] == 1 and int(z[f"{i}_step"]) == 1 and len(row["attempted"]) == r["width"],
                "independent first step",
            )
            for key in ("weights", "first", "second"):
                a = z[f"{i}_{key}"]
                require(a.shape == (357857,) and a.dtype == np.float64 and np.isfinite(a).all(), "optimizer field")
            first = z[f"{i}_first"]
            np.testing.assert_allclose(z[f"{i}_second"], 0.001 * np.square(first / 0.1), atol=1e-18, rtol=1e-11)
            total += row["effective"] * speed.gradient(first, row)
            np.testing.assert_allclose(np.mean(row["components"]), row["loss"], rtol=1e-12, atol=1e-14)
            require(np.asarray(row["ledger"]).max() < 1e-8, "physical balance")
        np.testing.assert_allclose(total / (seen - bad), z["weighted_gradient"], rtol=1e-12, atol=1e-16)
    require(seen == 64 and r["timing"]["accepted_edge"], "denominator")
    return dict(
        timing=r["timing"],
        build=r["build"],
        primary_with_compile_s=r["elapsed_primary_s"],
        total_s=r["elapsed_s"],
        peak_GiB=r["memory"]["peak_bytes_in_use"] / 2**30,
        pool_GiB=r["memory"].get("peak_pool_bytes", 0) / 2**30,
        rss_GiB=r["rss_kib"] / 2**20,
        edge=r["agreement"],
        previous=r.get("r05"),
        repeat=r.get("repeat"),
        failed=[item for row in rows for item in row["failed"]],
        projection=projection(r) if not bad else None,
    )


def runtime(log, release):
    receipts = [
        json.loads(line.removeprefix("D17_RUNTIME ")) for line in log.splitlines() if line.startswith("D17_RUNTIME ")
    ]
    require(len(receipts) == len(speed.CONFIGS), "missing device launch receipt")
    for x in receipts:
        require(
            x["entry"] == "throughput"
            and x["commit"] == release["overlay"] == REFS["r12"]
            and x["source_sha256"] == release["archive_sha256"]
            and x["support_sha256"] == release["support_sha256"]
            and x["interpreter"] == release["environment"] + "/bin/python"
            and x["versions"]["jax"] == x["versions"]["jaxlib"] == "0.4.38",
            "device interpreter or source",
        )
        require(
            x["sys_path"][:3] == [release["path"], release["sources"], release["runtime"] + "/python"]
            and all(p.startswith(release["runtime"] + "/") for p in x["project_maps"])
            and set(x["origins"]) == {"support", "release"}
            and not any(p in str(x) for p in ("hybrid-d15", "hybrid-batch", "c108-359", "/reference/")),
            "historical experiment path",
        )
    return dict(launches=len(receipts), source=release["archive_sha256"], support=release["support_sha256"])


def check(home):
    pre = home / "optimize-01"
    base = home / "optimize-gpu-01"
    ledger = base / "ledger"
    cpu = speed.read_trial(pre / "evidence/speed-r12-cpu")
    grant = read(pre / "authorization.json")
    require(
        sha((pre / "evidence/speed-r12-cpu/trial.json").read_bytes()) == grant["control_sha256"], "signed CPU trial"
    )
    (manifest,) = [
        json.loads(s[7:]) for s in (pre / "evidence/stream-r12.log").read_text().splitlines() if s.startswith("STREAM ")
    ]
    result = dict(allocation=cost(ledger, grant), measured={}, incomplete={})
    folders = {}
    log = (ledger / f"d17-speed-{JOB}.out").read_text(encoding="utf8")
    result["runtime"] = runtime(log, read(home / "deploy/r12/registration.json")["release"])
    for name in speed.CONFIGS:
        folder = base / "evidence" / f"speed-r12-{JOB}-{name}"
        if not (folder / "trial.json").exists():
            result["incomplete"][name] = "no completed record"
            continue
        trial = read(folder / "trial.json")
        digest = sha((folder / "trial.json").read_bytes())
        require(
            digest == (folder / "trial.sha256").read_text().strip()
            and "record " + trial["status"] + " " + digest in log
            and trial["job"] == JOB
            and trial["config"] == name
            and trial["code"] == grant["sha"]
            and trial["source"] == cpu["source"]
            and trial["control"] == cpu["control"]
            and trial["initial"] == cpu["initial"]
            and trial["work"] == grant["work_sha256"]
            and trial["pilot"]
            and trial["updates_kept"] == 0,
            "logged result or identity",
        )
        if trial["status"] != "complete":
            err = (ledger / f"d17-speed-{JOB}.err").read_text(encoding="utf8")
            message = f"Out of memory while trying to allocate {trial['build']['temp']} bytes"
            require(
                name == "64-nested"
                and trial["status"] == "stopped"
                and not trial["rows"]
                and "control_pair(" in err
                and message in err
                and message in trial["reason"]
                and result["allocation"]["state"] == "FAILED"
                and result["allocation"]["exit"] == "1:0",
                "unexpected device failure",
            )
            result["incomplete"][name] = {k: trial.get(k) for k in ("status", "reason", "build", "memory_guard")}
            result["incomplete"][name].update(stage="padded device gate", full_batches=0)
            continue
        report = verify_one(folder, cpu, manifest)
        result["measured"][name] = report
        if not report["failed"]:
            folders[name] = folder
    if "16-nested" in folders:
        result["equal_work"] = speed.compare_work(list(folders.values()))
    if {"32-nested", "32-segment73"} <= set(folders):
        result["same_width"] = speed.compare32(folders["32-nested"], folders["32-segment73"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(json.dumps(check(p.parse_args().root), indent=2, sort_keys=True))
