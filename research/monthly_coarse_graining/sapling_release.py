"""Bind the aggregate comparisons to two archived runs, including declined updates and missing stations."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import forge_pool as pool
from . import sapling_receive as rx
from . import sapling_tables as tables
from .delivery_capture import verify
from .succession_release import table


def read(path):
    return json.loads(path.read_bytes())


def dispatch(home, bill):
    jobs = {r["job"]: r for r in bill["jobs"]}
    verify(
        set(jobs) == set(read(home / "review/results/verified.json")["jobs"])
        and bill["paid_gpu_hours"] == 0
        and bill["allocated_core_hours"] <= 80
        and bill["estimated_cny"] <= 4,
        "budget",
    )
    outcomes, children, timeline = {}, {}, []
    root = home / "review/results" / rx.RUN
    for path in sorted(root.glob("outcome-*.json")):
        r = read(path)
        job = r["job"]
        verify(job in jobs and r["identity"]["git"] == rx.EXECUTION, "status provenance")
        outcomes[path.name] = pool.digest(path)
        active = {}
        for e in r["events"]:
            label, cpu = r["keys"][e["task"]], e["cpu"]
            if "started" in e:
                verify(cpu not in active, "overlapping children")
                active[cpu] = e
                continue
            a = active.pop(cpu)
            verify(e["task"] == a["task"] and r["status"][label] == e["status"], "unmatched worker")
            dt = (datetime.fromisoformat(e["finished"]) - datetime.fromisoformat(a["started"])).total_seconds()
            verify(0 < dt <= jobs[job]["elapsed_s"], "elapsed")
            timeline.append(
                dict(
                    job=job, task=label, cpu=cpu, start=a["started"], end=e["finished"], elapsed_s=dt, exit=e["status"]
                )
            )
        verify(not active, "unjoined child")
        children.update(r["status"])
    verify(
        children == {k + "-" + mode: 0 for k in rx.EPOCHS for mode in ("train", "eval")} and len(timeline) >= 24,
        "unfinished",
    )
    for key in rx.EPOCHS:
        for mode in ("train", "eval"):
            name = key + "-" + mode
            verify(any(x["task"] == name and x["exit"] == 0 for x in timeline), "no worker success")
    return outcomes, timeline


def probe_budget(home, bill):
    """Keep the card and the two attached CPUs together, independent of the six-lane fit."""
    folder = home / "receipts"
    gpu = read(folder / "gpu-actual.json")
    intent = read(folder / "gpu-intent.json")
    res = gpu["allocation"]
    cpu = bill["estimated_cny"]
    v = gpu["estimate_cny"]
    verify(
        gpu["job"] == "17794570"
        and gpu["partition"] == intent["partition"] == "gnall"
        and gpu["cwd"] == intent["cwd"] == bill["cwd"]
        and gpu["script"] == intent["script"]
        and gpu["driver"] == intent["driver"]
        and int(res["gres/gpu"]) == 1
        and int(res["billing"]) == int(res["cpu"]) <= 4
        and abs(v - gpu["elapsed_s"] * (2.20 + int(res["billing"]) * 0.05) / 3600) < 1.0e-12
        and v <= intent["ceiling_cny"] == 0.60
        and v <= 4.80
        and cpu <= 4
        and v + cpu <= 8.80,
        "D14 GPU subledger",
    )
    checked = folder / "trio-paired.json"
    passed = None
    if gpu["state"] == "COMPLETED":
        r = read(checked)
        verify(
            r["reports"]["trio-gpu-all-90"] == gpu["report"]
            and len(r["checks"]) == 9
            and r["all_passed"] == all(z["passed"] for z in r["checks"].values()),
            "GPU receipt",
        )
        passed = r["all_passed"]
    return dict(
        gpu_probe=gpu,
        fit_cpu_cny=cpu,
        gpu_including_host_cny=v,
        combined_estimate_cny=cpu + v,
        actual_bill_cny=None,
        passed=passed,
        paired=pool.digest(checked) if passed is not None else None,
        production=pool.digest(folder / "production-time.json"),
    )


def publish(home, dest):
    summary = home / "summary"
    doc = read(summary / "summary.json")
    previous = pool.HERE / "REPLICATE_MANIFEST.json"
    d13 = read(previous)
    verify(
        doc["old"] == d13["summary"]
        and d13["execution"] == rx.plan.TRAINING_SOURCE
        and doc["epochs"] == [2, 3]
        and doc["proof"] == rx.PROOF
        and doc["execution"] == rx.EXECUTION
        and doc["protocol"] == rx.train.CONTRACT
        and set(doc["packages"]) == set(rx.EPOCHS),
        "registered releases",
    )
    records = {key: read(home / "review" / key / "verified.json") for key in rx.GROUPS}
    verify(records["preflight"]["exits"] == 4 and records["results"]["exits"] == 24, "worker counts")
    for key, r in doc["packages"].items():
        control = tables.pair(key)[0]
        f = (
            tables.tb.plan.history()["packages"][control[4:]]
            if control.startswith("s43-")
            else d13["packages"][control]
        )
        verify(r == records[key] and doc["controls"][control] == f["fit"], "wrong control")
    rows = {k: tables.tb.read(summary / (k + ".tsv"), v) for k, v in doc["tables"].items()}
    verify(
        len(rows["training"]) == 24 and len(rows["coverage"]) == 363 and len(rows["stations"]) == 24 * 68 * 4, "roster"
    )
    calc, sets = tables.summarize(rows["stations"], tables.STAGES)
    tables.audit(dict(calc, stations=rows["stations"]), doc["packages"], sets)
    verify(doc["panels"] == sets, "mismatched intersections")
    for key, items in calc.items():
        verify(
            [{k: str(v) if v is not None else "" for k, v in r.items()} for r in items] == rows[key],
            "unreproducible " + key,
        )
    bill = read(home / "receipts/slurm-final.json")
    outcomes, timing = dispatch(home, bill)
    bench = read(home / "performance/verification.json")
    probes = tables.tb.read(home / "performance/probes.tsv", bench["probes"])
    verify(len(probes) == 11 and all(k["passed"] for k in bench["comparisons"]), "probe audit")
    files = {}
    for key, values in dict(
        training=rows["training"],
        coverage=rows["coverage"],
        failures=rows["failures"],
        losses=rows["losses"],
        metrics=[r for r in rows["metrics"] if r["both"] == "0"],
        changes=[r for r in rows["changes"] if r["both"] == "0"],
        timing=timing,
        probes=probes,
    ).items():
        name = "SAPLING_" + key.upper() + ".tsv"
        table(dest / name, values)
        files[name] = pool.digest(dest / name)
    manifest = dict(
        campaign=rx.plan.TAG,
        execution=rx.EXECUTION,
        protocol=rx.train.CONTRACT,
        previous=pool.digest(previous),
        proof=rx.PROOF,
        physics=d13["physics"],
        dataset=d13["dataset"],
        split=d13["split"],
        shards=d13["shards"],
        summary=pool.digest(summary / "summary.json"),
        controls=doc["controls"],
        original=doc["tables"],
        packages=records,
        tables=files,
        slurm=bill,
        accounting=probe_budget(home, bill),
        outcomes=outcomes,
        benchmark=pool.digest(home / "performance/verification.json"),
    )
    path = dest / "SAPLING_MANIFEST.json"
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(len(records), len(timing), len(sets), pool.digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    publish(a.home, a.dest)
