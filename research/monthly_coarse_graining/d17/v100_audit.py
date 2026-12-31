"""Read only the local pilot/diagnostic evidence. No JAX import or physical data reads."""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from . import audit, plan, route, split
from .split import require, sha

JOB = 17837197
PROBE = "7d742617865a44b165420fb2da7ae93c89c3445894ae4868c88c3155594b08cd"
FIRST = "94ad4c28212bab81fedcc2cee52154018dae4d6b"


def read(p):
    return json.loads(p.read_bytes())


def logged(path):
    lines = [row[4:] for row in path.read_text().splitlines() if row.startswith("D17 ")]
    require(len(lines) == 1, "missing record " + path.name)
    return json.loads(lines[0])


def registrations(root):
    ids = {}
    for n in range(5, 10):
        wd = root / "deploy" / f"r{n:02d}"
        reg = read(wd / "registration.json")["release"]
        require(
            reg["overlay"] == (wd / "identity.txt").read_text().split()[0] and reg["split"] == split.PIN,
            "deployment identity",
        )
        require(
            sha((wd / "checks.sha256").read_bytes()) == reg["checks"]
            and sha((wd / "source.bundle").read_bytes()) == reg["bundle_sha256"],
            "release archive",
        )
        ids[n] = reg["overlay"]
    require(ids[9] == FIRST, "training release")
    return ids


def accounting(directory):
    req = read(directory / "authorization.json")
    ledger = directory / "ledger"
    lines = (ledger / "sacct.psv").read_text().splitlines()
    (q,) = list(csv.DictReader(lines, delimiter="|"))
    grant = read(ledger / "paid-v100.json")["grant"]
    require(
        grant.pop("registry_before") == "ff116d2cacc890919463b0ebafc5d51ceefa98ca7d1ff28ff58f2f6d785e7221"
        and req == grant
        and (ledger / "attempt-01").read_text().split() == ["2026-12-31T05:08:35Z", req["sha"]]
        and (ledger / "submitted-01").read_text().strip() == f"Submitted batch job {JOB}",
        "wrong submission",
    )
    require(int(q["JobID"]) == JOB and q["State"] == "FAILED" and q["ExitCode"] == "1:0", "scheduler result")
    allocated = int(q["ElapsedRaw"])
    require(
        q["AllocCPUS"] == "2"
        and q["AllocTRES"] == "billing=2,cpu=2,gres/gpu=1,node=1"
        and allocated == (datetime.fromisoformat(q["End"]) - datetime.fromisoformat(q["Start"])).total_seconds(),
        "resources",
    )
    closed = read(ledger / "closed.json")
    fee = allocated * (2.2 + 2 * 0.05) / 3600
    require(
        req["attempts"] == 1
        and req["no_retry"]
        and closed["remaining_attempts"] == 0
        and abs(closed["estimated_yuan"] - fee) < 1e-12
        and fee <= req["cost_cny_max"] == 1.15,
        "closed cap",
    )
    return dict(
        job=JOB,
        exit=q["ExitCode"],
        state=q["State"],
        seconds=allocated,
        queue_seconds=(datetime.fromisoformat(q["Start"]) - datetime.fromisoformat(q["Submit"])).total_seconds(),
        nominal_yuan=fee,
        cap=1.15,
        no_retries=True,
    )


def probe(root):
    folder = root / "v100-01"
    ev = folder / "evidence"
    gpu = ev / f"gpu-{JOB}-16"
    ids = registrations(root)
    cpu = audit.signed(root, "cpu-01", audit.CPU)
    require(
        sha((gpu / "small.json").read_bytes()) == PROBE
        and "sealed " + PROBE in (ev / f"d17-probe-{JOB}.out").read_text()
        and "incomplete check" in (ev / f"d17-probe-{JOB}.err").read_text(),
        "attempt log",
    )
    p = read(gpu / "small.json")
    require((p["count"], p["passed"], p["width"], p["control"], p["code"]) == (3, 2, 16, audit.CPU, ids[5]), "probe")
    c = p["pair"]
    first = cpu["epochs"][0]["rows"][0]
    agree = p["agreement"]
    require(
        c["cases"] == first["attempted"]
        and c["padding"] == 14
        and agree["matched"]
        and all(agree["exact"].values())
        and max(agree["max_abs"].values()) < 1e-8,
        "two-window control",
    )
    for k in ("events", "clock", "reference", "accepted", "lr"):
        require(c[k] == first[k], "control " + k)
    for k in ("components", "prediction", "gradient", "loss", "step_l2", "initial_gradient"):
        observed = float(np.max(np.abs(np.array(c[k]) - first[k])))
        require(observed == agree["max_abs"][k], "delta " + k)
    rows = p["batch_rows"]
    require(rows == read(gpu / "progress.json")["batch_rows"], "last durable rows")
    head = read(gpu / "head.json")
    path = gpu / head["file"]
    require(
        head == read(gpu / "epoch-01.json")
        and head["final"]
        and head["cursor"] == 2
        and head["sha256"] == p["progress"]["saved"][-1]["sha"] == sha(path.read_bytes()),
        "checkpoint",
    )
    with np.load(path, allow_pickle=False) as z:
        b = json.loads(z["record"].tobytes())["binding"]
    require(
        b["kind"] == "non-promotable"
        and b["batch"] == 16
        and b["seed"] == 101
        and b["stats"] == cpu["binding"]["stats"]
        and b["code"] == p["code"]
        and b["split"] == split.PIN
        and b["source"] == audit.RELEASE
        and b["physical"] == route.BIND["physical"]
        and sha(route.encode(b)) == head["binding"],
        "wrong inputs",
    )
    fixed = list(map(tuple, cpu["binding"]["keys"]))
    planned = (fixed + [k for block in plan.order(plan.population(), 16, 0)[:3] for k in block if k not in fixed])[:32]
    require(planned == list(map(tuple, b["keys"])) and len(set(planned)) == 32, "two disjoint full batches")
    state = audit.read_checkpoint(path, head["sha256"], rows, b)
    require(audit.fingerprint(state) == head["state"] and int(state["step"]) == 1, "optimizer readback")
    report = plan.progress(plan.start(), plan.order(planned, 16, 0), rows)
    require(all(p["progress"][k] == v for k, v in report.items()), "reported coverage")
    require([r["step"] for r in rows] == [0, 1] and rows[0]["lr"] == rows[1]["lr"], "rejection mutated step")
    failed = []
    for r in rows:
        require(
            len(r["supported"]) == 16 and all(r["member_ok"]) and r["numerical"] and max(map(max, r["ledger"])) < 1e-8,
            "failed closure or numerical check",
        )
        require(r["valid"] == [k for k, err in zip(r["supported"], r["errors"], strict=True) if not err], "valid rows")
        require(abs(np.mean(r["components"]) - r["loss"]) < 1e-12, "loss")
        failed.extend([key, reason] for key, reason in zip(r["supported"], r["errors"], strict=True) if reason)
    require(len(failed) == 1 and failed[0][0] == ["217.0-111.0", 1991] and "525648" in failed[0][1], "failed lane")
    time = sum(r["compute_s"] for r in rows)
    return dict(
        billing=accounting(folder),
        control=dict(cpu_s=first["compute_s"], gpu_s=c["compute_s"], effective=2, padding=14, agreement=agree),
        failures=failed,
        counts=report["counts"],
        accepted=report["actual_updates"],
        build=p["build"],
        compile_and_lower_s=p["build"]["compile_s"] + p["build"]["lower_s"],
        peak_GiB=p["memory"]["peak_bytes_in_use"] / 2**30,
        pool_peak_GiB=p["memory"]["peak_pool_bytes"] / 2**30,
        rss_GiB=p["rss_kib"] / 2**20,
        throughput_windows_s=32 / time,
        mean_batch_s=time / 2,
        batch_io_s=[dict(**{k: v for k, v in r.items() if k.endswith("_s")}) for r in rows],
        water_share=[float(np.sum(np.asarray(r["components"])[:, :2]) / np.sum(r["components"])) for r in rows],
        two_batch_wall_s=p["progress"]["wall_s"],
        hot_epoch_h=335 * time / 7200,
        pilot_head=head["state"],
    )


def repairs(root):
    ev = root / "v100-01/evidence"

    def signed(case):
        p = ev / case / "small.json"
        require(
            (ev / (case + ".status")).read_text().strip() == "0"
            and "sealed " + sha(p.read_bytes()) in (ev / (case + ".log")).read_text(),
            "verification " + case,
        )
        record = read(p)
        require(
            record["pilot"] and record["count"] == record["passed"] > 0 and record["release"] == audit.RELEASE,
            "success",
        )
        return record

    for case, code in (("scale-01", 1), ("check-fit-01", 1), ("check-fit-02", 0)):
        require(int((ev / (case + ".status")).read_text()) == code, "status " + case)
    edge = signed("edge-01")
    scale = signed("scale-02")
    relay = signed("relay-01")
    ids = registrations(root)
    require(scale["code"] == edge["code"] == ids[7] and relay["code"] == ids[8], "version")
    original = logged(ev / "carbon-01.log")["details"]
    product = original["after"][0] * 0.0153
    require(
        original["valid"]
        and original["lai"] == original["cohort1"] == 0
        and 0 < product < sys.float_info.min
        and original["clock"] == 525648,
        "underflow case",
    )
    water = logged(ev / "ledger-01.log")
    require(water["days"] == [13] and water["rain_peak"] == water["signed_peak"], "producer rain check")
    w = edge["edge"]["water_notes"][0]
    require(
        w["incomplete_flux_days"] == 1 and w["water_events"][0]["k"] == 782754 and w["snow_residual_mm"] < 1e-8,
        "independent caution",
    )
    require(
        edge["edge"]["accepted"] and edge["step"] == 1 and max(edge["agreement"]["max_abs"].values()) == 0, "CPU edge"
    )
    gate = read(ev / "relay-01/device-gate.json")
    require(
        sha(route.encode(gate["payload"])) == gate["sha256"]
        and gate["payload"] == relay["guard"]
        and relay["guard"]["applied_updates"] == relay["train_updates"] == 0
        and relay["agreement"]["matched"],
        "discard guard",
    )
    require(
        sha((ev / "relay-01/normalization.json").read_bytes())
        == scale["source_key"]
        == sha((ev / "scale-02/normalization.json").read_bytes()),
        "moments",
    )
    schedule = plan.describe(plan.population(), 16, 0)
    check = (ev / "check-fit-02.log").read_text()
    require(
        schedule["digest"] in check
        and "check=True" in check
        and "through_epoch=1" in check
        and "/r09/" in check
        and check.split()[0] in (root / "deploy/r09/checks.sha256").read_text(),
        "launch check",
    )
    return dict(
        schedule=schedule,
        release=FIRST,
        lai_product_hex=product.hex(),
        teacher_cpu_lai=original["lai"],
        diagnostic_water=w,
        fast_stats_3_cold_s=scale["prefix_s"] + scale["suffix_s"],
        warm_full_s=scale["warning_full_s"],
        warm_filtered_s=scale["warning_narrow_s"],
        relay=relay["agreement"],
        cpu_edge_gradient=edge["edge"]["gradient"],
    )


def matched(root, paid):
    log = root / "v100-01/evidence/matched-16.log"
    require(
        sha(log.read_bytes()) == "4bbee1a0be23af21b9e941d3d10775f50964e72dcf05950179ed453a5f614cdd", "one CPU batch"
    )
    row = logged(log)
    cpu = read(root / "review/cpu-01/small.json")
    require(
        row["count"] == 16
        and not row["padding"]
        and row["initial"] == cpu["initial"]
        and row["paid_position"] == 2
        and row["matched_receipts"]
        and row["revision"] == FIRST
        and len(row["cpu"]) == 1
        and all(row["exact"].values())
        and max(row["diff"].values()) <= 1e-8,
        "CPU match",
    )
    require(row["gpu_s"] == paid["batch_io_s"][1]["compute_s"], "same V100 batch")
    row["ratio"] = row["compute_s"] / row["gpu_s"]
    return row


def estimate(paid, repairs, cpu):
    # A planning scenario, not an expected value or a benchmark of full-pool convergence.
    # Cold station authentication once each, then nine additional windows per station.
    t = paid["batch_io_s"]
    n = repairs["schedule"]["batches"]
    scale = 535 * (repairs["fast_stats_3_cold_s"] / 3 + 9 * repairs["warm_filtered_s"])
    hot = np.mean([sum(r[k] for k in ("stack_s", "transfer_s", "compute_s", "readback_s")) for r in t])
    first_read = t[0]["wait_s"]
    require(n == 335 and max(r["read_s"] for r in t) <= max(r["compute_s"] for r in t), "prefetch assumption")
    # Forecast costs are not measured on V100. Use 50 five-year calls at 10 s
    # with I/O plus a separate 3-minute compile allowance. The launch allowance
    # includes one discarded guard, the measured train build and interpreter time.
    seconds = dict(
        statistics=scale,
        startup_and_guard=paid["compile_and_lower_s"] + 85,
        training=n * float(hot) + first_read,
        validation=50 * 10 + 180,
        save_and_restore=120,
    )
    hours = sum(seconds.values()) / 3600
    return dict(
        assumed_seconds=seconds,
        scenario_hours=hours,
        scenario_yuan=hours * 2.4,
        CPU_compute_only_hours=n * cpu["compute_s"] / 3600,
        limit_hours=4,
        cap_yuan=9.6,
        scheduler_delay_included=False,
        full_run_measured=False,
    )


def review(root):
    paid = probe(root)
    fixes = repairs(root)
    cpu = matched(root, paid)
    return dict(probe=paid, repairs=fixes, matched_16=cpu, first_epoch_scenario=estimate(paid, fixes, cpu))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(review(parser.parse_args().root), indent=2, allow_nan=False, sort_keys=True))
