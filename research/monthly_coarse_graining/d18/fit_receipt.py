"""Check a completed D18-01 allocation, raw logs, accounting and retrieved checkpoints offline."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from ..d17 import route
from ..d17.audit_c import unseal
from ..d17.split import require, sha
from .audit import read
from .fit_report import CODE, JOB, OLD


def table(path, sep):
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines(), delimiter=sep))


def verify(root, tables):
    log = root / "ledger"
    out = root / "evidence"
    manifest = (log / "retrieved.sha256").read_text(encoding="utf-8").splitlines()
    actual = {
        p.relative_to(root).as_posix()
        for folder in (out, root / "deploy")
        for p in folder.rglob("*")
        if p.is_file() and "gpu-prefix" not in p.parts
    }
    for line in manifest:
        digest, name = line.split("  ", 1)
        require(name in actual and sha((root / name).read_bytes()) == digest, "remote mismatch " + name)
        actual.remove(name)
    require(not actual, "missing remote digests")
    release = root / "deploy/r01"
    deploy = read(release / "registration.json")["release"]
    opened = read(out / "account-open.json")["item"]
    closed = read(out / "account-close.json")["item"]
    record = closed.pop("closed")
    proof = read(tables / "verified.json")
    grant = opened["grant"]
    require(
        opened == closed
        and record == read(out / f"fit-{JOB}.close.json")
        and opened["remaining_submissions"] == 0
        and not grant["requeue"]
        and grant["single_attempt"]
        and opened["job"] == record["job"] == proof["job"] == JOB
        and record["terminal"]
        and opened["commit"] == proof["code"] == deploy["commit"] == CODE
        and deploy["parent_sha"] == OLD
        and deploy["checks"] == sha((release / "checks.sha256").read_bytes())
        and deploy["source_sha256"] == sha((release / "source.bundle").read_bytes())
        and opened["smoke"]["sha256"] == sha((out / "r80-smoke/smoke.json").read_bytes()),
        "version or attempt",
    )
    attempt = (root / "deploy/r01.attempt").read_text(encoding="utf-8").splitlines()
    (job,) = table(log / "sacct.psv", "|")
    steps = table(log / "steps.psv", "|")
    tres = dict(f.split("=") for f in job["AllocTRES"].split(","))
    require(
        job["JobID"] == JOB
        and job["JobName"] == "orchid-d18-fit"
        and job["Partition"] == grant["partition"] == "gnall"
        and job["WorkDir"] == deploy["path"] == record["cwd"] == grant["cwd"] == attempt[0]
        and attempt[1] == grant["command"] == "sbatch --time=06:59:00 research/monthly_coarse_graining/d18/fit-d18.sh"
        and attempt[-1] == "Submitted batch job " + JOB
        and job["Timelimit"] == grant["limit"] == record["limit"] == "06:59:00"
        and job["NodeList"] == record["node"]
        and job["AllocTRES"] == record["tres"]
        and job["AllocCPUS"] == tres["cpu"] == tres["billing"] == "4"
        and record["cpu"] == grant["cpu"] == 4
        and tres["gres/gpu"] == tres["node"] == "1"
        and record["gpus"] == grant["gpu"] == grant["nodes"] == 1,
        "allocation",
    )
    require(
        record["state"] == "COMPLETED"
        and record["exit"] == "0:0"
        and {r["JobID"] for r in steps} >= {JOB, JOB + ".0", JOB + ".batch"}
        and all(r["State"] == "COMPLETED" and r["ExitCode"] == "0:0" for r in [job, *steps]),
        "incomplete job",
    )
    submit, start, end = (datetime.fromisoformat(job[k]) for k in ("Submit", "Start", "End"))
    sec = int(job["ElapsedRaw"])
    require(0 < sec == record["seconds"] == (end - start).total_seconds() <= 25140 and submit <= start, "clock")
    gpu = sec * 2.20 / 3600
    cpu = sec * 4 * 0.05 / 3600
    require(
        grant["rate"] == 2.4
        and abs(gpu + cpu - record["estimated_cny"]) < 1e-8
        and gpu + cpu <= grant["cap_cny"] == 16.8,
        "cost",
    )
    lines = (release / f"fit-{JOB}.out").read_text(encoding="utf-8").splitlines()
    updates = table(tables / "updates.tsv", "\t")
    fit = [line.split() for line in lines if line.startswith("fit ")]
    require(
        len(fit) == len(updates) == record["updates"] == 510 and record["completed_epochs"] == proof["through"] == 3,
        "incomplete log",
    )
    for i, (fields, u) in enumerate(zip(fit, updates, strict=True), 1):
        require(
            fields[:9] == ["fit", u["epoch"], u["batch"], "of", "170", "step", str(i), "used", u["updated"]],
            "logged step",
        )
        np.testing.assert_array_equal(
            [float(x) for x in fields[10::2]], [float(u[k]) for k in ("loss", "gradient", "wait_s", "wall_s")]
        )
    scores = [line.split() for line in lines if line.startswith("validation ")]
    require(
        len(scores) == 3
        and any(s.startswith("training complete ") for s in lines)
        and any(s.startswith("finished fit-three ") for s in lines),
        "incomplete validation",
    )
    for e, s in enumerate(scores, 1):
        v = proof["validation"][f"D18-{e:02}"]
        require(s[1:5] == [str(e), str(v["strict"]), str(v["passed"]), str(v["score"])], "forecast identity")
    final = unseal(out / "run-01/complete.json")
    require(
        final["selected"] == proof["strict_recommendation"]
        and record["selected"] == final["selected"]["epoch"]
        and final["last"]["step"] == 510
        and final["test_targets"] == 0,
        "selection",
    )
    return dict(
        job=JOB,
        remote_files=len(manifest),
        node=job["NodeList"],
        submitted=job["Submit"],
        start=job["Start"],
        end=job["End"],
        wait_seconds=int((start - submit).total_seconds()),
        seconds=sec,
        card_hours=sec / 3600,
        cpu_hours=sec * 4 / 3600,
        gpu_cny=gpu,
        cpu_cny=cpu,
        estimate_cny=gpu + cpu,
        cap_cny=16.80,
        invoice=None,
        command=grant["command"],
        updates=len(updates),
        epochs=len(scores),
        selected=final["selected"],
        remaining_submissions=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.tables)
    with (args.tables / "receipt.json").open("xb") as f:
        f.write(route.encode(result) + b"\n")
    print(result)
