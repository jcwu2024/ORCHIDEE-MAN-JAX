"""Offline receipt, scoped evidence retrieval and cumulative accounting for D18-E01."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from ..d17 import route
from ..d17.split import require, sha
from .eval_audit import CODE, JOB, PARENT, read


def verify_copy(root):
    expected = set()
    for path in (root / "ledger").glob("*.sha256"):
        for line in path.read_text(encoding="utf-8").splitlines():
            digest, remote = line.split("  ", 1)
            platform, sep, name = remote.partition("/hybrid-d18-eval-01/")
            folder = {"outputs/research": "evidence", "transfer": "deploy"}[platform]
            member = root / folder / name
            require(
                sep
                and member.resolve() == member
                and member not in expected
                and member.is_relative_to(root / folder)
                and sha(member.read_bytes()) == digest,
                "retrieval " + remote,
            )
            expected.add(member)
    for rev in ("r80", "r01"):
        d = root / "deploy" / rev
        reg = read(d / "registration.json")["release"]
        require(
            reg["commit"] == CODE == (d / "commit.txt").read_text().strip()
            and reg["parent_sha"] == PARENT
            and reg["checks"] == sha((d / "checks.sha256").read_bytes())
            and reg["source_sha256"] == sha((d / "source.bundle").read_bytes()),
            "deployment",
        )
        expected.add(d / "source.bundle")
    collected = {f for d in ("evidence", "deploy") for f in (root / d).rglob("*") if f.is_file()}
    require(expected == collected, "retrieval coverage")
    return len(expected), sum(f.stat().st_size for f in expected)


def table(path, sep):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def verify(root, tables):
    files, size = verify_copy(root)
    log = root / "ledger"
    run = root / "evidence"
    wd = root / "deploy/r01"
    evidence = read(tables / "verified.json")
    for file, digest in evidence["table_hashes"].items():
        require(sha((tables / file).read_bytes()) == digest, "table " + file)
    opened = read(run / "account-r01-open.json")["item"]
    closed = read(run / "account-r01-close.json")["item"]
    final = closed.pop("closed")
    g = opened["grant"]
    reg = read(wd / "registration.json")["release"]
    attempts = (root / "deploy/r01.attempt").read_text().splitlines()
    (job,) = table(log / "sacct.psv", "|")
    steps = table(log / "steps.psv", "|")
    tres = dict(f.split("=") for f in job["AllocTRES"].split(","))
    require(
        opened == closed
        and final == read(run / f"r01-{JOB}.close.json")
        and not final["missing"]
        and opened["remaining_submissions"] == 0
        and g["single_attempt"]
        and not g["requeue"]
        and job["JobID"] == final["job"] == opened["job"] == evidence["runtime"]["job"] == JOB
        and evidence["updates"] == evidence["test_targets"] == final["updates"] == 0
        and opened["commit"] == reg["commit"] == evidence["runtime"]["overlay"] == CODE
        and opened["smoke"]["sha256"] == sha((run / "r80-smoke/smoke.json").read_bytes()),
        "authorization and identity",
    )
    require(
        job["WorkDir"] == reg["path"] == g["cwd"] == final["cwd"] == attempts[0]
        and attempts[1] == g["command"] == "sbatch --time=03:00:00 research/monthly_coarse_graining/d18/eval-d18.sh"
        and attempts[2:] == ["Submitted batch job " + JOB]
        and job["JobName"] == "orchid-d18-eval"
        and job["Partition"] == g["partition"] == "gnall"
        and job["NodeList"] == final["node"]
        and job["AllocTRES"] == final["tres"]
        and job["AllocCPUS"] == tres["cpu"] == tres["billing"] == "4"
        and final["cpu"] == g["cpu"] == 4
        and tres["node"] == tres["gres/gpu"] == "1"
        and final["gpus"] == g["gpu"] == g["nodes"] == 1
        and job["Timelimit"] == final["limit"] == g["limit"] == "03:00:00",
        "allocation",
    )
    require(
        final["terminal"]
        and final["state"] == "COMPLETED"
        and final["exit"] == "0:0"
        and {r["JobID"] for r in steps} >= {JOB, JOB + ".batch", JOB + ".0"}
        and all(r["State"] == "COMPLETED" and r["ExitCode"] == "0:0" for r in [job, *steps]),
        "exit",
    )
    submit, start, end = (datetime.fromisoformat(job[k]) for k in ("Submit", "Start", "End"))
    seconds = int(job["ElapsedRaw"])
    require(
        0 < seconds == final["seconds"] == (end - start).total_seconds() <= 10800 and submit <= start,
        "allocation seconds",
    )
    gpu = seconds * 2.2 / 3600
    cpu = seconds * 4 * 0.05 / 3600
    require(
        abs(gpu + cpu - final["estimated_cny"]) < 1e-9 and g["rate"] == 2.4 and gpu + cpu <= g["cap_cny"] == 7.2,
        "billing",
    )
    lines = (wd / f"eval-{JOB}.out").read_text().splitlines()
    require(
        "Requeue=0 Restarts=0" in lines[0]
        and "ReqNodeList=(null)" in lines[0]
        and "finished fixed evaluation 78 updates 0" in lines
        and lines[-1] == "finished eval-full 602 shards",
        "end-to-end log",
    )
    logged = [line.split() for line in lines if line.startswith("published ")]
    rows = table(tables / "batches.tsv", "\t")
    require(len(logged) == len(rows) == 78, "all batches")
    for seen, r in zip(logged, rows, strict=True):
        key = f"{r['group']}-{int(r['batch']):02}-e{int(r['epoch']):02}"
        require(seen[:6] == ["published", key, r["completed"], r["strict"], "of", r["stations"]], "batch " + key)
    return dict(
        job=JOB,
        node=job["NodeList"],
        submitted=job["Submit"],
        start=job["Start"],
        end=job["End"],
        queue_seconds=int((start - submit).total_seconds()),
        seconds=seconds,
        card_hours=seconds / 3600,
        cpu_hours=4 * seconds / 3600,
        gpu_cny=gpu,
        cpu_cny=cpu,
        estimated_cny=gpu + cpu,
        invoice=None,
        grant=g,
        updates=0,
        remote_files=files,
        retrieved_bytes=size,
        no_supplement=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    proof = verify(args.root.resolve(), args.tables.resolve())
    route.write(args.tables / "receipt.json", route.encode(proof))
    print(proof)
