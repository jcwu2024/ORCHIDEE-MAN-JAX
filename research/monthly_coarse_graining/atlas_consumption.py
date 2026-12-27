"""Reconcile paid D9 CPU allocations against verified logs and the 40 predeclared cases.

This is offline readback only. Count each array task once (no .batch, .extern
or .0 double billing), including failures. Distinguish tariff estimates from
billing statements, two-year platform control from actual 50-year returns,
and scheduler completions from usable comparisons.
"""

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import atlas_audit as audit
from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_remote as remote
from . import atlas_solar as solar
from . import teacher50_store as store
from .delivery_capture import sha, verify

ROW = re.compile(r"(\d+)_(0|[1-9]\d*)")
RATE = 0.05
LIMIT = 21600
COST_LIMIT = 12


def rows(text, jobs):
    records = []
    for line in text.splitlines():
        parts = line.split("|")
        if not line or "." in parts[0]:
            continue
        m = ROW.fullmatch(parts[0])
        verify(m and len(parts) == 12, "sacct schema")
        job, i = map(int, m.groups())
        verify(0 <= i < len(remote.SITES) and job == jobs[0 if not i else 1 if i < 4 else 2], "unauthorized job")
        key, state, code, elapsed, n, node, _, _, submit, start, end, cpu_seconds = parts
        elapsed = int(elapsed)
        verify(
            n == "1"
            and state not in ("RUNNING", "PENDING", "COMPLETING")
            and elapsed >= 0
            and int(cpu_seconds) == elapsed,
            "allocation not closed / CPU count",
        )
        wait = None
        if start not in ("Unknown", "None", ""):
            wait = int((datetime.fromisoformat(start) - datetime.fromisoformat(submit)).total_seconds())
            verify(wait >= 0 and datetime.fromisoformat(end) >= datetime.fromisoformat(start), "scheduler times")
        s = remote.SITES[i]
        records.append(
            dict(
                index=i,
                task=key,
                site=s,
                role="train" if s in plan.TRAIN else "dev",
                soil=plan.SITES[s],
                purpose="trajectory" if i else "platform",
                state=state,
                exit=code,
                node=node,
                submit=submit,
                start=start,
                end=end,
                wait_s=wait,
                seconds=elapsed,
                over_6h=elapsed > LIMIT,
                tariff_cny=RATE * elapsed / 3600,
            )
        )
    return records


def costs(records, *, final):
    idx = [x["index"] for x in records]
    verify(len(idx) == len(set(idx)) and records, "empty or repeated task")
    if final:
        verify(set(idx) == set(range(40)), "sacct gaps")
    bill = sum(x["seconds"] for x in records)
    outstanding = (40 - len(idx)) * LIMIT
    cost = RATE * bill / 3600
    return dict(
        tasks=len(records),
        missing=sorted(set(range(40)) - set(idx)),
        states=dict(Counter(r["state"] for r in records)),
        seconds=bill,
        allocated_core_hours=bill / 3600,
        tariff_estimate_cny=cost,
        tariff_cny_per_core_hour=RATE,
        worst_including_unreported_cny=RATE * (bill + outstanding) / 3600,
        over_limit=cost > COST_LIMIT,
        estimate_only=True,
        total_wait_seconds=sum(x["wait_s"] or 0 for x in records),
        process_overruns=[r["task"] for r in records if r["over_6h"]],
    )


def inputs(path):
    seen = set()
    for entry in path.with_suffix(".sha256").read_text("ascii").splitlines():
        digest, file = entry.split("  ", 1)
        verify(re.fullmatch(r"[a-zA-Z0-9._-]+", file) and file not in seen, "unsafe or duplicate log")
        verify(sha((path.parent / file).read_bytes()) == digest, "changed Slurm evidence")
        seen.add(file)
    verify(path.name in seen, "unbound sacct")
    return seen


def returned(home, record, path, logs):
    i = record["index"]
    tag = f"native-{i:02}"
    folder = home / "remote"
    log = "atlas-" + record["task"] + ".out"
    result = dict(checked=False, comparable=False, status="no complete return")
    if record["state"] != "COMPLETED":
        verify(not (folder / (tag + ".checked.json")).exists(), "return for failed allocation")
        return result
    verify(record["exit"] == "0:0" and log in logs, "missing completion log")
    lines = (path.parent / log).read_text("utf8").splitlines()
    entries = [line.split() for line in lines if line.startswith("D9 archive ")]
    verify(len(entries) == 1 and entries[0][2] == tag + ".tar.gz", "unexpected archive count")
    _, _, name, n, token = entries[0]
    marker = folder / (tag + ".checked.json")
    if not marker.exists():
        return dict(result, status="pending readback")
    m = json.loads(marker.read_bytes())
    source, pin = store.sealed(folder / tag, m["run"])
    alloc = source["allocation"]
    verify(
        sha((folder / name).read_bytes()) == token == m["archive"]
        and int(n) == m["bytes"]
        and m["site"] == record["site"] == source["site"]
        and m["days"] == (18250 if i else 730)
        and alloc["SLURM_CPUS_PER_TASK"] == "1"
        and alloc["SLURM_ARRAY_JOB_ID"] + "_" + alloc["SLURM_ARRAY_TASK_ID"] == record["task"],
        "cross-task evidence",
    )
    result.update(
        checked=True, status="pending comparison", native=pin, archive=token, bytes=m["bytes"], days=m["days"]
    )
    if not (home / "checks" / tag / "complete.json").exists():
        return result
    check, rpin = audit.reviewed(home, record["site"]) if i else store.sealed(home / "checks" / tag)
    verify(
        check["native"] == pin and check["protocol"] == plan.PROTOCOL and check["site"] == m["site"],
        "different native run",
    )
    match = solar.compatible(check)
    result.update(comparable=match, comparison=rpin, compatibility=check["compatibility"])
    if not i:
        result.update(status="platform control")
    elif "comparison" in check:
        diff = check["comparison"]
        result.update(
            status="compact alert" if diff["alert"] else "within six-field budget",
            signed_days_disagree=diff["sign_days"],
            max_abs_daily=max(diff["max_by_field"]),
            max_AGB=diff["max_annual"][0],
            max_BGB=diff["max_annual"][1],
        )
    else:
        result.update(status="no compact output", reason=check["absence"])
    if not match:
        result.update(status="input mismatch")
    return result


def run(a):
    data.active(a.root)
    home = a.root / data.OUT
    jobs = (17731122, 17731256, a.third)
    verify(len(set(jobs)) == 3 and (not a.final or a.third > 0), "three independent array allocations")
    records = []
    receipts = {}
    for f in sorted((home / "remote/slurm").glob("*/*.sacct")):
        logs = inputs(f)
        receipts[f.parent.name] = sha(f.with_suffix(".sha256").read_bytes())
        for r in rows(f.read_text("ascii"), jobs):
            r.update(returned(home, r, f, logs))
            records.append(r)
    records.sort(key=lambda r: r["index"])
    summary = costs(records, final=a.final)
    summary.update(
        comparison_counts=dict(Counter(x["status"] for x in records)),
        comparable_50y=dict(Counter(x["role"] for x in records if x["index"] and x["comparable"])),
        archive_bytes=sum(x.get("bytes", 0) for x in records),
    )
    print(summary, flush=True)
    if a.final:
        verify(not any(r["status"].startswith("pending") for r in records), "outstanding receipt")
        dest = home / "accounting" / f"slurm-{a.final:02}"
        dest.mkdir(exist_ok=False, parents=True)
        table = dest / "tasks.tsv"
        with table.open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), delimiter="\t", lineterminator="\n"
            )
            w.writeheader()
            w.writerows(records)
        print(
            store.seal(
                dest,
                dict(
                    protocol=plan.PROTOCOL,
                    split=plan.SPLIT_SHA,
                    physics=plan.meta.TREE,
                    source=sha(Path(__file__).read_bytes()),
                    inputs=receipts,
                    jobs=jobs,
                    table=sha(table.read_bytes()),
                    summary=summary,
                    records=records,
                ),
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--third", type=int, default=0)
    p.add_argument("--final", type=int, default=0, choices=range(10))
    run(p.parse_args())
