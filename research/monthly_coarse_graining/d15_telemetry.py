"""Read D15 Slurm allocations, V100 process samples and already captured compiler evidence."""

import csv
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import fmean

from . import d15_plan as plan
from . import d15_profile as profile
from .delivery_capture import verify

LOCAL = timezone(timedelta(hours=8))


def allocation(lines, job):
    # The outer allocation is the billable entity. Task, batch and extern
    # records are different views of the same time and must not be added.
    header = next(x for x in lines if x.startswith("JobID|"))
    rows = list(csv.DictReader([header, *(x for x in lines if x.startswith(job + "|"))], delimiter="|"))
    verify(len(rows) == 1, "missing or repeated Slurm allocation")
    r = rows[0]
    elapsed = int(r["ElapsedRaw"])
    limit = int(r["TimelimitRaw"]) * 60
    submit, start, end = (datetime.fromisoformat(r[k]) for k in ("Submit", "Start", "End"))
    verify(
        r["Partition"] == "gnall"
        and r["JobName"] == "orchid-d15-v100"
        and r["AllocCPUS"] == "2"
        and r["AllocTRES"] == "billing=2,cpu=2,gres/gpu=1,node=1"
        and 0 < elapsed <= limit
        and (end - start).total_seconds() == elapsed
        and submit <= start
        and r["State"] in ("COMPLETED", "FAILED", "TIMEOUT")
        and (r["ExitCode"] == "0:0") == (r["State"] == "COMPLETED"),
        "unexpected allocation",
    )
    return dict(
        job=job,
        host=r["NodeList"],
        state=r["State"],
        exit=r["ExitCode"],
        submit=r["Submit"],
        start=r["Start"],
        end=r["End"],
        queue_s=int((start - submit).total_seconds()),
        elapsed_s=elapsed,
        limit_s=limit,
        gpu_h=elapsed / 3600,
        cpu_h=2 * elapsed / 3600,
        estimated_cny=elapsed * (2.20 + 2 * 0.05) / 3600,
    )


def samples(lines):
    """NVML pmon in local time, one visible GPU, process-level samples."""
    by_pid = defaultdict(list)
    for line in lines:
        v = line.split()
        if not v or v[0].startswith("#") or not v[0].isdigit() or v[3] == "-":
            continue
        verify(v[2] == "0" and v[4] == "C" and len(v) >= 11, "pmon layout")
        t = datetime.strptime(" ".join(v[:2]), "%Y%m%d %H:%M:%S").replace(tzinfo=LOCAL).timestamp()
        by_pid[int(v[3])].append((t, None if v[5] == "-" else int(v[5]), None if v[9] == "-" else int(v[9])))
    return by_pid


def activity(records, row):
    cfg = row["config"]
    valid = records.get(cfg["pid"], [])
    # Ignore both edges of warm calls. P runtimes under one second do not
    # provide a full interior sampling interval; report them as unobserved.
    hot = [
        sm
        for t, sm, _ in valid
        if sm is not None and any(x["start"] + 1 <= t <= x["stop"] - 1 for x in row["replays"][1:])
    ]
    return dict(
        probe=cfg["key"],
        pid=cfg["pid"],
        samples=len(valid),
        process_fb_max_mib=max((m for _, _, m in valid if m is not None), default=None),
        warm_samples=len(hot),
        warm_sm_pct=fmean(hot) if hot else None,
        replay_peak_bytes=row["memory"]["device"]["peak_bytes_in_use"],
        pipeline_peak_bytes=row.get("pipeline_memory", {}).get("device", {}).get("peak_bytes_in_use"),
    )


def collect(home, jobs, rows):
    device = home / "device"
    logs = home / "logs"
    ledger, utilization, kernels, launches = [], [], [], []
    for version, job in jobs.items():
        charge = allocation((logs / f"v100-close-{job}.log").read_text(encoding="utf-8-sig").splitlines(), job)
        ledger.append(charge)
        capture = device / "slurm"
        out = (capture / f"v100-{job}.out").read_text(encoding="utf8")
        launched = dict(re.findall(r"^launch ([\w-]+) (\d+)$", out, re.M))
        exits = re.findall(r"^exit ([\w-]+) (\d+) (\d+)$", out, re.M)
        verify(len(launched) == len(exits) and launched, "incomplete probe launcher")
        for key, code, stop in exits:
            ok = code == "0"
            verify(key.startswith(version + "-gpu-") and (key in rows) == ok, "mismatched probe return")
            if ok:
                cfg = rows[key][0]["config"]
                verify(cfg["job"] == job and cfg["host"] == charge["host"], "different job or node")
                verify(f"signed {key} {rows[key][0]['receipt']} " in out, "Slurm vs local receipt")
            launches.append(dict(job=job, probe=key, exit=code, process_s=int(stop) - int(launched[key])))
        if version == "r05":
            pmon = (capture / version / f"pmon-{job}.log").read_text(encoding="utf8").splitlines()
            data = samples(pmon)
            utilization = [activity(data, r) for r, _ in rows.values() if r["config"].get("job") == job]
    verify(sum(r["limit_s"] for r in ledger) == 7140, "unexpected Slurm requests")
    verify(sum(r["estimated_cny"] for r in ledger) <= 4.60, "device budget")
    for mode in ("base", "prefix"):
        stem = f"gpu-{mode}-A-8-pilot-01"
        if "r05-" + stem not in rows:
            continue
        path = device / ("r05-" + stem) / "warm.hlo.gz"
        if path.is_file():
            trace = plan.jread(logs / f"profile-{mode}-01.json")
            (loc,) = (device / ("r03-" + stem) / "trace").rglob("*.trace.json.gz")
            plan.data.checked(loc, trace["sha256"])
            kernels.extend(dict(arm=mode, **sample) for sample in profile.locations(path, trace))
    return dict(allocations=ledger, launches=launches, activity=utilization, kernel_matches=kernels)
