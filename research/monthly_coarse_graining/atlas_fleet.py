"""Finite local D9 production pool. No submissions. Each occupied station/stage is immutable."""

import argparse
import json
import shutil
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

from . import atlas_data as data
from . import atlas_plan as plan
from . import multisoil_common as common
from . import multisoil_restart as restart
from .delivery_capture import verify

STAGES = ("input", "physical", "labels", "control", "cache", "index")
MOD = dict(input="atlas_weather", index="atlas_publish")
# Free physical/commit memory at child dispatch in GiB. Includes working headroom.
FREE = {"input": (12, 13), "cache": (11, 12), "index": (11, 12)}


def now():
    return datetime.now().astimezone().isoformat()


def recipe(root):
    """Full, mutually exclusive spatial production groups. Preserve nominal and unknown cases."""
    imported = set(data.candidates(root))
    retry = set(plan.meta.KNOWN) | {plan.meta.COLD}
    b = [r["site"] for r in plan.published("NET5_QUEUE") if r["task"] == "new_pair"]

    def key(s):
        a = plan.ROWS[s]
        return (max(int(a["warn15"]), int(a["cold_or_snow_1961"])), int(a["njsc"] in ("1", "4")), s)

    rest = sorted(set(plan.TRAIN) - imported - set(b) - retry, key=key)
    dev = sorted(plan.DEV, key=key)
    verify(
        len(b) == 61
        and len(rest) == 293
        and len(dev) == 68
        and set(b + rest + dev) | imported | retry == set(plan.SITES),
        "complete queue",
    )
    return b, rest, dev


def command(a, site, stage, cpu):
    folder = a.root / data.OUT / "sites" / site / (stage + "-01")
    mod = MOD.get(stage, "multisoil_" + stage)
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        __package__ + "." + mod,
        "--root",
        str(a.root),
        "--cache",
        str(a.cache),
        "--cpu",
        str(cpu),
        "--site",
        site,
        "--output",
        str(folder),
    ]
    if stage == "cache":
        cmd.append("--packed")
    if stage == "labels":
        cmd += ["--arms", "base"]
    return cmd


def gate(root, stage):
    ram, commit = restart.capacity()
    disk = shutil.disk_usage(root).free / 2**30
    low = FREE.get(stage, (10, 11))
    verify(disk > 88, "disk reserve")
    return dict(ram=ram, commit=commit, disk=disk, ready=ram >= low[0] and commit >= low[1])


def run(a):
    data.active(a.root)
    b, rest, dev = recipe(a.root)
    eligible = set(b + rest + dev)
    verify(len(a.cpu) == len(set(a.cpu)) and len(a.site) == len(set(a.site)) and set(a.site) <= eligible, "queue scope")
    verify(1 <= len(a.cpu) <= 8, "bounded workers")
    for s in a.site:
        plan.arms(a.root, s)
    home = a.root / data.OUT
    logs = home / "logs"
    logs.mkdir(exist_ok=True)
    todo = deque((s, 0) for s in a.site)
    active = {}
    success = []
    bad = []
    blocked = last = 0.0
    while todo or active:
        for k, (proc, s, i, stream) in tuple(active.items()):
            status = proc.poll()
            if status is None:
                continue
            print(json.dumps(dict(finish=now(), exit=status)), file=stream)
            stream.close()
            del active[k]
            if status:
                bad.append((s, STAGES[i], status))
                print(now(), "failed", s, STAGES[i], status, flush=True)
            else:
                todo.appendleft((s, i))
        if not todo or len(active) >= len(a.cpu):
            sleep(1)
            continue
        s, i = todo[0]
        stage = STAGES[i]
        path = home / "sites" / s / (stage + "-01")
        log = logs / f"{s}-{stage}-01.txt"
        if (path / "complete.json").is_file():
            r, pin = common.verified(path, s, stage)
            todo.popleft()
            if stage == "control" and not r["passed"]:
                bad.append((s, stage, "instrument drift"))
                continue
            if stage == ("physical" if s in plan.DEV else "index"):
                success.append(s)
                print(now(), "ready", s, stage, pin, flush=True)
            else:
                todo.appendleft((s, i + 1))
            continue
        if path.exists() or log.exists():
            bad.append((s, stage, "prior occupied"))
            todo.popleft()
            continue
        cap = gate(a.root, stage)
        if not cap["ready"] or monotonic() - last < 3:
            if monotonic() - blocked >= 120:
                print(now(), "resource check", cap, len(active), len(todo), flush=True)
                blocked = monotonic()
            sleep(2)
            continue
        cpu = next(k for k in a.cpu if k not in active)
        cmd = command(a, s, stage, cpu)
        stream = log.open("x", encoding="utf8")
        print(json.dumps(dict(start=now(), command=cmd, free_gib=cap)), file=stream, flush=True)
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        todo.popleft()
        active[cpu] = (proc, s, i, stream)
        last = monotonic()
        print(now(), "start", s, stage, cpu, proc.pid, len(success), len(bad), len(todo), flush=True)
    print("finished", len(success), bad, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", nargs="+", required=True, choices=plan.SITES)
    p.add_argument("--cpu", nargs="+", type=int, required=True)
    for name in ("root", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
