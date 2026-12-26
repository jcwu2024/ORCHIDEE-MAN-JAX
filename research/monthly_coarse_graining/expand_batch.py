"""One bounded D6 or D7 lane. No overwrite, implicit recovery or group changes."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

from . import expand_plan
from . import multisoil_common as common
from . import multisoil_restart as restart
from .delivery_capture import verify

plan = common.expand_plan if common.CAMPAIGN else expand_plan
PHASES = {
    "compact": ("input", "physical", "labels", "control", "cache"),
    "native": ("native",),
    "compare": ("pairs",),
}
LIMITS = {"native": (16, 18), "input": (12, 14), "compare": (8, 9)}


def space(root, phase):
    ram, commit = restart.capacity()
    free = shutil.disk_usage(root).free / 2**30
    minimum = LIMITS.get(phase, (10, 12))
    return dict(physical=ram, commit=commit, disk=free, ready=ram >= minimum[0] and commit >= minimum[1] and free > 88)


def wait(root, phase):
    start = perf_counter()
    while True:
        cap = space(root, phase)
        if cap["ready"]:
            return dict(**cap, wait_s=perf_counter() - start)
        verify(cap["disk"] > 88 and perf_counter() - start < 3600, "resource limit")
        print("defer", phase, cap, flush=True)
        sleep(30)


def now():
    return datetime.now().astimezone().isoformat()


def stage_command(root, cache, cpu, site, stage, output):
    module = "restart" if stage == "native" else stage
    cmd = [sys.executable, "-B", "-u", "-m", f"{__package__}.multisoil_{module}",
           "--root", str(root), "--cache", str(cache), "--cpu", str(cpu),
           "--output", str(output), "--site", site]
    if stage == "labels":
        cmd.extend(("--arms", *plan.arms(root, site)))
    if stage == "cache":
        cmd.append("--packed")
    return cmd


def run(a):
    verify(common.PLAN == plan.PROTOCOL and common.CAMPAIGN == plan.NAME, "set ORCHIDEE_HYBRID_CAMPAIGN")
    verify(len(set(a.site)) == len(a.site), "duplicate selection")
    for site in a.site:
        common.scope(site)
        plan.arms(a.root, site)
    out = a.root / common.OUT
    (out / "logs").mkdir(parents=True, exist_ok=True)
    failures = []
    for site in a.site:
        folder = common.station(a.root, site)
        for stage in PHASES[a.lane]:
            name = stage + "-01"
            path = folder / name
            if (path / "complete.json").exists():
                r, pin = common.verified(path, site, stage)
                if stage == "labels":
                    verify(set(r["arms"]) == set(plan.arms(a.root, site)), "partial prior run")
                print("existing", site, stage, pin, flush=True)
                continue
            log = out / "logs" / f"{site}-{name}.txt"
            if path.exists() or log.exists():
                print("occupied", site, stage, flush=True)
                failures.append([site, stage, "occupied"])
                break
            if stage == "pairs":
                for key in ("native", "input", "physical", "labels", "control"):
                    common.verified(folder / f"{key}-01", site, key)
            cap = wait(a.root, stage)
            cmd = stage_command(a.root, a.cache, a.cpu, site, stage, path)
            print("starting", now(), site, stage, cap, flush=True)
            with log.open("x", encoding="utf-8") as stream:
                print(json.dumps(dict(start=now(), command=cmd, free_gib=cap)), file=stream, flush=True)
                code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
                print(json.dumps(dict(finish=now(), exit=code)), file=stream)
            if code:
                failures.append([site, stage, code])
                print("stopped site", site, stage, code, flush=True)
                break
            r, pin = common.verified(path, site, stage)
            print("complete", site, stage, pin, r["wall_s"], flush=True)
            if stage in ("control", "pairs") and not r["passed"]:
                failures.append([site, stage, "not aligned"])
                break
    print("finished", a.lane, "exceptions", failures, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--site", required=True, nargs="+", choices=plan.SITES)
    parser.add_argument("--lane", required=True, choices=PHASES)
    raise SystemExit(run(parser.parse_args()))
