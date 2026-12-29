"""One bounded research arm per process, exclusive output and explicit readback."""

import argparse
import json
import os
import platform
import re
import resource
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import quota, remote
from . import column, forcing

BASE = quota.RT / "outputs/research/compact-winter-99dea913"


def encode(x):
    def numeric(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    return (json.dumps(x, sort_keys=True, allow_nan=False, indent=2, default=numeric) + "\n").encode()


def load(folder, code, arm):
    data = (folder / "run.json").read_bytes()
    verify((folder / "receipt").read_text().strip() == sha(data), "record integrity")
    info = json.loads(data)
    verify(info["code"] == code and info["arm"] == arm and info["finished"] and not info["release"], "identity")
    for stem, pin in info["files"].items():
        arrays = pkg.read_npz(folder / (stem + ".npz"), pin)
        verify(all(v.dtype.kind in "biuf" and np.isfinite(v).all() for v in arrays.values()), "invalid archive")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[*forcing.POINTS, "full-probe", "full-cross", "full-snow319", "full-snow329"])
    parser.add_argument("label")
    parser.add_argument("code")
    parser.add_argument("action", choices=["measure", "read"])
    args = parser.parse_args()
    code, arm = args.code, args.arm
    verify(re.fullmatch("[a-f0-9]{40}", code) and re.fullmatch("[a-z][a-z0-9-]{1,39}", args.label), "bad identity")
    verify(len(os.sched_getaffinity(0)) == 1, "need one CPU")
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    verify(
        (not job and re.fullmatch("ibtest0[1-4]", host))
        or (job and job.isdigit() and os.getenv("SLURM_JOB_PARTITION") == "cnall"),
        "compute nodes only",
    )
    verify(BASE.resolve() == BASE and Path.cwd().resolve() == Path(__file__).resolve().parents[3], "working tree")
    folder = BASE / args.label
    verify(folder.resolve() == folder, "unexpected run path")
    if args.action == "read":
        info = load(folder, code, arm)
        print("verified", arm, info["files"], info.get("ctrl_exact"), flush=True)
        return
    start = time.monotonic(), time.process_time()
    folder.mkdir()
    log = dict(
        arm=arm,
        code=code,
        host=host,
        job=job,
        folder=str(folder),
        files={},
        release=False,
        created=time.time(),
        finished=False,
    )
    try:
        log["capacity"] = quota.capture(folder, 7200 if job else 1200, paired=True)
        log["runtime"] = remote.environment()
        log["input"] = {}
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            case = "cross" if arm == "full-probe" else arm.removeprefix("full-")
            years = 31 if case == "plus" else (1 if case.startswith("snow") else 2)
            with forcing.bind(case, Path(temp), log["input"], years=years) as (start_state, days, ctx):
                log["prepared"] = time.monotonic() - start[0]
                print(arm, "input ready", log["input"]["reset_steps"][0], log["prepared"], flush=True)
                if arm.startswith("full-"):
                    from . import native

                    native.full(folder, ctx, days, log, probe=arm == "full-probe", snow=case.startswith("snow"))
                else:
                    column.experiment(arm, folder, start_state, days, log, baseline=arm in ("warm", "natural"))
                    verify(log["ctrl_exact"], "observation or restart changed the column")
        log["finished"] = True
    except Exception:
        log["failure"] = traceback.format_exc()
        raise
    finally:
        log.update(
            wall_s=time.monotonic() - start[0],
            cpu_s=time.process_time() - start[1],
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        data = encode(log)
        with (folder / "run.json").open("xb") as stream:
            stream.write(data)
        if log["finished"]:
            with (folder / "receipt").open("x") as stream:
                stream.write(sha(data) + "\n")
            load(folder, code, arm)
        print(arm, "finished", log["finished"], log["wall_s"], log["rss_kib"], flush=True)


if __name__ == "__main__":
    main()
