"""Bounded continuation of the smoother weather experiment, not the cross stress test."""

import json
import os
import platform
import re
import resource
import sys
import tempfile
import time
import traceback
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import quota, remote
from ..winter import chain, forcing, run

BASE = quota.RT / "outputs/research/compact-renew-7ad17f81"


def read(folder, code, sample):
    name = "sample" if sample else "annual"
    info = run.load(folder, code, name)
    verify(info["folder"] == str(folder) and info["prefix"]["receipt"] == chain.REPEAT.receipt, "prefix identity")
    verify(info["cold_step"] == chain.STEP1 and info["prefix"]["december"]["state"] == chain.END, "anchor digests")
    verify(sha((folder / "step1.pkl").read_bytes()) == info["origin"]["first_half_hour_sha"], "staged first step")
    if sample:
        verify(info["observed_days"] == 1 and "years" not in info, "sample only")
    else:
        chain.check(folder, info, chain.REPEAT)
        verify(info["complete_50"] and info["through"] == 2010, "incomplete chain")
    print("read", name, code, info["cold_step"], info.get("through"), flush=True)


def main(args):
    mode, code, label, action = args
    sample = mode == "sample"
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    verify(
        re.fullmatch("[0-9a-f]{40}", code)
        and action in ("measure", "read")
        and len(os.sched_getaffinity(0)) == 1
        and BASE.resolve(strict=True) == BASE
        and Path.cwd() == Path(__file__).resolve().parents[3],
        "checkout or action",
    )
    if sample:
        verify(not job and re.fullmatch("ibtest0[1-4]", host) and re.fullmatch("sample-[0-9]{2}", label), "sample")
    else:
        verify(
            mode == "annual"
            and job
            and job.isdigit()
            and os.getenv("SLURM_JOB_PARTITION") == "cnall"
            and re.fullmatch("repeat-[0-9]{2}", label),
            "annual",
        )
    folder = BASE / label
    verify(folder.resolve() == folder and not folder.is_symlink(), "alias")
    if action == "read":
        return read(folder, code, sample)
    start, cpu = time.monotonic(), time.process_time()
    folder.mkdir()
    log = dict(
        arm=mode,
        code=code,
        host=host,
        job=job,
        folder=str(folder),
        files={},
        release=False,
        created=time.time(),
        finished=False,
        input={},
    )
    try:
        log["capacity"] = quota.capture(folder, 1200 if sample else 9000, paired=True)
        log["runtime"] = remote.environment()
        years = 2 if sample else 50
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            with forcing.bind("repeat", Path(temp), log["input"], years=years) as (state, days, ctx):
                log["prepared"] = time.monotonic() - start
                log["input"] = json.loads(run.encode(log["input"]))
                log["january"] = state["january"]
                print("repeat", mode, years, log["prepared"], flush=True)
                if sample:
                    # Cold day, all numeric December leaves, old 422-day audit. No substitution or continuation.
                    chain.origin(ctx, folder, log, chain.REPEAT, years=2)
                    log["observed_days"] = 1
                else:
                    chain.extend(folder, ctx, days, log, chain.REPEAT)
        log["finished"] = True
    except Exception:
        log["failure"] = traceback.format_exc()
        raise
    finally:
        log.update(
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        data = run.encode(log)
        with (folder / "run.json").open("xb") as stream:
            stream.write(data)
        if log["finished"]:
            with (folder / "receipt").open("x") as stream:
                stream.write(sha(data) + "\n")
        print(mode, log["finished"], log["wall_s"], log["rss_kib"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
