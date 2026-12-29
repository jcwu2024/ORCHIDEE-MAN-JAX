"""Remote single-core workers. No scheduler calls and no automatic retries."""

import gc
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..supply import quota, remote
from . import annual, cohort, continuation, events, records, schedule, witness

BASE = quota.RT / "outputs/research/compact-renew-7ad17f81"


def room():
    with open("/proc/meminfo") as f:
        return int(next(s for s in f if s.startswith("MemAvailable:")).split()[1]) // 1024


def usage():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def verify_site(home, code, key, scope):
    log, pin = records.read(home, code, key, scope)
    if log["status"] in ("complete", "probe"):
        n = log["validated_days"]
        hist = records.load(home, log, "history")
        np.testing.assert_array_equal(hist["clock"], np.arange(1, n + 1) * 48)
        end = records.load(home, log, "dec")
        jan = records.load(home, log, "jan")
        np.testing.assert_array_equal(jan["column.clock"], np.arange(n // 365) * 17520 + 48)
        np.testing.assert_array_equal(jan["column.plant.carbon"], hist["carbon"][::365])
        np.testing.assert_array_equal(end["column.clock"], np.arange(1, 1 + n // 365) * 17520)
        np.testing.assert_array_equal(end["column.plant.carbon"], hist["carbon"][364::365])
        verify(
            hist["days"].shape == (n, 10)
            and hist["bits"].shape == (n, 48)
            and not any(events.flag(hist["bits"], k).any() for k in events.BAD),
            "time or closure",
        )
        verify(log["restarts"] and all(d["bits_different"] == 0 for d in log["restarts"].values()), "restart")
        if scope == "pilot":
            verify(n == 730 and log["status"] == "probe", "preflight scope")
    if log.get("witness", {}).get("read_ok"):
        witness.reread(home, log)
    return log, pin


def attempt(home, key, spec, meta, assets, deadline):
    t = time.monotonic()
    cpu = time.process_time()
    log = dict(
        **meta, key=key, input={}, files={}, label=spec["label"], scope=spec["scope"], status="error", release=False
    )
    try:
        print("begin", key, round(time.time()), room(), flush=True)
        with tempfile.TemporaryDirectory(dir=home) as td:
            start, days = assets.bind(key, Path(td), log["input"], 2 if spec["scope"] == "pilot" else 50)
        log.update(prepared_s=time.monotonic() - t)
        print("bound", key, log["prepared_s"], flush=True)
        annual.run(home, start, days, log, deadline=deadline)
        log["forward_s"] = time.monotonic() - t
        log["cpu_forward_s"] = time.process_time() - cpu
        if key in cohort.WITNESSES and spec["scope"] in ("pilot", "probes") and log["validated_days"] >= 730:
            try:
                if spec["scope"] != "pilot":
                    verify(deadline - time.time() > 520, "insufficient room for readout")
                prototype = witness.run(home, start, days, log)
                if log["input"]["group"] == "leaf":
                    continuation.replay(home, log, start, days, prototype)
            except Exception:
                log["observation_failure"] = traceback.format_exc()
                print("readout", key, log["observation_failure"], flush=True)
    except Exception:
        log.update(status="error", error=traceback.format_exc())
        print("isolate", key, log["error"], flush=True)
    log.update(wall_s=time.monotonic() - t, cpu_s=time.process_time() - cpu, rss_kib=usage())
    pin = records.seal(home, log)
    print("seal", key, log["status"], log.get("through"), round(log["wall_s"], 2), log["rss_kib"], pin, flush=True)
    return dict(key=key, pin=pin, status=log["status"], readout=log.get("witness", {}).get("read_ok", False))


def role_dir(base, key):
    return base / cohort.roster()[key]["role"] / key


def read_rank(base, rank, spec, code):
    root = base / ("rank-" + str(rank))
    raw = (root / "report.sha").read_text().strip()
    report = records.data(root / "report.json", raw)
    verify(report["spec"] == spec and report["rank"] == rank, "worker ticket")
    problems = []
    for row in report["results"]:
        key = row["key"]
        log, pin = verify_site(role_dir(base, key), code, key, spec["scope"])
        verify(row["pin"] == pin and row["status"] == log["status"] and log["rank"] == rank, "worker identity")
        if row["status"] in ("error", "short") or "observation_failure" in log:
            problems.append(key)
        print("read", rank, key, row["status"], log.get("through"), pin, flush=True)
    if spec["scope"] == "pilot":
        key = spec["keys"][0]
        log, pin = verify_site(role_dir(base, key), code, key, "pilot")
        verify(
            not problems
            and log["status"] == "probe"
            and log["witness"]["read_ok"]
            and log["witness"]["unchanged"]
            and log["late"]["1962"]["exact"]
            and not log["witness"]["vs_panel"]["bits_different"],
            "pilot verification",
        )
        proof = dict(
            code=code,
            label=spec["label"],
            site=key,
            receipt=pin,
            rank_record=raw,
            roster=cohort.ROSTER,
            witness=True,
            pilot_only=True,
            release=False,
        )
        token = records.write(base / "pilot.json", records.encode(proof))
        print("pilot", token, flush=True)
    verify(not problems, ("incomplete", problems))


def execute(base, rank, spec, code):
    root = base / ("rank-" + str(rank))
    root.mkdir()
    pilot = spec["scope"] == "pilot"
    deadline = int(os.getenv("RENEW_END", "0"))
    verify(pilot or deadline - time.time() > 200, "deadline")
    meta = dict(
        rank=rank,
        job=os.getenv("SLURM_JOB_ID"),
        host=platform.node(),
        code=code,
        cpu=next(iter(os.sched_getaffinity(0))),
        created=int(time.time()),
    )
    sha = quota.capture(root, spec["seconds"] + 480, paired=True)
    env = remote.environment()
    assets = cohort.Assets()
    results = []
    start = time.monotonic()
    for key in schedule.priorities(spec, rank, assets.rows):
        if not pilot and (deadline - time.time() < 560 or room() < 4096):
            print("pause", rank, deadline - time.time(), room(), flush=True)
            break
        folder = role_dir(base, key)
        if not schedule.claim(folder):
            continue
        results.append(attempt(folder, key, spec, meta, assets, None if pilot else deadline))
        gc.collect()
    log = dict(
        **meta, spec=spec, capacity=sha, env=env, results=results, rss_kib=usage(), elapsed_s=time.monotonic() - start
    )
    pin = records.write(root / "report.json", records.encode(log))
    records.write(root / "report.sha", (pin + "\n").encode())
    print("exit", rank, len(results), pin, flush=True)


def main(args):
    mode, code, label, token = args
    verify(re.fullmatch(r"(pilot|probes|panel)-[0-9]{2}", label) and mode in ("run", "read", "verify"), "action")
    spec = schedule.validate(records.data(BASE / ("ticket-" + label + ".json"), token))
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    verify(
        spec["label"] == label
        and spec["code"] == code
        and len(os.sched_getaffinity(0)) == 1
        and BASE.resolve(strict=True) == BASE
        and Path.cwd() == Path(__file__).resolve().parents[3],
        "execution path",
    )
    rank = int(os.getenv("SLURM_PROCID", "0"))
    if spec["scope"] == "pilot" or mode == "verify":
        verify(not job and re.fullmatch("ibtest0[1-4]", host), "test host")
    else:
        verify(
            job
            and job.isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and int(os.environ["SLURM_NTASKS"]) == spec["ranks"],
            "allocation",
        )
    if spec["preflight"]:
        proof = records.data(BASE / ("proof-" + label + ".json"), spec["preflight"])
        verify(
            proof["code"] == code and proof["roster"] == cohort.ROSTER and proof["pilot_only"] and not proof["release"],
            "preflight token",
        )
        verify(
            records.read(role_dir(BASE / proof["label"], proof["site"]), code, proof["site"], "pilot", tables=False)[1]
            == proof["receipt"],
            "different pilot",
        )
    if mode == "verify":
        remote.environment()
        cohort.Assets()
        print("verified", token, len(spec["keys"]), spec["maximum_core_seconds"])
    elif mode == "run":
        execute(BASE / label, rank, spec, code)
    else:
        read_rank(BASE / label, rank, spec, code)


if __name__ == "__main__":
    main(sys.argv[1:])
