"""Single-allocation paper verification. No training, station fit or reference fallback."""

import gc
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import inventory
from ..renewal import campaign, records, schedule
from ..supply import quota, remote
from . import station
from .inputs import OUTPUT, TAG, WORK, PaperAssets, population

SAMPLE = ("141.0-075.0", "319.0-057.0", "249.0-113.0")
BUDGET = 160 * 3600
FULL = (24, 20400, 4)
RESERVED = 2 * 11700
FLOOR = dict(kib=24 * 2**20, entries=24000)


def space(folder, horizon):
    token = quota.capture(folder, horizon, paired=True)
    observed = quota.capacity(
        *quota.receipt(folder, token), now=int(time.time()), horizon=horizon, disk=os.statvfs(folder), minimum=FLOOR
    )
    return dict(token=token, observed=observed, horizon=horizon)


def manifest(label, code, proof, rows):
    verify(re.fullmatch("[a-f0-9]{40}", code) and len(rows) == 669, "version or scope")
    if re.fullmatch("pilot-[0-9]{2}", label):
        verify(proof == "-" and all(rows[k]["isolation"] == "train" for k in SAMPLE), "pilot")
        return dict(keys=list(SAMPLE), ranks=1, seconds=1800, per_node=1, pilot=True)
    verify(
        re.fullmatch("panel-[0-9]{2}", label) and re.fullmatch("pilot-[0-9]{2}:[a-f0-9]{64}", proof),
        "need genuine pilot",
    )
    pilot, digest = proof.split(":")
    signed = records.data(OUTPUT / pilot / "read-0.json", digest)
    verify(
        signed["code"] == code
        and signed["label"] == pilot
        and signed["keys"] == list(SAMPLE)
        and signed["ok"]
        and signed["plan"] == inventory.PLAN
        and signed["pilot"]
        and not signed["release"],
        "unverified pilot",
    )
    if label == "panel-01":
        keys = list(rows)
        ranks, seconds, per_node = FULL
        used = RESERVED
    else:
        # Recovery has its own closed, content-addressed inventory in a new directory.
        data = records.data(OUTPUT / ("restore-" + label + ".json"), os.environ["RESTORE_PIN"])
        verify(data["version"] == code and data["proof"] == proof, "unmatched recovery")
        keys = data["keys"]
        verify(len(keys) == len(set(keys)) and set(keys) <= rows.keys() and keys, "recovery scope")
        ranks, seconds, per_node, used = [data[k] for k in ("ranks", "seconds", "per_node", "used")]
        verify(
            1 <= per_node <= 4
            and 0 < ranks <= min(24, len(keys))
            and ranks % per_node == 0
            and 300 <= seconds <= 20400
            and 0 <= used < BUDGET,
            "recovery resource bounds",
        )
    verify(used + ranks * seconds <= BUDGET, "allocation exceeds total envelope")
    return dict(keys=keys, ranks=ranks, seconds=seconds, per_node=per_node, pilot=False, used=used)


def order(keys, rows, n, rank):
    """Fixed scalar USDA-2 and indexed USDA tables share formulas, not executable ABIs."""
    verify(0 <= rank < n and len(keys) == len(set(keys)), "rank")
    fixed = [s for s in keys if rows[s]["njsc"] == 2]
    common = set(fixed)
    other = [s for s in keys if s not in common]
    group = round(len(fixed) * n / len(keys))

    def rotate(seq, workers, i):
        own = seq[i::workers]
        taken = set(own)
        return own + [s for s in seq if s not in taken]

    if rank < group:
        return rotate(fixed, group, rank) + other
    return rotate(other, n - group, rank - group) + fixed


def path(base, s, rows):
    return base / rows[s]["isolation"] / s


def confirm(base, rank, code, rows, spec):
    run = base / ("rank-" + str(rank))
    pin = (run / "report.sha").read_text().strip()
    m = records.data(run / "report.json", pin)
    verify(
        m["spec"] == spec and m["code"] == code and m["rank"] == rank and m["job"] == os.getenv("SLURM_JOB_ID"),
        "rank report",
    )
    ok = not m["faults"]
    keys = []
    for item in m["results"]:
        key = item["key"]
        try:
            home = path(base, key, rows)
            verify(records.encode(item) == (home / "seal.json").read_bytes() and item["rank"] == rank, "wrong receipt")
            with station.bundle(home / "column.zip", code, key, rows[key]["isolation"], expected=item["archive"]) as (
                log,
                read,
                _,
            ):
                verify(
                    log["label"] == base.name
                    and log["job"] == m["job"]
                    and log["rank"] == rank
                    and log["status"] == item["status"],
                    "different job",
                )
                station.inspect(log, read, pilot=spec["pilot"])
                ok &= log["status"] in (("probe",) if spec["pilot"] else ("complete", "physical_exit"))
                keys.append(key)
        except Exception:
            print("read failure", key, traceback.format_exc(), flush=True)
            ok = False
    ok &= len(keys) == len(set(keys)) and (not spec["pilot"] or keys == list(SAMPLE))
    report = dict(
        ranks=spec["ranks"],
        rank=rank,
        code=code,
        label=base.name,
        job=m["job"],
        report=pin,
        plan=inventory.PLAN,
        keys=keys,
        pilot=spec["pilot"],
        ok=ok,
        release=False,
    )
    token = records.write(base / f"read-{rank}.json", records.encode(report))
    print("read", rank, len(keys), ok, token, flush=True)
    verify(ok, "incomplete or invalid station(s)")


def execute(base, rank, code, rows, spec):
    folder = base / f"rank-{rank}"
    folder.mkdir()
    capacity = space(folder, spec["seconds"] + 600)
    t = time.monotonic()
    env = remote.environment()
    assets = PaperAssets()
    verify(assets.rows == rows, "changed population")
    pilot = spec["pilot"]
    meta = dict(
        rank=rank,
        job=os.getenv("SLURM_JOB_ID"),
        host=platform.node(),
        code=code,
        label=base.name,
        cpu=next(iter(os.sched_getaffinity(0))),
        scope="pilot" if pilot else "physical",
    )
    sequence = spec["keys"] if pilot else order(spec["keys"], rows, spec["ranks"], rank)
    deadline = None if pilot else int(os.environ["COLUMN_END"])
    results = []
    errors = {}
    room = []
    for s in sequence:
        left = deadline - time.time() if deadline else None
        available = campaign.room()
        if not pilot and (left < 600 or available < 6144):
            print("reserve", rank, left, available, flush=True)
            break
        home = path(base, s, rows)
        if not schedule.claim(home):
            continue
        room.append(available)
        try:
            item = station.attempt(
                home, s, rows[s]["isolation"], meta, assets, 2 if pilot else 50, deadline, observe=pilot
            )
            results.append(item)
        except Exception:
            errors[s] = traceback.format_exc()
            print("packet failure", s, errors[s], flush=True)
        gc.collect()
        # Preserve independent phase controls even when an earlier pilot
        # case failed. confirm() still requires the entire ordered panel.
    report = dict(
        **meta,
        capacity=capacity,
        runtime=env,
        spec=spec,
        results=results,
        faults=errors,
        room=room,
        elapsed=time.monotonic() - t,
        rss_kib=campaign.usage(),
        release=False,
    )
    pin = records.write(folder / "report.json", records.encode(report))
    records.write(folder / "report.sha", (pin + "\n").encode())
    print("end", rank, len(results), len(errors), pin, flush=True)


def main(args):
    mode, code, label, proof = args
    verify(
        re.fullmatch("[0-9a-f]{40}", code)
        and Path.cwd() == WORK.with_name(TAG + "-" + code[:12])
        and len(os.sched_getaffinity(0)) == 1
        and OUTPUT.resolve(strict=True) == OUTPUT,
        "worker identity",
    )
    rows = population()["sites"]
    spec = manifest(label, code, proof, rows)
    rank = int(os.getenv("SLURM_PROCID", "0"))
    job = os.getenv("SLURM_JOB_ID")
    if spec["pilot"]:
        verify(not job and rank == 0 and re.fullmatch(r"ibtest0[1-4]", platform.node().split(".")[0]), "pilot node")
    else:
        verify(
            job
            and job.isdigit()
            and os.getenv("SLURM_JOB_PARTITION") == "cnall"
            and int(os.environ["SLURM_NTASKS"]) == spec["ranks"]
            and 0 <= rank < spec["ranks"]
            and int(os.environ["COLUMN_SECONDS"]) == spec["seconds"]
            and int(os.environ["SLURM_JOB_NUM_NODES"]) * spec["per_node"] == spec["ranks"],
            "Slurm shape",
        )
    base = OUTPUT / label
    verify(base.resolve(strict=True) == base and mode in ("run", "read"), "station root")
    if mode == "run":
        execute(base, rank, code, rows, spec)
    else:
        confirm(base, rank, code, rows, spec)


if __name__ == "__main__":
    main(sys.argv[1:])
