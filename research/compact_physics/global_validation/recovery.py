"""Single job recovery of missing census transactions, with an independently audited pilot.

Preserve the initial edition, including its drain reservations. No entry can claim an
old station until the first job has ended and every final marker has been checked.
"""

import argparse
import gc
import io
import json
import os
import platform
import re
import sys
import time
import traceback
import zipfile

import numpy as np
import psutil

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import resume
from . import cached, dispatch, drivers, station
from . import inventory as inv

ORIGINAL = "17767748"
PRIOR = "49c8b73b12d89e51a9b307d4da377c310310cb657cba59e8d5e62a34536f83c4"
HELD = "b82320c9c4c3da0245c15382e8e11ac39c40e04861cf5ce26db4a08a5fcbc35f"
FIRST = dispatch.OUT
OLD_SAMPLE = FIRST / "pilot-96a4607c791a"
OUT = FIRST.with_name(dispatch.TAG + "-r1")
WP = dispatch.WP.with_name(OUT.name)
AXES = OUT / "clocks.json"
PILOT = OUT / "pilot"
RULE = OUT / "ready.json"
RANKS = 24
PER_NODE = 6
MINIMUM = 900
MAXIMUM = 23400


def partition(sites, held, prior):
    """Exact complement of sealed science outcomes, with a separate list of interrupted attempts."""
    verify(len(sites) == 602 and len(held) == len(set(held)) == 562 and len(prior) == 40, "unexpected population")
    frozen = {v["isolation"] + "/" + k for k, v in sites.items() if k not in prior}
    verify(frozen == set(held) and prior.keys() <= sites.keys(), "unaccounted first attempts")
    done = {
        s for s, v in prior.items() if v["status"] in ("completed", "physical_exit", "forcing_excluded", "audit_failed")
    }
    verify(all(v["status"] in ("interrupted", "task_error") or s in done for s, v in prior.items()), "unaudited site")
    return dict(sealed=sorted(done), recover=sorted(set(prior) - done), queue=sorted(set(sites) - done))


def baseline(sites, binding):
    held = inv.pinned(FIRST / "operations/held-01.txt", HELD).decode().splitlines()
    prior = {}
    for site, row in sorted(sites.items()):
        folder = FIRST / row["isolation"] / site
        verify(folder.is_dir() and folder.resolve() == folder, "first path")
        if row["isolation"] + "/" + site in held:
            verify(not any(folder.iterdir()), "reservation filled")
            continue
        ident = dispatch.identity(binding, row, 50)
        started = json.loads((folder / "start.json").read_bytes())
        verify(started["identity"] == ident and started["launch"]["job"] == ORIGINAL, "first attempt")
        if (folder / "terminal.json").exists():
            rec = station.check(folder, ident)
            verify(rec["launch"] == started["launch"], "foreign receipt")
            prior[site] = dict(status=rec["status"], pin=rec["pin"])
        elif (folder / "evidence.zip").is_file():
            # Hard-linked only after checking the full archive. Never re-integrate a sealed result.
            path = folder / "evidence.zip"
            r = station.inspect(path, ident)
            verify(r["site"] == site and r["launch"] == started["launch"], "detached receipt")
            prior[site] = dict(status=r["status"], pin=sha(path.read_bytes()), detached=True)
        else:
            prior[site] = dict(status="interrupted", rank=started["launch"]["rank"])
    return dict(first_job=ORIGINAL, first_proof=PRIOR, reservations=HELD, prior=prior, **partition(sites, held, prior))


SAMPLE_PIN = "cb4a06c8a8c537066a5c1f4f4e1f783234252c1f6705d471798812832f71558d"


def short_gates(r):
    """Use the signed ledger returned by stream.signed, not the 50-year block summary."""
    s = r["signed"]
    verify(
        r["n"] == 2
        and r["first_clock"] == 1
        and r["last_clock"] == 35040
        and r["control"]["passed"]
        and r["control"]["bits_different"] == 0
        and s["closed"]
        and s["full_demand"]
        and not s["invalid"]["days"]
        and (s["days"], s["first_clock"], s["last_clock"]) == (730, 48, 35040),
        "short gates",
    )


def verify_pilot(row, old, new):
    """Compare the complete two-year control, every checkpoint, forcing and prepared 50-year input."""
    data = []
    for folder, binding in ((OLD_SAMPLE, old), (PILOT, new)):
        ident = dispatch.identity(binding, row, 2)
        rec = station.check(folder, ident)
        verify(rec["status"] == "completed" and rec["prior"]["passed"], "short sample")
        r = station.inspect(folder / "evidence.zip", ident)
        short_gates(r)
        data.append(r)
    a, b = data
    for k in ("initial", "effective", "seed_gC", "tide", "templates", "paper", "years", "metrics", "signed", "control"):
        verify(a[k] == b[k], "sample differs: " + k)
    verify(a["retained"].keys() == b["retained"].keys() and len(a["years"]) == 50, "inputs")
    count = fields = 0
    with zipfile.ZipFile(OLD_SAMPLE / "evidence.zip") as za, zipfile.ZipFile(PILOT / "evidence.zip") as zb:
        for name in a["retained"]:
            with (
                np.load(io.BytesIO(za.read(name)), allow_pickle=False) as left,
                np.load(io.BytesIO(zb.read(name)), allow_pickle=False) as right,
            ):
                verify(set(left.files) == set(right.files), "inventory")
                for key, x in left.items():
                    y = right[key]
                    verify(
                        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
                        "sample value " + name + ":" + key,
                    )
                    count += x.size
                    fields += 1
    return dict(
        site=row["site"],
        objects=len(b["retained"]),
        checked=count,
        fields=fields,
        bits_different=0,
        drivers=len(b["years"]),
        old=sha((OLD_SAMPLE / "terminal.json").read_bytes()),
        new=sha((PILOT / "terminal.json").read_bytes()),
        control=b["control"]["values"],
        peak=b["peak_mib"],
    )


def budget(seconds, previous):
    verify(MINIMUM <= seconds <= MAXIMUM and seconds % 60 == 0 and 0 < previous <= 16200, "duration")
    hours = (seconds * RANKS + previous * dispatch.N) / 3600
    verify(hours <= 180, "cumulative 9 CNY limit")
    return dict(
        seconds=seconds,
        previous=previous,
        ranks=RANKS,
        per_node=PER_NODE,
        core_hours_ceiling=hours,
        cny_ceiling=hours * 0.05,
    )


def room():
    return psutil.virtual_memory().available / 2**20, psutil.Process().memory_info().rss / 2**20


def execute(a):
    worker = a.mode == "worker"
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    rank = int(os.environ["SLURM_PROCID"]) if worker else 0
    if worker:
        verify(
            job
            and job.isdigit()
            and 0 <= rank < RANKS
            and int(os.environ["SLURM_NTASKS"]) == RANKS
            and int(os.environ["SLURM_LOCALID"]) < PER_NODE,
            "allocation",
        )
    else:
        verify(not job and re.fullmatch("ibtest0[1-4]", host), "test node")
    verify(os.getenv("GLIBC_TUNABLES") == "glibc.malloc.arena_max=2", "allocator")
    head = dict(rank=rank, job=job, cpu=a.cpu, host=host, started=int(time.time()), command=sys.argv)
    plan, screen, cache, records, weather, binding = dispatch.inputs(a, worktree=WP, output=OUT)
    sites = dispatch.active(plan, screen)
    proof = json.loads(inv.pinned(OLD_SAMPLE / "accepted.json", PRIOR))
    old = proof["binding"]
    verify(
        proof["ready_for_research"]
        and not proof["teacher"]
        and all(
            old[k] == binding[k] for k in ("plan", "screen", "columns", "physics", "candidate", "training", "release")
        ),
        "different physical experiment",
    )
    verify(old["runtime"]["runtime"] == binding["runtime"]["runtime"], "different runtime")
    row = plan["sites"][station.SAMPLE]
    if a.mode == "pilot":
        head["quota"] = dispatch.resources(1200, output=OUT)
        verify(dispatch.claim(PILOT), "existing pilot")
        axes = cached.pack(records, AXES)
        binding["axes"] = axes
        resume.write(PILOT / "pilot.json", dict(binding=binding, head=head))
        with cached.clock_reader(records, AXES, axes):
            rec = station.run(
                dispatch.RT, dispatch.TR, PILOT, dispatch.identity(binding, row, 2), head, row, records, weather, cache
            )
        print("PILOT", rec["status"], rec.get("error"), rec.get("elapsed"), rec.get("peak_mib"), flush=True)
        print("CONTROL", verify_pilot(row, old, binding), flush=True)
        return
    binding["axes"] = sha(AXES.read_bytes())
    sample = json.loads(inv.pinned(PILOT / "pilot.json", SAMPLE_PIN))["binding"]
    # The d2572dac sample was sealed before its reader raised a KeyError. Keep the
    # original receipt and do not pretend the reader revision produced the trajectory.
    verify(
        sample
        == dict(
            binding,
            code="d2572dac9b0ebda6f5f6e7cd146bfd2cc1a5bb87",
            script="c6c8a06f5b4ef4525341c837526dadd42e2e59d2c384c4ecd76f8c92a633e11a",
        ),
        "preflight identity",
    )
    if a.mode == "inspect":
        print("READBACK", verify_pilot(row, old, sample), "additional_integrations=0")
        return
    if a.mode == "ready":
        ceiling = budget(a.seconds, a.previous)
        line = (OUT / "first-accounting.txt").read_text().strip().split("|")
        verify(
            line[0] == ORIGINAL
            and line[1].split()[0].rstrip("+") in ("FAILED", "COMPLETED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY")
            and int(line[2]) == a.previous
            and int(line[3]) == dispatch.N,
            "first accounting",
        )
        head["quota"] = dispatch.resources(a.seconds + 3600, output=OUT)
        verify(not RULE.exists(), "repeated admission")
        check = verify_pilot(row, old, sample)
        check["source"] = SAMPLE_PIN
        base = baseline(sites, old)
        for d in (*dispatch.ROLES, "operations"):
            (OUT / d).mkdir()
        receipt = dict(
            binding=binding, head=head, control=check, allocation=ceiling, **base, teacher=False, repeat_steps=0
        )
        print("PRIOR", len(base["sealed"]), base["recover"], "NEEDED", len(base["queue"]), ceiling)
        print("RESEARCH", resume.write(RULE, receipt))
        return
    verify(worker, "worker only")
    policy = json.loads(inv.pinned(RULE, a.proof))
    queue = policy["queue"]
    verify(
        policy["binding"] == binding
        and policy["allocation"] == budget(a.seconds, a.previous)
        and policy["control"]["bits_different"] == 0
        and not policy["teacher"]
        and len(queue) == len(set(queue))
        and set(queue) == set(sites) - set(policy["sealed"]),
        "plan mismatch",
    )
    deadline = int(os.environ["CENSUS_END"])
    verify(0 < deadline - int(time.time()) <= a.seconds, "invalid job clock")
    head["quota"] = dispatch.resources(a.seconds + 300, output=OUT)
    receipt = OUT / "operations" / f"{job}-{rank:02d}"
    resume.write(receipt.with_suffix(".start"), dict(head=head, binding=binding, proof=a.proof))
    # Stay on one water dispatch family when possible. Atomic claims, no relaunch.
    todo = {s: sites[s] for s in queue}
    taken = []
    reason = "queue exhausted"
    with cached.clock_reader(records, AXES, binding["axes"]):
        for s in dispatch.priorities(todo, rank, RANKS):
            row = todo[s]
            folder = OUT / row["isolation"] / s
            if folder.exists():
                continue
            available, rss = room()
            if available < 16000 or rss > 6400 or (not taken and available < 37000):
                reason = f"memory guard {available:.1f} {rss:.1f}"
                break
            if deadline - time.time() < (1450 if not taken else 930):
                reason = "station time guard"
                break
            if not dispatch.claim(folder):
                continue
            print("BEGIN", rank, s, int(time.time()), round(available), round(rss), flush=True)
            try:
                rec = station.run(
                    dispatch.RT,
                    dispatch.TR,
                    folder,
                    dispatch.identity(binding, row, 50),
                    head,
                    row,
                    records,
                    weather,
                    cache,
                )
                status = rec["status"]
                print(
                    "END",
                    rank,
                    s,
                    status,
                    rec["years"],
                    round(rec["elapsed"]["wall_s"], 1),
                    round(rec["peak_mib"]),
                    rec["error"],
                    flush=True,
                )
            except Exception:
                traceback.print_exc()
                status = "unsealed"
            taken.append([s, status])
            # Every case has a fresh run.def and cold column. Release the closed driver contexts.
            for f in (
                drivers.driver._prepare_paper_1961_driver_context_cached,
                drivers.driver._prepare_paper_1961_clock_context_cached,
            ):
                f.cache_clear()
            gc.collect()
            if len(taken) >= 2 and all(x[1] in ("task_error", "unsealed") for x in taken[-2:]):
                reason = "repeated infrastructure failure"
                break
    drivers.assets(dispatch.RT, plan)
    resume.write(
        receipt.with_suffix(".end"),
        dict(taken=taken, reason=reason, when=int(time.time()), peak_mib=station.memory(), memory=room()),
    )
    print("FINISH", rank, len(taken), int(time.time()), reason, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "inspect", "ready", "worker"))
    for k in ("code", "script", "columns", "proof"):
        parser.add_argument("--" + k, required=True)
    for k in ("cpu", "seconds", "previous"):
        parser.add_argument("--" + k, type=int, required=True)
    execute(parser.parse_args())
