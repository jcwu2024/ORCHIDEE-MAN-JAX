"""Explore1000-only entrance for one bounded census. No scheduler calls. Never writes teacher data."""

import argparse
import gc
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_physics
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import transition
from ..supply import quota, remote, resume
from . import drivers, routes, station
from . import inventory as inv

RT = quota.RT
TAG = "compact-669-" + inv.PLAN[:12]
WP = RT / "worktrees" / TAG
TR = RT / "transfer" / TAG
OUT = RT / "outputs/research" / TAG
BUDGET = {"kib": 48 * 2**20, "entries": 35000}
ROLES = ("train", "dev", "test")
N = 20
LIMIT = 16200


def resources(horizon, *, output=OUT):
    pin = quota.capture(output, horizon, paired=True)
    record, raw = quota.receipt(output, pin)
    now = int(time.time())
    actual = quota.capacity(record, raw, now=now, horizon=horizon, disk=os.statvfs(output))
    for key, budget in BUDGET.items():
        z = actual[key]
        verify(
            z["physical_available"] >= budget and (not z["hard"] or z["hard"] >= z["used"] + budget),
            "hard capacity " + key,
        )
        if z["soft"] and z["used"] + budget > z["soft"]:
            if z["used"] < z["soft"]:
                verify(z["remaining"] == "-" and record["default_grace_s"][key] > horizon, "grace crossing " + key)
            else:
                verify((z["expires_epoch"] or 0) > now + horizon, "expired grace " + key)
    return dict(token=pin, budget=BUDGET, horizon=horizon, resources=actual)


def priorities(sites, rank, n):
    """Fixed order within a dispatch family. An atomic directory reserves a site across all ranks."""
    b = rank < round(n * 276 / 602)
    return sorted(sites, key=lambda s: ((sites[s]["njsc"] == 2) != b, not bool(sites[s]["reference"]), s))


def active(plan, screen):
    census = routes.census(plan, screen)
    return {s: plan["sites"][s] for s, row in census.items() if row["route"] == "new"}


def inputs(args, *, worktree=WP, output=OUT):
    verify(
        platform.system() == "Linux"
        and Path.cwd() == worktree
        and all(p.resolve() == p for p in (worktree, TR, output))
        and os.sched_getaffinity(0) == {args.cpu}
        and os.environ["ORCHIDEE_OUTPUT_ROOT"] == str(output)
        and os.environ["ORCHIDEE_DATA_ROOT"] == str(RT / "data"),
        "isolated remote process",
    )
    plan = json.loads(inv.pinned(TR / "population.json", inv.PLAN))
    verify(
        plan["physics"] == "6219279e75803ed1d36847771e56e18689a55001"
        and plan["monthly"] == inv.TREE
        and plan["candidate"] == inv.RC
        and not plan["training"]
        and not plan["release"],
        "frozen candidate",
    )
    data = TR / "decks.zip"
    inv.pinned(data, plan["decks"])
    screen = json.loads(inv.pinned(OUT / "screen.json", inv.SCREEN))
    cache = json.loads(inv.pinned(TR / "raw-01/receipt.json", args.columns))
    verify(
        cache["plan"] == inv.PLAN and cache["order"] == list(plan["sites"]) and len(cache["years"]) == 50,
        "column provenance",
    )
    records = drivers.assets(RT, plan)
    env = remote.environment()
    run = dict(
        code=args.code,
        script=args.script,
        plan=inv.PLAN,
        screen=inv.SCREEN,
        columns=args.columns,
        runtime=env,
        physics=plan["physics"],
        candidate=inv.RC,
        release=False,
        training=False,
    )
    return plan, screen, cache, records, drivers.weather_reader(data), run


def preflight(plan, screen, cache):
    """Every deck and every column. Positive snow is a forcing exclusion, not evidence of frozen soil."""
    count = 0
    for s, row in plan["sites"].items():
        deck = drivers.deck_for(RT, TR, row)
        transition.check_deck(deck)
        multisoil_physics.audit_deck(deck)
        count += 1
    for y, metadata in cache["years"].items():
        fn = TR / "raw-01" / (y + ".npy")
        inv.pinned(fn, metadata["sha256"])
        grid = np.load(fn, mmap_mode="r", allow_pickle=False)
        verify(grid.shape == (669, 13144) and grid.dtype == np.float64, "column schema")
        for j, col in enumerate(grid):
            verify(sha(col.tobytes()) == metadata["columns"][j], "raw column")
    return dict(decks=count, columns=count * 50, eligible=len(active(plan, screen)), environment=platform.node())


def identity(run, row, n):
    return dict(
        binding=sha(resume.dump(run)), site=row["site"], n=n, deck=row["paper"]["deck"], isolation=row["isolation"]
    )


def claim(path):
    try:
        path.mkdir()
    except FileExistsError:
        verify(path.is_dir() and path.resolve() == path, "unexpected existing station")
        return False
    return True


def execute(args):
    worker = args.mode == "worker"
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    rank = int(os.environ["SLURM_PROCID"]) if worker else 0
    if worker:
        verify(job and job.isdigit() and 0 <= rank < N and int(os.environ["SLURM_NTASKS"]) == N, "allocation")
    else:
        verify(not job and re.fullmatch("ibtest0[1-4]", host), "test only")
    head = dict(rank=rank, job=job, cpu=args.cpu, host=host, started=int(time.time()), command=sys.argv)
    plan, screen, cache, records, weather, binding = inputs(args)
    pilot = OUT / ("pilot-" + args.code[:12])
    ref = plan["sites"][station.SAMPLE]
    ident = identity(binding, ref, 2)
    if args.mode == "pilot":
        head["quota"] = resources(1200)
        verify(claim(pilot), "inspect existing pilot instead of repeating it")
        head["checked"] = preflight(plan, screen, cache)
        resume.write(pilot / "preflight.json", dict(binding=binding, **head))
        rec = station.run(RT, TR, pilot, ident, head, ref, records, weather, cache)
        print("PILOT", rec["status"], rec.get("prior"), rec["elapsed"], rec["peak_mib"], rec["error"])
        verify(rec["status"] == "completed", "pilot error")
        return
    chk = json.loads((pilot / "preflight.json").read_bytes())
    verify(
        chk["binding"] == binding and chk["checked"]["eligible"] == 602 and chk["checked"]["decks"] == 669,
        "preflight receipt",
    )
    rec = station.check(pilot, ident)
    verify(rec["status"] == "completed" and rec["prior"]["passed"] and rec["n"] == 2, "pilot readback")
    proof = pilot / "accepted.json"
    digest = dict(
        binding=binding,
        inputs=sha((pilot / "preflight.json").read_bytes()),
        sample=sha((pilot / "terminal.json").read_bytes()),
        prior=rec["prior"],
        n=N,
        seconds=LIMIT,
        repeat_steps=0,
        ready_for_research=True,
        teacher=False,
    )
    if args.mode == "restart":
        head["quota"] = resources(21600)
        verify(not claim(pilot), "unexpected new transaction")
        pin = resume.write(proof, digest)
        print("RESTART", rec["pin"], "zero additional integrations", "PREFLIGHT", pin)
        return
    verify(json.loads(inv.pinned(proof, args.proof)) == digest, "unverified enqueue")
    sites = active(plan, screen)
    if args.mode == "ready":
        head["quota"] = resources(21600)
        for d in (*ROLES, "operations"):
            path = OUT / d
            path.mkdir(exist_ok=True)
            verify(path == path.resolve(), "invalid output directory")
        path = OUT / "operations" / ("ready-" + head["quota"]["token"] + ".json")
        print("READY for research only", resume.write(path, dict(head=head, proof=args.proof, jobs=len(sites))))
        return
    verify(worker, "mode")
    head["quota"] = resources(LIMIT + 300)
    receipt = OUT / "operations" / f"{job}-{rank:02d}"
    resume.write(receipt.with_suffix(".start"), dict(head=head, binding=binding, proof=args.proof))
    taken = []
    for s in priorities(sites, rank, N):
        row = sites[s]
        folder = OUT / row["isolation"] / s
        if folder.exists() or not claim(folder):
            continue
        print("BEGIN", rank, s, int(time.time()), flush=True)
        try:
            rec = station.run(RT, TR, folder, identity(binding, row, 50), head, row, records, weather, cache)
            status = rec["status"]
            print(
                "END",
                rank,
                s,
                status,
                rec["years"],
                round(rec["elapsed"]["wall_s"], 1),
                rec["peak_mib"],
                rec["error"],
                flush=True,
            )
        except Exception:
            traceback.print_exc()
            status = "unsealed"
        taken.append([s, status])
        gc.collect()
        if len(taken) >= 2 and all(x[1] in ("task_error", "unsealed") for x in taken[-2:]):
            # An unrelated physical gate never stops a rank. A repeated infrastructure error
            # should be inspected before publishing hundreds of unusable attempts.
            break
    drivers.assets(RT, plan)
    resume.write(receipt.with_suffix(".end"), dict(taken=taken, when=int(time.time()), peak_mib=station.memory()))
    print("FINISH", rank, len(taken), int(time.time()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "restart", "ready", "worker"))
    for k in ("code", "script", "columns", "proof"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--cpu", type=int, required=True)
    execute(p.parse_args())
