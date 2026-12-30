"""Pinned single-core worker. Free controls and the paid cold starts share the numerical entry."""

import gc
import os
import platform
import re
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import activity
from ..renewal import annual, campaign, cohort, judge, records, schedule
from ..supply import quota, remote
from . import evidence as ev
from . import ledger, trial

TAG = "compact-water-a341f226"
HOME = quota.RT / "outputs/research" / TAG
CASES = "13d36aaa48f3745427b982d1a44939b1b7cbd59e4bdbd50b61864463c8824f12"
SECONDS = 9900  # 2 shared CPU ranks x 2 h 45 min, no requeue


def inputs():
    info = records.data(quota.RT / "transfer" / TAG / "cases.json", CASES)
    verify(
        info["old"] == ev.BASE
        and info["exits"] == ev.EXITS
        and not info["teacher"]
        and set(info["cases"]) == {*ev.WATER, cohort.WARM},
        "water cases",
    )
    return info["cases"]


def bind(key, row, assets, folder, log):
    origin = campaign.BASE / (row["prior"] + "-01") / row["role"] / key
    old, receipt = records.read(origin, ev.BASE, key, row["prior"], tables=False)
    verify(receipt == row["receipt"] and old["job"] == row["job"] and old["through"] == row["through"], "old receipt")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        start, days = assets.bind(key, Path(tmp), log["input"], 50)
    verify(
        sha(records.encode(log["input"])) == row["inputs"] == sha(records.encode(old["input"]))
        and log["input"]["role"] == row["role"]
        and log["input"]["njsc"] == row["njsc"],
        "cold inputs",
    )
    with zipfile.ZipFile(cohort.TR / "decks.zip") as z:
        deck = z.read(key + ".def")
    verify(sha(deck) == row["deck"] == log["input"]["deck"], "actual deck")
    return start, days, deck, old, origin


def prefix(home, log, origin, old):
    """Recheck every shared day, all old common indicators and all 70 boundary fields."""
    results = {}
    for name in ("first", "jan", "dec", "history"):
        ref = records.load(origin, old, name)
        new = records.load(home, log, name)
        if name == "first":
            results[name] = control.delta(ref, new)
        else:
            n = min(old["through"], log["through"]) - 1960
            n *= 365 if name == "history" else 1
            results[name] = control.delta({k: v[:n] for k, v in ref.items()}, {k: v[:n] for k, v in new.items()})
    return results


def window(home, log, start, days, deck, old, origin):
    """Use the archived last-safe *only* for a paired local diagnostic, never for a cold start."""
    annual.initialize(log)
    point = records.load(origin, old, "last-safe")
    lo = (old["through"] - 1960) * 365
    marker = records.load(origin, old, "dec")
    verify(records.tree_signature(point) == records.tree_signature({k: v[-1] for k, v in marker.items()}), "last safe")
    saved = records.save(home, log, "initial", point)
    seed = activity.origin(start["site"], start["column"])
    state = activity.restore(saved, 48 * lo, seed)
    section = annual.frame(days, lo, lo + 365)
    test = trial.Trial(deck, old)
    msg, end, part = annual.kernel(start["site"], state, start["params"], section, log, water_audit=test.policy)
    verify(not msg, ("source pilot", msg))
    year = old["through"] + 1
    log["section"] = [lo * 48 + 1, (lo + 365) * 48]
    log["section_closure"] = test.review(year, part, state, jax.device_get(end), part[0], part[2], part[4], log)
    verify(log["annual_water"][str(year)]["first"] == old["exit"]["k"], "displaced warning")
    records.save(home, log, "events", test.systems[0])
    records.save(home, log, "inlet", test.inlet)
    records.save(home, log, "water", test.water[0])
    records.save(home, log, "bits", {"bits": test.bits[0]})
    records.save(home, log, "final", pkg.flatten(end))
    restart = activity.restore(records.load(home, log, "initial"), lo * 48, seed)
    msg, again, repeat = annual.kernel(start["site"], restart, start["params"], section, log, water_audit=test.policy)
    verify(not msg, "restart")

    def common(z, p):
        return dict(state=z, daily=p[0], edge=p[1], stats=p[2], sample=p[3], extra=p[4], january=p[5])

    log["section_restart"] = annual.compare(common(end, part), common(again, repeat))
    log["strict_replay"] = trial.first_comparison(start, restart, section, part, log, deck, old, vanilla=True)
    log["status"] = "probe"


def compare_valid(log, *, vanilla):
    row = log["strict_replay"]
    check = row["observed"]
    return all(
        x["bits_different"] == 0
        for x in (
            check["before"],
            check["through"],
            check["old_terms"],
            check["source_terms"],
            *([row["default"]["old_terms"], row["default"]["source_terms"]] if vanilla else []),
        )
    )


def inspect(home, code, key, scope):
    log, pin = records.read(home, code, key, scope)
    verify(log["cases"] == CASES and not log["teacher"] and not log["assimilation"], "permissions")
    if log["status"] in ("short", "error", "physical_exit"):
        return log, pin, False
    raw = records.load(home, log, "water")
    if "section" in log:
        bits = records.load(home, log, "bits")["bits"]
        check = ledger.describe_all(raw, bits, log["section"][0])
        logged = dict(next(iter(log["annual_water"].values())))
        ok = (
            logged.pop("solve_defect") < ledger.LIMIT
            and check == logged
            and not log["section_restart"]["bits_different"]
        )
        ok = ok and compare_valid(log, vanilla=True) and check["first"] == log["strict_replay"]["k"]
    else:

        def load(name):
            return records.load(home, log, name)

        h, dec, jan, first = map(load, ("history", "dec", "jan", "first"))
        check = ledger.describe_all(raw, h["bits"])
        np.testing.assert_array_equal(h["clock"], np.arange(1, log["validated_days"] + 1) * 48)
        np.testing.assert_array_equal(h["carbon"][::365], jan["column.plant.carbon"])
        np.testing.assert_array_equal(h["carbon"][364::365], dec["column.plant.carbon"])
        verify(check == log["audit"] and h["days"].shape == (log["validated_days"], 10), "reloaded water or daily")
        verify(log["restarts"] and log["restarts"].keys() == log["water_restarts"].keys(), "restart list")
        verify(not any(v["bits_different"] for v in log["water_restarts"].values()), "water restart")
        # Judge the continuous calls and their restarts, not separately recorded strict counterfactuals.
        calls = [r for r in log["calls"] if r["kernel"].endswith("-source")]
        judge.checkpoint_audit(dict(log, calls=calls), jan, dec, first, load)
        ok = all(not delta["bits_different"] for delta in log["prefix"].values())
        if key == cohort.WARM:
            ok = ok and check["strict"] and log["validated_days"] == 730
        else:
            ok = ok and "strict_replay" in log and compare_valid(log, vanilla=False)
            ok = ok and check["first"] == log["prior"]["k"]
    if check["warnings"]:
        evt = records.load(home, log, "events")
        np.testing.assert_array_equal(
            evt["clock"],
            np.flatnonzero(ledger.warnings(raw, bits if "section" in log else h["bits"])) + log.get("section", [1])[0],
        )
        ok = (
            ok
            and records.tree_signature(records.load(home, log, "inlet"))
            == log["strict_replay"]["observed"]["inlet_hash"]
        )
    return log, pin, ok


def attempt(folder, meta, key, row, assets, deadline):
    start_wall, cpu = time.monotonic(), time.process_time()
    log = dict(
        **meta, prior=row, key=key, input={}, files={}, status="error", release=False, teacher=False, assimilation=False
    )
    try:
        print("bind", key, campaign.room(), flush=True)
        start, days, deck, old, origin = bind(key, row, assets, folder, log)
        log["prepare_s"] = time.monotonic() - start_wall
        records.save(folder, log, "tables", trial.tables(start["site"]))
        if meta["scope"] == "pilot" and key != cohort.WARM:
            window(folder, log, start, days, deck, old, origin)
        else:
            if key == cohort.WARM:
                days = annual.frame(days, 0, 730)
            annual.run(folder, start, days, log, deadline=deadline, water_trial=trial.Trial(deck, old))
            if log["status"] in ("complete", "probe"):
                log["prefix"] = prefix(folder, log, origin, old)
    except Exception:
        log.update(status="error", error=traceback.format_exc())
        print("isolated", key, log["error"], flush=True)
    log.update(wall_s=time.monotonic() - start_wall, cpu_s=time.process_time() - cpu, rss_kib=campaign.usage())
    pin = records.seal(folder, log)
    print(
        "sealed",
        key,
        log["status"],
        log.get("through"),
        log.get("audit", {}).get("warnings"),
        log["wall_s"],
        pin,
        flush=True,
    )
    return pin


def required(scope, rank):
    if scope == "pilot":
        return ev.PILOT
    # Each rank has its preferred half, then claims remaining sites on shared storage.
    return ev.WATER[rank::2] + ev.WATER[1 - rank :: 2]


def execute(base, meta):
    rank = meta["rank"]
    folder = base / f"rank-{rank}"
    folder.mkdir()
    duration = 1080 if meta["scope"] == "pilot" else SECONDS + 360
    capacity = quota.capture(folder, duration, paired=True)
    runtime = remote.environment()
    cases, assets = inputs(), cohort.Assets()
    deadline = int(os.getenv("WATER_END", "0"))
    results = {}
    for key in required(meta["scope"], rank):
        if deadline and (deadline - time.time() < 480 or campaign.room() < 4096):
            print("reserve", key, deadline - time.time(), campaign.room(), flush=True)
            break
        target = campaign.role_dir(base, key)
        if schedule.claim(target):
            results[key] = attempt(target, meta, key, cases[key], assets, deadline)
            gc.collect()
    header = dict(**meta, results=results, capacity=capacity, env=runtime, rss_kib=campaign.usage())
    pin = records.write(folder / "report.json", records.encode(header))
    records.write(folder / "report.sha", (pin + "\n").encode())


def read(base, meta):
    folder = base / ("rank-" + str(meta["rank"]))
    pin = (folder / "report.sha").read_text().strip()
    log = records.data(folder / "report.json", pin)
    verify(all(log[k] == meta[k] for k in ("code", "label", "rank", "job", "scope", "cases")), "rank report")
    seen = {}
    for key, digest in log["results"].items():
        row, token, clean = inspect(campaign.role_dir(base, key), meta["code"], key, meta["scope"])
        verify(token == digest, "inconsistent station")
        print("read", key, row["status"], clean, token, flush=True)
        seen[key] = dict(pin=token, status=row["status"], controls=clean)
    if meta["scope"] == "pilot":
        verify(set(seen) == set(ev.PILOT) and all(r["controls"] for r in seen.values()), "pilot evidence")
    proof = dict(rank_pin=pin, sites=seen, release=False, code=meta["code"], label=meta["label"], cases=CASES)
    token = records.write(folder / "read.json", records.encode(proof))
    print("readback", token, flush=True)
    verify(all(r["status"] in ("complete", "probe") for r in seen.values()), "incomplete case")


def check_pilot(code, label, proof):
    verify(re.fullmatch("pilot-[0-9]{2}", label) and re.fullmatch("[a-f0-9]{64}", proof), "receipt")
    home = HOME / label
    doc = records.data(home / "rank-0/read.json", proof)
    verify(
        doc["code"] == code
        and doc["cases"] == CASES
        and doc["label"] == label
        and not doc["release"]
        and set(doc["sites"]) == set(ev.PILOT),
        "preflight",
    )
    for key, row in doc["sites"].items():
        path = campaign.role_dir(home, key)
        verify(
            row["controls"]
            and row["status"] == "probe"
            and sha((path / "run.json").read_bytes()) == row["pin"] == (path / "receipt").read_text().strip(),
            "pilot inputs",
        )


def main(args):
    mode, code, label, pilot, proof = args
    host = platform.node().split(".")[0]
    job = os.getenv("SLURM_JOB_ID")
    scope = label.split("-")[0]
    rank = int(os.getenv("SLURM_PROCID", "0"))
    verify(
        re.fullmatch("(pilot|nine)-[0-9]{2}", label)
        and mode in ("run", "read", "check")
        and re.fullmatch("[a-f0-9]{40}", code)
        and len(os.sched_getaffinity(0)) == 1
        and HOME.resolve(strict=True) == HOME
        and Path.cwd() == Path(__file__).resolve().parents[3],
        "invocation",
    )
    if scope == "pilot" or mode == "check":
        verify(not job and re.fullmatch("ibtest0[1-4]", host) and rank == 0, "free testing only")
    else:
        verify(
            job
            and job.isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "2"
            and rank in (0, 1)
            and 0 < int(os.environ["WATER_END"]) - time.time() <= SECONDS,
            "allocation",
        )
    if scope == "nine":
        check_pilot(code, pilot, proof)
    meta = dict(
        rank=rank,
        job=job,
        host=host,
        code=code,
        label=label,
        scope=scope,
        cases=CASES,
        cpu=next(iter(os.sched_getaffinity(0))),
    )
    if mode == "check":
        remote.environment()
        cases = inputs()
        assets = cohort.Assets()
        for key, row in cases.items():
            verify(assets.rows[key]["paper"]["deck"] == row["deck"], "staged deck")
        print("checked", label, quota.capture(HOME, SECONDS + 720, paired=True), len(cases), flush=True)
    elif mode == "run":
        execute(HOME / label, meta)
    else:
        read(HOME / label, meta)


if __name__ == "__main__":
    main(sys.argv[1:])
