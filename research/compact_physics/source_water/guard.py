"""One complementary source-stop audit. Never replace the first campaign.

Pin the observed and the new code independently, replay the identical entry
and discard temporary copies only after verifying every common array. Keep
the actual inputs and outputs of the very-thin-snow branch for all events.
"""

import gc
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from research.compact_physics import phase_scan
from research.compact_physics.renewal import campaign, cohort, records, schedule, snow_loss
from research.compact_physics.source_water import contract, evidence, trial, worker
from research.compact_physics.supply import quota, remote
from research.monthly_coarse_graining.delivery_capture import sha, verify

CODE = "21f8b010c6aaecdc2f91222a789e3af35c25bf24"
BASE = "nine-01"
PILOT = (cohort.WARM, evidence.GROUPS[0][1], evidence.GROUPS[2][-1])
TEST = "pilot-01"
PROOF = "a5969e88edfedf1467d8fca3e324d3e800459437103c36f5a70d0450d0d07802"
OBS = contract.observations
AUDIT = "8d76074073f064d780d6306cd9f8ae17404c415abfd0ba66da441174efe19ae9"


def extended(day, detail):
    group = OBS(day, detail)
    # Read-only hook; reference and candidate never exchange a state.
    group["system"].update({"gone_" + k: x for k, x in detail["loss"].items() if k.startswith(("in_", "out_"))})
    return group


def bounds(total, flux):
    verify(
        total.shape == flux.shape == (365, 48)
        and total.dtype == flux.dtype == np.float64
        and contract.infiltration_ok(total, flux, np),
        "hydrol_soil_infilt",
    )
    return dict(
        steps=total.size,
        min_total=float(total.min()),
        max_over=float((total - flux).max()),
        min_flux=float(flux.min()),
        maximum=float(total.max()),
        arrays=records.tree_signature(dict(total=total, flux=flux)),
    )


class Audit(trial.Trial):
    def review(self, year, part, prev, end, daily, stats, extra, log):
        q = extra["system"]
        log.setdefault("infiltration", {})[str(year)] = bounds(q["infilt_tot"], q["flux_infilt"])
        return super().review(year, part, prev, end, daily, stats, extra, log)


def previous(base, key, row):
    old = worker.HOME / base
    folder = campaign.role_dir(old, key)
    m, pin = records.read(folder, CODE, key, base.split("-")[0], tables=False)
    verify(
        m["prior"] == row
        and m["cases"] == worker.CASES
        and m["label"] == base
        and m["job"] == (None if base == TEST else "17804075")
        and not m["teacher"],
        "prior",
    )
    rank = old / ("rank-" + str(m["rank"]))
    rr = rank / "read.json"
    doc = records.data(rr, PROOF if base == TEST else sha(rr.read_bytes()))
    verify(doc["sites"][key]["pin"] == pin and doc["sites"][key]["controls"] and not doc["release"], "old control")
    return folder, m, pin


def compare(dest, report, stored, origin, prior, run):
    verify(
        run["input"] == prior["input"]
        and run["status"] == prior["status"]
        and run["files"].keys() == prior["files"].keys(),
        "not comparable",
    )
    fields = {}
    for k in prior["files"]:
        a = records.load(origin, prior, k)
        b = records.load(stored, run, k)
        added = b.keys() - a.keys()
        if k == "events":
            verify(
                {"infilt_tot", "flux_infilt"} <= added
                and all(name.startswith("gone_") for name in added - {"infilt_tot", "flux_infilt"}),
                "event extension",
            )
            records.save(
                dest, report, k, {name: b[name] for name in ("clock", "soil_balance", "snow_balance", *sorted(added))}
            )
        else:
            verify(not added, "unexpected state extension")
        token = records.tree_signature({name: b[name] for name in a})
        aligned = token == prior["files"][k]["arrays"]
        if not aligned:
            records.save(dest, report, "changed-" + k, b)
        fields[k] = dict(arrays=token, equal=aligned, fields=len(a), count=sum(x.size for x in a.values()))
    report["compared"] = fields
    report["no_change"] = all(x["equal"] for x in fields.values())
    report["controls"] = dict(
        restart=run.get("restarts"),
        water_restart=run.get("water_restarts"),
        section=run.get("section_restart"),
        prior=run.get("prefix"),
        strict=run.get("strict_replay"),
    )
    report["bounds"] = run["infiltration"]
    verify(
        len(report["bounds"]) == (50 if prior["status"] == "complete" else 2 if "audit" in prior else 1), "year count"
    )


def inspect_one(dest, key, row, assets, meta, end):
    report = dict(**meta, key=key, files={}, ok=False, teacher=False, assimilation=False)
    start = time.monotonic(), time.process_time()
    try:
        origin, prior, pin = previous(meta["base"], key, row)
        report["prior_pin"] = pin
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            folder = Path(scratch)

            # Restrict the observer to the two phases that have an explicit water audit.
            def monitored(*args, **kw):
                if kw.get("water_audit") is None:
                    return snow_loss.STEP(*args, **kw)
                return snow_loss.probe(*args, **kw)

            with (
                patch.object(trial, "Trial", Audit),
                patch.object(contract, "observations", extended),
                patch.object(phase_scan, "interval", monitored),
            ):
                token = worker.attempt(folder, {k: v for k, v in meta.items() if k != "release"}, key, row, assets, end)
            log, digest, clean = worker.inspect(folder, CODE, key, meta["scope"])
            report["run"] = token
            # Save the original execution receipt, including build times and failure details.
            verify(
                token == digest == records.write(dest / "observed.json", (folder / "run.json").read_bytes()),
                "inner receipt",
            )
            if log["status"] not in ("complete", "probe"):
                for name in log["files"]:
                    records.save(dest, report, "failed-" + name, records.load(folder, log, name))
                raise ValueError("new stop " + str(log.get("exit", log.get("error"))))
            compare(dest, report, folder, origin, prior, log)
            report["controls_ok"] = clean
            report["ok"] = clean and report["no_change"]
    except Exception:
        report["error"] = traceback.format_exc()
        print("isolated", key, report["error"], flush=True)
    report.update(wall=time.monotonic() - start[0], cpu_s=time.process_time() - start[1], peak_kib=campaign.usage())
    token = records.write(dest / "check.json", records.encode(report))
    records.write(dest / "receipt", (token + "\n").encode())
    print("checked", key, report["ok"], token, flush=True)
    return token


def read_back(home, meta):
    path = home / ("rank-" + str(meta["rank"]) + ".json")
    pin = sha(path.read_bytes())
    log = records.data(path, pin)
    verify(all(log[k] == v for k, v in meta.items()), "rank")
    coverage = {}
    for key, token in log["results"].items():
        folder = campaign.role_dir(home, key)
        report = records.data(folder / "check.json", token)
        verify(
            report["key"] == key
            and report["ok"]
            and report["controls_ok"]
            and report["no_change"]
            and not report["release"]
            and (folder / "receipt").read_text().strip() == token,
            "guard evidence " + key,
        )
        m = records.data(folder / "observed.json", report["run"])
        verify(m["infiltration"] == report["bounds"] and m["status"] in ("complete", "probe"), "guard record")
        for k in report["files"]:
            values = records.load(folder, report, k)
            verify(
                k == "events" and contract.infiltration_ok(values["infilt_tot"], values["flux_infilt"], np), "events"
            )
        coverage[key] = token
    if meta["scope"] == "pilot":
        verify(set(coverage) == set(PILOT), "preflight incomplete")
    result = dict(**meta, rank_sha=pin, verified=coverage)
    print("readback", records.write(home / ("read-" + str(meta["rank"]) + ".json"), records.encode(result)), flush=True)


def main(label, op, pilot, pin):
    root = worker.HOME
    home = root / label
    pilot_mode = label.startswith("sentinel-")
    host = platform.node().split(".")[0]
    job = os.environ.get("SLURM_JOB_ID")
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    script = sha(Path(__file__).read_bytes())
    verify(
        re.fullmatch("(sentinel|guard)-[0-9]{2}", label)
        and re.fullmatch("sentinel-[0-9]{2}", pilot)
        and home.resolve() == home
        and len(os.sched_getaffinity(0)) == 1
        and op in ("read", "run", "precheck")
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and sha(Path(contract.__file__).read_bytes()) == AUDIT
        and Path(contract.__file__).parent == Path(__file__).parent,
        "guard invocation",
    )
    scope = "pilot" if pilot_mode else "nine"
    members = PILOT if pilot_mode else worker.required(scope, rank)
    if pilot_mode or op == "precheck":
        verify(not rank and not job and re.fullmatch("ibtest0[1-4]", host), "free CPU only")
    else:
        verify(
            rank in (0, 1)
            and job
            and job.isdigit()
            and os.environ["SLURM_NTASKS"] == "2"
            and os.environ["SLURM_JOB_PARTITION"] == "cnall",
            "Slurm allocation",
        )
    if not pilot_mode:
        test = records.data(root / pilot / "read-0.json", pin)
        verify(
            test["script"] == script
            and test["guard"] == AUDIT
            and not test["release"]
            and set(test["verified"]) == set(PILOT)
            and test["base"] == TEST,
            "guard pilot",
        )
    meta = dict(
        scope=scope,
        code=CODE,
        base=TEST if pilot_mode else BASE,
        host=host,
        label=label,
        rank=rank,
        job=job,
        release=False,
        script=script,
        guard=AUDIT,
        cases=worker.CASES,
        proof=pin,
    )
    if op == "read":
        read_back(home, meta)
        return
    budget = quota.capture(home if op == "run" else root, 1080 if pilot_mode else 6100, paired=True)
    system = remote.environment()
    cases = worker.inputs()
    if op == "precheck":
        verify(not pilot_mode and not home.exists(), "prior attempt")
        for key in members:
            _, m, digest = previous(BASE, key, cases[key])
            verify(m["status"] == "complete" and not m.get("release"), "incomplete")
            print("verified", key, digest)
        return
    assets = cohort.Assets()
    deadline = int(os.environ.get("GUARD_END", 0))
    if not pilot_mode:
        verify(0 < deadline - time.time() <= 5700, "wrong time limit")
    results = {}
    for key in members:
        if deadline and (deadline - time.time() < 480 or campaign.room() < 4096):
            print("reserve", key, flush=True)
            break
        target = campaign.role_dir(home, key)
        if schedule.claim(target):
            results[key] = inspect_one(target, key, cases[key], assets, meta, deadline)
            gc.collect()
    doc = dict(**meta, environment=system, budget=budget, results=results, peak_kib=campaign.usage())
    print("sealed", records.write(home / f"rank-{rank}.json", records.encode(doc)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
