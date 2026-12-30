"""Two independent full-JAX controls on paper weather. No Compact state input.

Use the source 1961 scaffold and normal year starts, 28-day checked blocks
and the existing numeric restart writer. The free pilot exercises the same
cold start, first block, packet readback and weather checks. No station
selection in this file governs physical applicability.
"""

import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import jax
import numpy as np

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.runtime import AnnualLoadedBlock
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_block, hybrid_run
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import native_capture
from ..renewal import native_index, records, windows
from ..supply import quota, remote
from ..winter import chain, column, native
from .inputs import OUTPUT, WORK, PaperAssets

PINS = {
    "181.0-097.0": "0e6c22a5ac0a7c349a4e5072cd14695078b3388252f175095e4ea9b24276f92e",
    "185.0-097.0": "9d7eff1484611f9d0c9ec6fa32213f02ed5598b0b35eac375e837f5907a20af8",
}
LIMIT = 11700


def verify_origin(site, metadata, reference):
    old = reference["input"]
    verify(
        reference["key"] == metadata["site"] == site
        and reference["through"] == 2010
        and metadata["role"] == "train"
        and metadata["njsc"] == 1
        and metadata["date0"] == 715765
        and len(metadata["weather"]) == 50
        and metadata["effective"] == metadata["executed"]
        and not any(w["snow"] for w in metadata["weather"])
        and {k: old[k] for k in metadata} == metadata,
        "unmatched paper controls",
    )


def cold(ctx, days, home, log):
    start = time.perf_counter()
    p, state, one, _, inlet = windows.first(ctx, 1961, None, log, home, watch=False)
    step = pairs.checkpoint(home, "step1", log["origin"]["first_half_hour_sha"], 1, 0, log["input"]["njsc"])
    first = native_index.take(step, first=True)
    chain.fields(state)
    column.save(home, log, "origin", {k: np.asarray(v) for k, v in first.items()})
    f = driver._paper_compiled_forcing_day(p, year=1961, start_tstep=0, steps_per_stomate=48)
    native.verify_weather(f, days, 0, 1)
    hybrid_run.check_year(f, 1961, log["january"][0]["co2"])
    info = dict(year=1961, prior=None, first=chain.packet_key(state, 1961, 1), day1=one)
    log.update(inlet=inlet, cold_s=time.perf_counter() - start)
    print("cold", log["cold_s"], info["first"], flush=True)
    driver.release_driver_jit_caches(year=1961, boundary="before_later_day_blocks")
    return p, state, info


def advance(ctx, first, days, info, log, cache, home, *, sample=False):
    """Exactly the established annual 28-day evaluator, with no intervention at any cursor."""
    year = info["year"]
    t = time.perf_counter()
    data, options = hybrid_block.admit(ctx.config_path, ctx, first, year, 364)
    anchor = log["january"][year - 1961]
    native.verify_weather(data.forcing, days, (year - 1961) * 365 + 1, 364)
    hybrid_run.check_year(data.forcing, year, anchor["co2"])
    for name in ("salinity", "tide_height"):
        x = np.asarray(getattr(data.forcing, name)).reshape(364, 48, -1)
        verify(np.all(x == x[0]) and sha(np.ascontiguousarray(x[0]).tobytes()) == anchor["first_forcing"][name], name)
    data = jax.block_until_ready(jax.device_put(data))
    carry = data.state
    info.update(admit_s=time.perf_counter() - t, digests=[], timings=[])
    rows = [info.pop("day1")]
    for i in range(0, 28 if sample else 364, 28):
        part = jax.block_until_ready(hybrid_run.section(data, carry, i, 28))
        if not i:
            execute = chain.executable(ctx.config_path, options, part, cache, info)
        (carry, values), timing = hybrid_run.measured(execute, part)
        packet = driver.previous_packet_from_fast_state(carry)
        digest = chain.packet_key(packet, year, i + 29)
        info["digests"].append(digest)
        info["timings"].append(timing)
        rows.append(np.asarray(values))
        if year == 1961 and i == 0:
            sample_days = np.vstack(rows)
            log["prefix"] = dict(
                days=sha(sample_days.tobytes()),
                digest=digest,
                first=info["first"],
                inlet=log["inlet"],
                audit=hybrid_run.audit(sample_days, 0.0),
            )
            if sample:
                chain.fields(packet)
                saved = column.save(home, log, "block", dict(days=sample_days, **native_capture.freeze(carry)))
                again = chain.unpack(carry, {k: v for k, v in saved.items() if k.startswith("leaf")})
                verify(
                    chain.packet_key(driver.previous_packet_from_fast_state(again), year, 29) == digest,
                    "restart control",
                )
            elif log["rank"] == 0:
                verify(log["pilot_prefix"] == log["prefix"], "pilot overlap")
        # Print the anchor digests. Whole numeric packets are retained at each December.
        if year in (1968, 1969, 1983, 1984) and i in (0, 252):
            print("anchor", year, i + 29, digest, flush=True)
    info["final"] = info["digests"][-1]
    return carry, np.vstack(rows)


def integrate(ctx, days, home, log, sample):
    retained = AnnualLoadedBlock.on_single_linux_cpu()
    verify(retained is not None, "single CPU admission")
    cache = {AnnualLoadedBlock: retained}
    prev = None
    history = []
    for y in range(1961, 1962 if sample else 2011):
        if not sample and int(os.environ["PAIR_END"]) - time.time() < 480:
            log["stop"] = "preserve_time_for_readback"
            break
        t = time.perf_counter()
        if y == 1961:
            active, first, info = cold(ctx, days, home, log)
        else:
            active, first, info = chain.january(ctx.config_path, ctx, prev, y, days, log, cache)
        carry, table = advance(active, first, days, info, log, cache, home, sample=sample)
        info["cost_s"] = time.perf_counter() - t
        if sample:
            log["sample"] = info
        else:
            prev = chain.seal(home, log, info, table, first, carry, history[-1][-1, 6] if history else 0.0)
        history.append(table)
        del active, first, carry
        driver.release_driver_jit_caches(year=y, boundary="annual_readback")
    retained.clear("finish")
    log["audit"] = hybrid_run.audit(np.concatenate(history), 0.0)
    if not sample:
        log["journal"] = sha((home / "years.jsonl").read_bytes())


def readback(home, code, site, sample, token=None):
    token = token or (home / "receipt").read_text().strip()
    doc = records.data(home / "run.json", token)
    verify(
        (home / "receipt").read_text().strip() == token
        and doc["code"] == code
        and doc["site"] == site
        and doc["pilot"] == sample
        and not doc["release"]
        and doc["success"],
        "identity",
    )
    verify(sha((home / "step1.pkl").read_bytes()) == doc["origin"]["first_half_hour_sha"], "cold step")
    origin = pkg.read_npz(home / "origin.npz", doc["files"]["origin"])
    verify(sum(v.size for v in origin.values()) == 413, "first step schema")
    if sample:
        days = pkg.read_npz(home / "block.npz", doc["files"]["block"])["days"]
        verify(
            days.shape == (29, 10)
            and sha(days.tobytes()) == doc["prefix"]["days"]
            and doc["prefix"]["digest"] == doc["sample"]["final"],
            "sample",
        )
    else:
        raw = (home / "years.jsonl").read_bytes()
        verify(sha(raw) == doc["journal"], "journal")
        rows = [json.loads(line) for line in raw.splitlines()]
        verify([r["year"] for r in rows] == list(range(1961, doc["through"] + 1)), "interval")
        prior = None
        tables = []
        for row in rows:
            year = row["year"]
            verify(
                row == doc["years"][str(year)]
                and row["prior"] == prior
                and row["digests"][-1] == row["final"]
                and len(row["digests"]) == 13
                and row["file"] == doc["files"]["y-" + str(year)],
                "journal entry",
            )
            data = pkg.read_npz(home / f"y-{year}.npz", row["file"])
            verify(
                int(data["first.column.clock"]) == (year - 1961) * 17520 + 48
                and int(data["last.column.clock"]) == (year - 1960) * 17520
                and data["days"].shape == (365, 10),
                "clock",
            )
            tables.append(data["days"])
            prior = row["final"]
        days = np.concatenate(tables)
    audit = hybrid_run.audit(days, 0.0)
    if platform.system() == "Linux":
        verify(audit == doc["audit"], "Linux audit")
    else:
        for k, v in audit.items():
            if k != "sums":
                verify(v == doc["audit"][k], "portable " + k)
        np.testing.assert_allclose(
            list(audit["sums"].values()), [doc["audit"]["sums"][k] for k in audit["sums"]], atol=1e-10, rtol=1e-14
        )
    return doc, days, token


def main(args):
    action, code, tag, pilot, pin = args
    sample = bool(re.fullmatch(r"prefix-[0-9]{2}", tag))
    rank = int(os.getenv("SLURM_PROCID", "0"))
    job = os.getenv("SLURM_JOB_ID")
    verify(
        action in ("run", "read")
        and Path.cwd() == WORK
        and len(os.sched_getaffinity(0)) == 1
        and re.fullmatch("[0-9a-f]{40}", code)
        and OUTPUT.resolve(strict=True) == OUTPUT,
        "environment",
    )
    if sample:
        verify(
            not job
            and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
            and rank == 0
            and pilot == pin == "-",
            "free",
        )
        proof = None
    else:
        verify(
            job
            and job.isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "2"
            and tag == "paired-01"
            and re.fullmatch(r"prefix-[0-9]{2}", pilot)
            and rank in (0, 1)
            and re.fullmatch(r"[a-f0-9]{64}", pin),
            "pair",
        )
        proof = readback(OUTPUT / pilot / next(iter(PINS)), code, next(iter(PINS)), True, pin)[0]["prefix"]
    site = list(PINS)[rank]
    parent = OUTPUT / tag
    home = parent / site
    verify(parent.resolve(strict=True) == parent and home.resolve() == home, "output")
    if action == "read":
        log, days, token = readback(home, code, site, sample)
        verify(log["job"] == job and len(days) == (29 if sample else 18250), "incomplete")
        records.write(
            parent / f"read-{rank}.json",
            records.encode(dict(code=code, site=site, pin=token, job=job, days=len(days), release=False)),
        )
        print("verified", site, token, len(days), flush=True)
        return
    import resource

    home.mkdir()
    start, cpu = time.perf_counter(), time.process_time()
    log = dict(
        code=code,
        site=site,
        rank=rank,
        job=job,
        host=platform.node(),
        release=False,
        pilot=sample,
        input={},
        files={},
        years={},
        pilot_prefix=proof,
        success=False,
    )
    try:
        log["capacity"] = quota.capture(home, 2400 if sample else LIMIT + 120, paired=True)
        log["runtime"] = remote.environment()
        assets = PaperAssets()
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            with assets.open(site, Path(tmp), log["input"], 50) as (_, days, ctx):
                log["input"] = json.loads(records.encode(log["input"]))
                ref = quota.RT / "outputs/research/compact-water-a341f226/nine-01/train" / site / "run.json"
                verify_origin(site, log["input"], records.data(ref, PINS[site]))
                log["input_control"] = PINS[site]
                log["january"] = [{k: w[k] for k in ("year", "first_forcing", "co2")} for w in log["input"]["weather"]]
                log["prepared_s"] = time.perf_counter() - start
                print("input", site, log["prepared_s"], flush=True)
                integrate(ctx, days, home, log, sample)
        log["success"] = True
    except Exception:
        log["failure"] = traceback.format_exc()
        raise
    finally:
        log.update(
            wall_s=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        token = records.write(home / "run.json", records.encode(log))
        records.write(home / "receipt", (token + "\n").encode())
        print("end", site, log["success"], token, log["wall_s"], log["rss_kib"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
