"""Bounded independent snow diagnostics in the same registered checkout as the annual panel.

rank 0 follows 089 across a shifted storm. rank 1 observes the actual 319 storm.
The 319 writer is observed only by the instrumented full driver.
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

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import quota, remote
from ..winter import column, forcing, native, run
from . import records, schedule
from .trace_snow import writer

BASE = quota.RT / "outputs/research/compact-renew-7ad17f81"
ARMS = (("shift089", "full-shift089"), ("full-snow319",))
WINDOW = (17233, 19104)
SITE = "089.0-119.0"
LIMIT = 6000


def temperature(days, log):
    # Keep the source interpolation including D1's sample 4 as the previous endpoint.
    k = 17520
    air = days.air.temp_air.ravel()
    np.testing.assert_array_equal((air[k + 11] - air[k + 47]) * (1 / 12) + air[k + 47], air[k])
    log["storm_input"] = dict(
        december_mm=float(days.precip_snow[359:365].sum()),
        january_mm=float(days.precip_snow[365:370].sum()),
        last=float(air[k - 1]),
        first=float(air[k]),
        previous=float(air[k + 47]),
        new_year_step=float(air[k] - air[k - 1]),
        window_peak=float(np.abs(np.diff(air[359 * 48 : 370 * 48])).max()),
        unaltered_peak=float(np.abs(np.diff(air[: 359 * 48])).max()),
    )
    verify(log["storm_input"]["december_mm"] > 0 and log["storm_input"]["january_mm"] > 0, "untriggered snow input")


def action(folder, code, key, fee):
    sample = key == "probe"
    native_run = key.startswith("full-") or sample
    case = "snow319" if sample else key.removeprefix("full-")
    folder.mkdir()
    m = dict(
        code=code,
        job=os.getenv("SLURM_JOB_ID"),
        arm=key,
        input={},
        folder=str(folder),
        files={},
        host=platform.node(),
        release=False,
        fee=fee,
        finished=False,
    )
    t, cpu = time.monotonic(), time.process_time()
    try:
        m["capacity"] = quota.capture(folder, 1400 if sample else LIMIT + 480, paired=True)
        m["runtime"] = remote.environment()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            if sample:
                m["binding"] = {}
                with forcing.bind("shift089", Path(tmp), m["binding"], years=2) as (_, days, _):
                    temperature(days, m)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            with forcing.bind(case, Path(tmp), m["input"], years=1 if case == "snow319" else 2) as (start, days, ctx):
                m["prepared"] = time.monotonic() - t
                print("prepared", key, m["prepared"], flush=True)
                if case == "shift089":
                    temperature(days, m)
                    verify(m["input"]["site"] == SITE and m["input"]["intervention"], "scope")
                    m["january"] = start["january"]
                    if not sample:
                        trial = json.loads((folder.parent.parent / "storm-test-01" / "probe" / "run.json").read_bytes())
                        verify(
                            trial["binding"] == json.loads(run.encode(m["input"]))
                            and trial["storm_input"] == m["storm_input"],
                            "scenario changed",
                        )
                if native_run:
                    native.full(
                        folder,
                        ctx,
                        days,
                        m,
                        probe=sample,
                        snow=(case == "snow319" and not sample),
                        writer=writer if case == "snow319" else None,
                    )
                else:
                    column.experiment(case, folder, start, days, m)
                if sample:
                    verify(m["restart"]["clock"] == 1392, "preflight restart")
                    m["test_only"] = True
        m["finished"] = True
    except Exception:
        m["failure"] = traceback.format_exc()
        raise
    finally:
        import resource

        m.update(
            wall_s=time.monotonic() - t,
            cpu_s=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        pin = records.write(folder / "run.json", run.encode(m))
        if m["finished"]:
            records.write(folder / "receipt", (pin + "\n").encode())
        print("end", key, pin, m["finished"], m["wall_s"], m["rss_kib"], flush=True)


def load(folder, code, key):
    m = run.load(folder, code, key)
    if "restart" in m:
        pkg.read_npz(folder / "restart.npz", m["restart"]["file"])
    verify(m["folder"] == str(folder) and m["finished"] and m["arm"] == key, "wrong storm arm")

    def extract(stem):
        return pkg.read_npz(folder / (stem + ".npz"), m["files"][stem])

    if key == "probe":
        z = extract("sample")
        np.testing.assert_array_equal(z["clock"], np.arange(49, 97))
        verify(
            m["test_only"]
            and m["binding"]["site"] == SITE
            and "tap_post_liq" in z
            and "tap_read_liq" in z
            and m["restart"]["clock"] == 1392,
            "unobserved probe",
        )
    else:
        verify(m["ctrl_exact"], "instrumentation or restart changed state")
        if key == "full-snow319":
            z = extract("window")
            np.testing.assert_array_equal(z["clock"], np.arange(9457, 9601))
            verify(z["tap_pre_snowliq"][9538 - 9457, 0] > 0, "not the original switch")
        else:
            if key == "full-shift089":
                parts = [extract("steps-" + str(y)) for y in (1961, 1962)]
                z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                verify(m["restart"]["clock"] == 17520 and m["1962"]["annual"]["identical"], "snow restart")
            else:
                z = extract("window")
                verify("before-365" in m["files"], "missing December")
            np.testing.assert_array_equal(z["clock"], np.arange(WINDOW[0], WINDOW[1] + 1))
            j = 17520 - WINDOW[0]
            print(
                "swe",
                key,
                float(z["snow_mass"][j]),
                float(z["previous_snow"][j + 1]),
                float(z["snow_mass"][j + 1]),
                flush=True,
            )
    print("verified", key, (folder / "receipt").read_text().strip(), flush=True)


def main(args):
    mode, code, label, rank, used, proof, key = args
    sample = label == "storm-test-01"
    paid = label == "storm-01"
    verify(
        re.fullmatch("[a-f0-9]{40}", code)
        and (paid or sample)
        and mode in ("run", "read")
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == Path(__file__).resolve().parents[3]
        and BASE.resolve(strict=True) == BASE
        and (BASE / label).resolve() == BASE / label,
        "identity",
    )
    job = os.getenv("SLURM_JOB_ID")
    verify(0 <= int(used) <= schedule.BUDGET - (2 * LIMIT if paid else 0), "campaign ceiling")
    if sample:
        verify(
            not job
            and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
            and rank == "0"
            and key == "probe"
            and proof == "free",
            "sample",
        )
    else:
        verify(
            job
            and job.isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and rank == os.environ["SLURM_PROCID"]
            and key in ARMS[int(rank)],
            "scope",
        )
        path = BASE / "storm-test-01" / "probe"
        verify(
            sha((path / "run.json").read_bytes()) == proof == (path / "receipt").read_text().strip(), "unbound pilot"
        )
        load(path, code, "probe")
    folder = BASE / label / key
    verify(folder.resolve() == folder, "output")
    if mode == "read":
        return load(folder, code, key)
    action(folder, code, key, dict(charged_or_reserved_before=int(used), maximum_core_seconds=2 * LIMIT if paid else 0))


if __name__ == "__main__":
    main(sys.argv[1:])
