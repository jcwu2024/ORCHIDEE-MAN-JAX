"""Independent full-JAX control for a frozen D9 training failure. No D9 writer is used."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from research.monthly_coarse_graining import multisoil_native as native
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.fit_water import scripts
from research.monthly_coarse_graining.memory_inputs import runtime

from .. import experiment
from . import source


def room():
    free = psutil.virtual_memory().available / 2**30
    # Windows committed allocations also compete for page-file headroom.
    if os.name == "nt":

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong)
                for k in ("total", "avail", "limit", "commit_free", "address", "available", "extended")
            ]

        info = Memory()
        info.length = ctypes.sizeof(info)
        verify(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)), "Windows memory status")
        return free, info.commit_free / 2**30
    return free, free


def budget():
    start = time.perf_counter()
    while True:
        free, commit = room()
        if free >= 20 and commit >= 15:
            return dict(available_gib=free, commit_free_gib=commit, wait_s=time.perf_counter() - start)
        time.sleep(15)


def settings(case):
    return dict(
        site=case.site,
        identity=case.identity,
        inputs=case.pins["input"],
        paper=case.weather["paper"],
        njsc=case.weather["njsc"],
        arm="base",
        first_clock=1,
        through=2010,
        native_sources=scripts(native.SOURCES),
        flags=case.flags,
        controls=case.controls,
    )


def worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=range(1961, 2011))
    parser.add_argument("--pin", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["ORCHIDEE_REPO_ROOT"]).resolve()
    verify(
        args.output.resolve().parent == root / source.OUT
        and not (args.output / "complete.json").exists()
        and not (args.output / "failure.json").exists(),
        "isolated native output",
    )
    cfg = source.checked(args.output / "request.json", args.pin)
    args.root, args.cpu, args.cache, args.site = root, cfg["cpu"], Path(cfg["cache"]), cfg["site"]
    proc, ident = runtime(args)
    if os.name == "nt":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    verify(
        args.cache.resolve().is_relative_to(Path(os.environ["TEMP"]).resolve())
        and cfg["runtime"] == ident
        and cfg["physics"] == source.PHYSICS
        and cfg["commit"] == experiment.git("rev-parse", "HEAD")
        and cfg["snapshot"] == source.PIN,
        "native runtime",
    )
    rec = dict(physics=source.PHYSICS, runtime=ident)
    db = source.Snapshot(root, rec)
    case = source.Input(db, args.site)
    verify(
        case.bad
        and all(cfg[k] == v for k, v in settings(case).items())
        and all(rec["atlas_sources"][k] == v for k, v in cfg["atlas_sources"].items()),
        "pinned native case",
    )
    year = args.worker
    if year == 1961:
        prev = "-"
        state = None
    else:
        chain = source.checked(args.output / ("through-" + str(year - 1) + ".json"), sys.stdin.readline().strip())
        verify(chain["request"] == args.pin and chain["year"] == year - 1, "wrong handoff")
        prev = chain["annual"]
        state = native.previous_state(args.output, year - 1, prev, args.site)
    with source.registration(args.site):
        for y in range(year, min(year + 4, 2011)):
            folder = args.output / str(y)
            state, pin = native.simulate(args, case.weather["paper"], case.deck, folder, state, y)
            write(
                folder / "link.json",
                dict(
                    year=y,
                    previous=prev,
                    annual=pin,
                    peak_mib=proc.memory_info().peak_wset / 2**20,
                    cpu_s=time.process_time(),
                ),
            )
            prev = pin
            free, commit = room()
            if proc.memory_info().rss > 4.0 * 2**30 or free < 19 or commit < 11:
                break
    db.finish()


def run(args, record):
    db = source.Snapshot(args.root, record)
    case = source.Input(db, args.case)
    verify(
        args.case in db.failed and args.output.resolve().parent == args.root.resolve() / source.OUT,
        "failure controls only",
    )
    record.update(**settings(case), years={}, native_peak_mib=0.0, native_cpu_s=0.0, headroom={})
    request = args.output / "request.json"
    write(request, dict(record, cache=str(args.cache)))
    request_pin = record["request"] = sha(request.read_bytes())
    year, prev, stock, chain = 1961, "-", 0.0, "-"
    while year <= 2010:
        record["headroom"][str(year)] = budget()
        command = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            __spec__.name,
            "--worker",
            str(year),
            "--pin",
            request_pin,
            "--output",
            str(args.output),
        ]
        subprocess.run(command, check=True, input=chain + "\n", text=True)
        enter = year
        while year <= 2010 and (args.output / str(year)).exists():
            folder = args.output / str(year)
            link = json.loads((folder / "link.json").read_bytes())
            pin = link["annual"]
            meta, daily, _, _ = pairs.native_year(folder, year, case.weather, pin, prev, stock)
            if year == 1961:
                cold = meta["cold"]
                verify(
                    cold["mode"] == "cold_start_no_restart"
                    and cold["first_istp"] == 1
                    and cold["initial_carbon"] == meta["initial"] == 0
                    and sha((folder / "step1.pkl").read_bytes()) == cold["first_half_hour_sha"],
                    "cold proof",
                )
            record["years"][str(year)] = pin
            record["native_peak_mib"] = max(record["native_peak_mib"], link["peak_mib"])
            prev, stock = pin, float(daily[-1, 6])
            record["last_clock"] = meta["last_clock"]
            year += 1
        verify(year > enter, "empty native block")
        record["native_cpu_s"] += link["cpu_s"]
        path = args.output / ("through-" + str(year - 1) + ".json")
        write(path, dict(request=request_pin, year=year - 1, annual=prev, prior_block=chain))
        chain = sha(path.read_bytes())
        print("verified", case.site, year - 1, record["native_peak_mib"], record["native_cpu_s"], flush=True)
    verify(record["last_clock"] == 876000 and len(record["years"]) == 50, "incomplete native")
    db.finish()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        experiment.execute(run, cases=source.roster())
