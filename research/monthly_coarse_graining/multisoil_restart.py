"""Memory-bounded supervisor of the unchanged, single-year D5 native worker.

An interrupted attempt stays immutable. Check the annual hash chain up to
the caller's independent pin, copy only completed years and feed the original
worker its own native checkpoint. Never consult the compact reference.
"""

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep

import psutil

from . import multisoil_common as common
from . import multisoil_native as native
from .delivery_capture import sha, verify
from .fit_horizon import write


def capacity():
    ram = psutil.virtual_memory().available / 2**30
    if os.name != "nt":
        return ram, ram

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (k, ctypes.c_uint64)
            for k in ("phys", "free", "commit", "commit_free", "virtual", "address_free", "extended")
        ]

    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return ram, status.commit_free / 2**30


def enough(ram, commit):
    # 6.4 GiB observed native peak and extra headroom for the shared host.
    if common.CAMPAIGN:
        # D5 peaked at 8.2 GiB. Keep headroom for parallel physical audits.
        return ram >= 16 and commit >= 18
    return ram >= 12 and commit >= 13


def headroom():
    t = perf_counter()
    while True:
        free = capacity()
        if enough(*free):
            return dict(ram_free_gib=free[0], commit_free_gib=free[1], wait_s=perf_counter() - t)
        verify(perf_counter() - t < 3600, "insufficient host headroom for another year")
        print("waiting for memory", free, flush=True)
        sleep(20)


def boundary(row, link, proof, year, digest, previous, cls):
    clock = (year - 1961) * 17520
    verify(
        link["year"] == row["year"] == year
        and link["previous"] == previous
        and link["annual"] == digest
        and row["site"] == proof["site"]
        and row["deck_sha256"] == proof["deck"]
        and row["parameters"] == proof["parameter_readback"]
        and row["arjv"] == proof["arjv"]
        and row["njsc"] == cls
        and row["initial_clock"] == clock
        and row["last_clock"] == clock + 17520,
        "checkpoint boundary",
    )


def validate(folder, proof, year, previous, cls):
    link = json.loads((folder / "link.json").read_bytes())
    raw = (folder / "year.json").read_bytes()
    digest = sha(raw)
    row = json.loads(raw)
    boundary(row, link, proof, year, digest, previous, cls)
    hashes = {
        "days.npy": row["daily"],
        "day1.pkl": row["first_sha"],
        "final.pkl": row["final"],
        "used_run.def": proof["deck"],
    }
    if year == 1961:
        hashes["step1.pkl"] = row["cold"]["first_half_hour_sha"]
    verify(
        not folder.is_symlink()
        and {f.name for f in folder.iterdir()} == {*hashes, "first.json", "year.json", "link.json"},
        "annual file list",
    )
    for path in folder.iterdir():
        verify(path.is_file() and not path.is_symlink(), "nonregular annual entry")
    for name, expected in hashes.items():
        verify(sha((folder / name).read_bytes()) == expected, "annual file " + name)
    return digest, row, link


def run(args, r):
    main = Path(__file__)
    supervisor = sha(main.read_bytes())
    verify(bool(args.pin) == bool(args.resume) == (args.last != 1960) and args.last < args.through, "resume controls")
    proof, _ = common.paper(args.root, args.site)
    r.update(
        paper=proof,
        years={},
        last_clock=0,
        child_cpu_s=0.0,
        child_peak_mib=0.0,
        supervisor=supervisor,
        retained_sum_year_cpu_s=0.0,
        headroom={},
        prior=args.resume,
        prefix_pin=args.pin,
    )
    write(args.output / "paper.json", proof)
    prior = None
    if args.resume:
        verify(re.fullmatch("native-[0-9]+", args.resume) and args.resume != args.output.name, "previous sibling")
        prior = args.output.parent / args.resume
        verify(
            prior.is_dir() and not prior.is_symlink() and not (prior / "complete.json").exists(),
            "failed attempt required",
        )
        original = (prior / "inputs.json").read_bytes()
        old = json.loads(original)
        verify(
            all(old[k] == r[k] for k in ("site", "stage", "source", "njsc", "plan", "physics", "runtime", "roster"))
            and json.loads((prior / "paper.json").read_bytes()) == proof,
            "previous origin",
        )
        r.update(prior_receipt=sha(original))
    previous = "-"
    for year in range(1961, args.through + 1):
        path = args.output / str(year)
        t = perf_counter()
        if year <= args.last:
            expected, _, _ = validate(prior / str(year), proof, year, previous, r["njsc"])
            if year == args.last:
                verify(expected == args.pin, "pinned final link")
            shutil.copytree(prior / str(year), path)
        else:
            r["headroom"][str(year)] = headroom()
            command = [
                sys.executable,
                "-B",
                "-u",
                "-m",
                native.__name__,
                "--root",
                str(args.root),
                "--cache",
                str(args.cache),
                "--cpu",
                str(args.cpu),
                "--output",
                str(args.output),
                "--site",
                args.site,
                "--through",
                str(args.through),
                "--chunk",
                "1",
                "--worker",
                str(year),
                "--previous",
                previous,
            ]
            subprocess.run(command, check=True)
        digest, row, link = validate(path, proof, year, previous, r["njsc"])
        if year <= args.last:
            verify(digest == expected, "copied annual digest")
            r["retained_sum_year_cpu_s"] += row["cpu_s"]
        else:
            r["child_cpu_s"] += link["cpu_s"]
            r["child_peak_mib"] = max(r["child_peak_mib"], link["peak_mib"])
        previous = r["years"][str(year)] = digest
        r["last_clock"] = row["last_clock"]
        print(args.site, "through", year, "recovered" if year <= args.last else "new", perf_counter() - t, flush=True)
        write(args.output / "progress.json", r)
    verify(
        sha(main.read_bytes()) == supervisor and r["last_clock"] == (args.through - 1960) * 17520, "supervisor or clock"
    )


if __name__ == "__main__":
    parser = common.parser(__doc__)
    parser.add_argument("--resume")
    parser.add_argument("--pin")
    parser.add_argument("--last", type=int, choices=range(1960, 2010), default=1960)
    parser.add_argument("--through", type=int, choices=range(1961, 2011), default=2010)
    common.job(parser.parse_args(), "native", native.SOURCES, run)
