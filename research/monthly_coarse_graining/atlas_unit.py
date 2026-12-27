"""D9 deployment overlay. One process per physical year, identical model, checkpoints and gates.

Keep the reviewed 9c49397c checkout untouched. The script is invoked by absolute
path with the checkout first on PYTHONPATH. The only free tests replay a single
year from the original job's pinned year-end. No production resumptions.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path
from time import perf_counter, process_time, sleep

import numpy as np
import psutil

from research.monthly_coarse_graining import atlas_remote as base
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_native as native
from research.monthly_coarse_graining import multisoil_restart as restart
from research.monthly_coarse_graining.delivery_capture import verify
from research.monthly_coarse_graining.fit_horizon import write

CONTROL = {
    0: (1962, "96ad966807ef14ff0395771556c7f98cf38ab585d0cf63fdcc6b4c20861d5f01"),
    1: (1963, "df944aba91e907b9e18a3dbdf48187807a01ffb1e720b99f59effb86b2f43740"),
    2: (1962, "f8f3d19bc7373e2f07b00d5faba25dd8fa5cbc1e312ad6c80d4a8ab8a09afb65"),
    3: (1962, "ad520c438c74ef10fea43a4c2fc9cb5a44383b3c0f3fd47cbb936b2106228df2"),
}
DECK = "ebdf2dea102175d4973bcfce8bfcafdfdf05973e2deadacbd312b682f18ac693"
PREVIOUS = "4c50f5303044c9d767f8290b5067af64dc2a8a46fbe4da29ea1b0eec117ede6e"
SCRIPT = base.TP / "atlas_unit.py"


def bounds(index, check):
    if check:
        return CONTROL[index]
    verify(index in range(4, 40), "only third batch")
    return 1961, "-"


def inputs(a):
    year, pin = bounds(a.index, a.check)
    verify(SCRIPT.resolve() == Path(__file__).resolve() == SCRIPT and a.pin == DECK, "overlay identity")
    if a.check:
        # Probe mode verifies the original free node, package and manifest. Then
        # bind exactly the source of this single transition before reading state.
        probe = argparse.Namespace(cpu=a.cpu, mode="probe", probe=4, pin=a.pin, index=0)
        m, _, _, _, ident = base.verify_plan(probe)
        a.root, a.cache = probe.root, probe.cache
        a.site = base.SITES[a.index]
        job = m["stations"][a.site]
        proof, deck = common.paper(a.root, a.site)
        verify(
            job["paper"] == proof and job["index"] == a.index and job["njsc"] == base.plan.SITES[a.site], "control deck"
        )
        a.output = base.OUT / f"unit-check-{a.index:02}-{a.check:02}"
    else:
        m, job, proof, deck, ident = base.verify_plan(a)
    verify(a.output.resolve() == a.output, "unit path")
    return year, pin, m, job, proof, deck, ident


def unit(a):
    first, anchor, m, job, proof, deck, ident = inputs(a)
    supervisor = json.loads((a.output / "inputs.json").read_bytes())
    verify(
        supervisor["overlay"] == base.digest(SCRIPT)
        and supervisor["plan"] == a.pin
        and supervisor["runtime"] == ident
        and supervisor["job"] == job,
        "parent identity",
    )
    year = a.year
    verify((year == first and a.previous == anchor) or (not a.check and first < year <= 2010), "worker bounds")
    origin = base.OUT / f"native-{a.index:02}" if a.check else a.output
    if year == 1961:
        state = None
    else:
        state = native.previous_state(origin, year - 1, a.previous, a.site)
    here = a.output / str(year)
    _, pin = native.simulate(a, proof, deck, here, state, year)
    write(here / "link.json", dict(year=year, previous=a.previous, annual=pin, **base.status(a)))
    _, info, _ = restart.validate(here, proof, year, a.previous, job["njsc"])
    verify(info["forcing_sha256"] == m["forcing"][str(year)], "worker forcing")


def headroom():
    t = perf_counter()
    while True:
        free = psutil.virtual_memory().available / 2**30
        if free >= 20:
            return [free, perf_counter() - t]
        verify(perf_counter() - t < 300, "shared host headroom")
        sleep(15)


def supervise(a):
    start = perf_counter(), process_time()
    first, anchor, m, job, proof, _, ident = inputs(a)
    last = first if a.check else 2010
    a.output.mkdir(exist_ok=False)
    r = dict(
        site=a.site,
        job=job,
        mode="unit-check" if a.check else "full",
        plan=a.pin,
        protocol=base.plan.PROTOCOL,
        physics=base.plan.meta.TREE,
        commit=m["commit"],
        source=m["source"],
        runtime=ident,
        node=socket.gethostname(),
        command=sys.argv,
        overlay=base.digest(SCRIPT),
        unit_shell=base.digest(base.TP / "atlas_unit.sh"),
        first=first,
        through=last,
        anchor=anchor,
        allocation={
            k: v
            for k, v in os.environ.items()
            if k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK")
        },
    )
    write(a.output / "inputs.json", r)
    try:
        for key, pin in m["assets"].items():
            verify(base.digest(a.root / key) == pin, "pinned asset")
        prev = anchor
        r.update(years={}, child_peak_mib=0.0, child_cpu_s=0.0, headroom={})
        for year in range(first, last + 1):
            r["headroom"][str(year)] = headroom()
            cmd = [
                str(base.LAUNCHER),
                "-B",
                "-u",
                str(SCRIPT),
                "worker",
                "--index",
                str(a.index),
                "--pin",
                a.pin,
                "--cpu",
                str(a.cpu),
                "--year",
                str(year),
                "--previous",
                prev,
                "--check",
                str(a.check),
            ]
            subprocess.run(cmd, check=True)
            pin, info, link = restart.validate(a.output / str(year), proof, year, prev, job["njsc"])
            verify(info["forcing_sha256"] == m["forcing"][str(year)], "supervisor forcing")
            r["years"][str(year)] = prev = pin
            r["last_clock"] = info["last_clock"]
            r["child_cpu_s"] += link["cpu_s"]
            r["child_peak_mib"] = max(r["child_peak_mib"], link["peak_mib"])
            write(a.output / "progress.json", r)
        verify(r["last_clock"] == (last - 1960) * 17520, "annual end")
        if a.check:
            h = base.OUT / f"native-{a.index:02}" / str(last)
            old = json.loads((h / "first.json").read_bytes())
            r["first_error"] = max(abs(old["first"][k] - v) for k, v in info["first"].items())
            verify(old["forcing_sha256"] == info["forcing_sha256"] and r["first_error"] <= 1e-8, "cold handoff replay")
            if a.index == 0:
                verify(base.digest(h / "days.npy") == PREVIOUS, "control source")
                arr = np.load(h / "days.npy", allow_pickle=False)
                rerun = np.load(a.output / str(last) / "days.npy", allow_pickle=False)
                r["control"] = float(np.max(abs(arr - rerun)))
                verify(
                    arr.shape == rerun.shape == (365, 10)
                    and r["control"] <= 1e-8
                    and np.array_equal(np.sign(arr[:, 0]), np.sign(rerun[:, 0])),
                    "control agreement",
                )
        r.update(**base.store.elapsed(start), supervisor=base.status(a))
        token = base.store.seal(a.output, r)
        print("D9 result", a.site, r["mode"], token, r["wall_s"], r["child_peak_mib"], r.get("control"), flush=True)
        dest = base.OUT / (a.output.name + ".tar.gz")
        with tarfile.open(dest, "x:gz", compresslevel=3) as f:
            f.add(a.output, arcname=a.output.name)
        print("D9 archive", dest.name, dest.stat().st_size, base.digest(dest), flush=True)
    except BaseException:
        write(a.output / "failure.json", dict(error=traceback.format_exc(), **base.store.elapsed(start)))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["worker", "full"])
    p.add_argument("--index", type=int, choices=range(40), required=True)
    p.add_argument("--check", type=int, choices=range(10), required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--year", type=int)
    p.add_argument("--previous")
    a = p.parse_args()
    (unit if a.mode == "worker" else supervise)(a)
