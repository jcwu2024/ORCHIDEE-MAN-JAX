"""D9 independent full JAX sample. Never produce network labels or run on a login host."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_plan as plan
from . import bridge_cold_native as cold
from . import hybrid_run
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_native as native
from . import multisoil_restart as restart
from . import teacher50_store as store
from .delivery_capture import prepare, verify
from .fit_horizon import write

TAG = "hybrid-atlas-f5e254c1"
BASE = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TP = BASE / "transfer" / TAG
WP = BASE / "worktrees" / TAG
OUT = BASE / "outputs/research" / TAG
LAUNCHER = BASE / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
SOURCES = tuple(
    dict.fromkeys(
        (*native.SOURCES, "multisoil_restart", "atlas_remote", "atlas_plan", "expand_blocks", "net5_inventory")
    )
)
CONFIG = Path("configs/orchidee_man_250919.yaml")
# Control at the 1961/62 join, then 39 uninterrupted original-parameter trajectories.
TRAIN = (
    "141.0-075.0",
    "315.0-097.0",
    "223.0-103.0",
    "291.0-087.0",
    "231.0-115.0",
    "307.0-075.0",
    "325.0-103.0",
    "109.0-107.0",
    "255.0-101.0",
    "277.0-105.0",
    "221.0-107.0",
    "225.0-101.0",
    "331.0-085.0",
    "249.0-115.0",
    "291.0-089.0",
    "247.0-115.0",
    "287.0-107.0",
    "239.0-115.0",
    "103.0-109.0",
    "281.0-091.0",
)
DEV = (
    "259.0-097.0",
    "321.0-075.0",
    "163.0-101.0",
    "339.0-097.0",
    "237.0-069.0",
    "003.0-077.0",
    "261.0-095.0",
    "163.0-105.0",
    "259.0-099.0",
    "167.0-101.0",
    "163.0-109.0",
    "007.0-071.0",
    "221.0-111.0",
    "083.0-109.0",
    "089.0-105.0",
    "257.0-099.0",
    "291.0-091.0",
    "163.0-103.0",
    "165.0-101.0",
    "291.0-093.0",
)
SITES = TRAIN[:2] + DEV[:1] + TRAIN[2:3] + DEV[1:] + TRAIN[3:]


def scope():
    plan.registered()
    plan.fit_only(TRAIN)
    verify(
        common.CAMPAIGN == plan.NAME and len(set(SITES)) == len(SITES) == 40 and set(DEV) <= set(plan.DEV), "D9 sample"
    )
    verify(all(set(plan.SITES[s] for s in group) == {1, 2, 3, 4, 5, 7} for group in (TRAIN, DEV)), "soil strata")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(a):
    scope()
    verify(
        git("rev-parse", "HEAD:jax_orchidee") == plan.meta.TREE
        and not git("status", "--porcelain", "--", "jax_orchidee", "research/monthly_coarse_graining"),
        "committed source",
    )
    a.output.mkdir(parents=True, exist_ok=False)
    entries = {}
    raw, _ = inputs.checked_files(a.root)
    static = list((a.root / "data/INPUTDIR_ZZ").glob("*")) + list((a.root / "data/MICT_BIOE/Input").glob("*.nc"))
    static.append(a.root / "data/MICT_BIOE/Input/Population/popd_1901.nc")
    assets = {p.relative_to(a.root).as_posix(): digest(p) for p in sorted(static) if p.is_file()}
    verify(len(assets) == 16 and digest(a.root / CONFIG) == plan.meta.CONFIG, "static assets")
    with tarfile.open(a.output / "decks.tar.gz", "x:gz") as f:
        f.add(a.root / CONFIG, arcname=CONFIG.as_posix(), recursive=False)
        for i, s in enumerate(SITES):
            proof, _ = common.paper(a.root, s)
            for k in ("original", "used"):
                path = Path(proof[k])
                verify(
                    not path.is_absolute()
                    and path.parts[0] == "reference"
                    and ".." not in path.parts
                    and s in path.parts,
                    "relative references",
                )
                proof[k] = path.as_posix()
                f.add(a.root / path, arcname=proof[k], recursive=False)
            entries[s] = dict(
                index=i,
                site=s,
                role=plan.ROWS[s]["role"],
                njsc=plan.SITES[s],
                paper=proof,
                through=1962 if i == 0 else 2010,
            )
    payload = dict(
        protocol=plan.PROTOCOL,
        split=plan.SPLIT_SHA,
        physics=plan.meta.TREE,
        commit=git("rev-parse", "HEAD"),
        source=common.scripts(SOURCES),
        assets=assets,
        stations=entries,
        forcing={k: v["sha256"] for k, v in raw.items()},
        decks=digest(a.output / "decks.tar.gz"),
    )
    write(a.output / "plan.json", payload)
    print(payload["commit"], digest(a.output / "plan.json"), payload["decks"], len(entries))


def status(a):
    import resource

    return dict(peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, cpu_s=process_time(), cpu=a.cpu)


def verify_plan(a):
    scope()
    host = socket.gethostname().split(".")[0]
    if a.mode == "probe":
        verify(
            host in {f"ibtest0{i}" for i in range(1, 5)} and not os.getenv("SLURM_JOB_ID") and a.index == 0,
            "free probe",
        )
    else:
        verify(
            os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and a.index == int(os.environ["SLURM_ARRAY_TASK_ID"])
            and int(os.environ["SLURM_CPUS_PER_TASK"]) == 1
            and not host.startswith(("ibtest", "ibcln")),
            "paid allocation",
        )
    verify(os.sched_getaffinity(0) == {a.cpu}, "single pinned CPU")
    a.root = TP / "inputs"
    a.cache = OUT / "jit"
    for path in (a.root, TP, WP, OUT, LAUNCHER):
        verify(path.resolve() == path and path.exists(), "remote root")
    verify((a.root / "data").resolve() == BASE / "data" and Path.cwd().resolve() == WP, "execution checkout")
    plan_data = json.loads(plan.meta.checked(TP / "plan.json", a.pin))
    verify(
        plan_data["commit"] == git("rev-parse", "HEAD")
        and plan_data["physics"] == git("rev-parse", "HEAD:jax_orchidee") == plan.meta.TREE
        and plan_data["protocol"] == plan.PROTOCOL
        and plan_data["split"] == plan.SPLIT_SHA
        and plan_data["source"] == common.scripts(SOURCES),
        "deployment",
    )
    a.site = SITES[a.index]
    job = plan_data["stations"][a.site]
    proof, deck = common.paper(a.root, a.site)
    verify(
        proof == job["paper"]
        and job["njsc"] == plan.SITES[a.site]
        and job["index"] == a.index
        and job["role"] == plan.ROWS[a.site]["role"]
        and job["through"] == (1962 if a.index == 0 else 2010),
        "deck or role",
    )
    dest = OUT / (f"probe-{a.probe}" if a.mode == "probe" else f"native-{a.index:02d}")
    verify(dest.resolve() == dest, "remote output")
    a.output = dest
    _, ident = common.runtime(a)
    verify(
        ident["source_sha256"] == store.PACKAGE
        and ident["packages"]["jax"] == "0.10.1"
        and ident["x64"]
        and ident["backend"] == "cpu"
        and not ident["disable_jit"],
        "canonical runtime",
    )
    return plan_data, job, proof, deck, ident


def cold_day(a, proof, deck, r):
    cfg, ctx, r["checks"] = prepare(a.root, a.output, proof, deck, 1.0)
    result, r["cold"] = cold.first_day(cfg, ctx, a.output)
    state = result.day_end_state
    verify(int(state.source_clock_runtime.last_applied_istp) == 48 and int(state.tstep) == 47, "day one")
    r["forcing"] = hybrid_run.source_year(a.root, result.prepared_context, 1961, 0)
    row = np.asarray(hybrid_run.daily(result))
    r.update(
        fields=list(hybrid_run.FIELDS),
        daily=row.tolist(),
        ledger=hybrid_run.audit(row[None], 0.0),
        state=cold.packet(a.output / "day1.pkl", state),
    )
    verify(
        digest(a.output / "day1.pkl") == r["state"]
        and digest(a.output / "step1.pkl") == r["cold"]["first_half_hour_sha"],
        "probe readback",
    )


def worker(a):
    import psutil

    m, job, proof, deck, ident = verify_plan(a)
    output = a.output
    root = json.loads((output / "inputs.json").read_bytes())
    verify(root["runtime"] == ident and root["plan"] == a.pin and root["job"] == job, "worker identity")
    state = None if a.year == 1961 else native.previous_state(output, a.year - 1, a.previous, a.site)
    prior = a.previous
    verify(1961 <= a.year <= job["through"], "worker range")
    for year in range(a.year, min(a.year + 6, job["through"] + 1)):
        path = output / str(year)
        state, pin = native.simulate(a, proof, deck, path, state, year)
        write(path / "link.json", dict(year=year, previous=prior, annual=pin, **status(a)))
        _, summary, _ = restart.validate(path, proof, year, prior, job["njsc"])
        verify(summary["forcing_sha256"] == m["forcing"][str(year)], "driver file")
        prior = pin
        if psutil.Process().memory_info().rss > 8 * 2**30:
            break


def run(a):
    start = perf_counter(), process_time()
    m, job, proof, deck, ident = verify_plan(a)
    a.output.mkdir(exist_ok=False)
    record = dict(
        job=job,
        site=a.site,
        mode=a.mode,
        plan=a.pin,
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        commit=m["commit"],
        source=m["source"],
        runtime=ident,
        node=socket.gethostname(),
        command=sys.argv,
        allocation={
            k: v
            for k, v in os.environ.items()
            if k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK")
        },
    )
    write(a.output / "inputs.json", record)
    try:
        for path, pin in m["assets"].items():
            verify(digest(a.root / path) == pin, "asset " + path)
        if a.mode == "probe":
            cold_day(a, proof, deck, record)
            verify(record["forcing"]["forcing_sha256"] == m["forcing"]["1961"], "weather")
        else:
            years = record["years"] = {}
            previous = "-"
            year = 1961
            record.update(child_cpu_s=0.0, child_peak_mib=0.0)
            while year <= job["through"]:
                cmd = [
                    str(LAUNCHER),
                    "-B",
                    "-u",
                    "-m",
                    __package__ + ".atlas_remote",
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
                    previous,
                ]
                subprocess.run(cmd, check=True)
                first = year
                while year <= job["through"] and (a.output / str(year) / "link.json").exists():
                    pin, t, link = restart.validate(a.output / str(year), proof, year, previous, job["njsc"])
                    verify(t["forcing_sha256"] == m["forcing"][str(year)], "annual forcing")
                    years[str(year)] = previous = pin
                    record["last_clock"] = t["last_clock"]
                    year += 1
                verify(year > first, "no progress")
                record["child_cpu_s"] += link["cpu_s"]
                record["child_peak_mib"] = max(record["child_peak_mib"], link["peak_mib"])
                write(a.output / "progress.json", record)
            verify(record["last_clock"] == (job["through"] - 1960) * 17520, "reference horizon")
        record.update(**store.elapsed(start), supervisor=status(a))
        token = store.seal(a.output, record)
        print("D9 result", a.site, a.mode, token, record["wall_s"], flush=True)
        bundle = OUT / (a.output.name + ".tar.gz")
        with tarfile.open(bundle, "x:gz", compresslevel=3) as f:
            f.add(a.output, arcname=a.output.name)
        print("D9 archive", bundle.name, bundle.stat().st_size, digest(bundle), flush=True)
    except BaseException:
        write(a.output / "failure.json", dict(error=traceback.format_exc(), **store.elapsed(start)))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="mode", required=True)
    local = cmds.add_parser("pack")
    local.add_argument("--root", type=Path, required=True)
    local.add_argument("--output", type=Path, required=True)
    for action in ("probe", "full", "worker"):
        task = cmds.add_parser(action)
        task.add_argument("--pin", required=True)
        task.add_argument("--index", type=int, choices=range(40), required=True)
        task.add_argument("--cpu", type=int, required=True)
        task.add_argument("--probe", type=int, choices=range(1, 10), default=1)
        if action == "worker":
            task.add_argument("--year", type=int, required=True)
            task.add_argument("--previous", required=True)
    a = p.parse_args()
    (pack if a.mode == "pack" else worker if a.mode == "worker" else run)(a)
