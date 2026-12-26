"""D8 read-only D7 dependencies and separate, append-only jobs."""

import json
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

from . import compact_run, joint_eval, joint_fit
from . import joint_common as jc
from . import joint_plan as plan
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write

NAME = "net5_a57d8bd6"
OUT = common.roster.BASE / NAME
HERE = plan.HERE
PROTOCOL = "a0b54c79bb8f5ded7d1ec0d499661341f3dd5128b2a857daf894bdc5e07a0822"
D7 = "167263fd0445b012e08bc2ae1c7754bf26a5e272aa6ddaee66fa4fd778fdc33e"
TRAIN = plan.OLD + plan.EXTRA
SOURCES = (*joint_eval.SOURCES, "net5_common", "net5_loss", "net5_fit")


def register():
    plan.registered()
    verify(sha((HERE / "NET5_PROTOCOL.md").read_bytes()) == PROTOCOL, "D8 preregistration")
    raw = (HERE / "JOINT_MANIFEST.json").read_bytes()
    verify(sha(raw) == D7, "D7 manifest")
    old = json.loads(raw)
    verify(old["protocol"] == plan.PROTOCOL and old["baseline"] == joint_fit.PACKAGE, "D7 base")
    return old


def table(tag):
    entry = register()["tables"][tag]
    rows = joint_eval.table(f"JOINT_{tag}.tsv", entry["sha256"])
    verify(len(rows) == entry["rows"], "D7 row count")
    return rows


def run_pins():
    return {r["path"]: r["receipt"] for r in table("RUNS")}


def uses(root, sites, runtime):
    index = {r["site"]: r for r in table("USE")}
    verify(set(index) == set(jc.SITES), "D7 scope")
    rows, pins = {}, {}
    for site in sites:
        meta = index[site]
        r, pin = jc.use(root, site, pin=meta["pin"])
        verify(
            r["runtime"] == runtime
            and r["batch"] == meta["batch"]
            and r["strict"] == bool(int(meta["original_pass"]))
            and r["train"] == bool(int(meta["fit_allowed"])) == (site in TRAIN)
            and r["supervision"] == bool(int(meta["method_pass"])) is True
            and all(meta[x] == "1" for x in ("stock_pass", "process_pass", "signed_pass")),
            "D7 site evidence " + site,
        )
        rows[site], pins[site] = r, pin
    return rows, pins


def receipt(folder, stage, sources, pin=None):
    r, token = store.sealed(folder, pin)
    old = register()
    verify(
        r["protocol"] == PROTOCOL
        and r["d7"] == D7
        and r["stage"] == stage
        and r["runtime"] == old["runtime"]
        and r["physics"] == old["physics"]
        and r["source"] == common.scripts(sources),
        "D8 stage identity",
    )
    return r, token


def job(args, stage, sources, work):
    old = register()
    verify(common.CAMPAIGN == plan.NAME, "select D7 readers")
    folder = args.root / OUT / f"{stage}-{args.attempt:02}"
    verify(folder.resolve().parent == args.root.resolve() / OUT, "campaign path")
    verify(not args.cache.resolve().is_relative_to((args.root / common.roster.BASE).resolve()), "isolate cache")
    folder.mkdir(parents=True, exist_ok=False)
    args.output = folder
    record = dict(stage=stage, protocol=PROTOCOL, d7=D7, started=jc.now(), attempt=args.attempt)
    start = perf_counter(), process_time()
    try:
        proc, ident = common.runtime(args)
        record.update(common.identity(args), runtime=ident, source=common.scripts(sources))
        record["environment"] = {k: os.getenv(k) for k in compact_run.ENV}
        verify(
            ident == old["runtime"]
            and record["physics"] == old["physics"]
            and Path(record["module"]).resolve().parents[1] == HERE.parents[1],
            "D7 physical version, environment or worktree",
        )
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(folder / "inputs.json", record)
        work(args, record)
        register()
        verify(record["source"] == common.scripts(sources), "study code changed")
        record.update(**store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20, finished=jc.now())
        digest = store.seal(folder, record)
        print("sealed", stage, digest, record["wall_s"], flush=True)
    except BaseException as exc:
        record.update(**store.elapsed(start), reason=str(exc), error=traceback.format_exc(), finished=jc.now())
        write(folder / "failure.json", record)
        raise
