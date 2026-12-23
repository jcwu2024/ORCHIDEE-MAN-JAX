"""D3 CPU-only execution contract for the training-side 1961 experiment."""

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

from . import compact_run
from . import teacher50_inventory as inventory
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

D2 = inventory.BASE / "teacher50_e5c0e4eb"
OUT = inventory.BASE / "teacher_bulk_f660541f"
HERE = Path(__file__).parent
PROTOCOL = "f97e468f842127bee671360378d131dc1754abe406e2439cdf1eb6a51b4087cc"
PRIOR = "206b7f2487bc6de782b1e5154a33899985c90636eb05e61f83c83e557d2359d6"
SITES = inventory.candidate_sites()
SOURCES = (*store.SOURCES, "teacher50_inventory", "teacher_bulk")
AXES = compact_run.PARAMS
BASE = store.ARMS
EXTRA = {
    "maint_minus": (1.0, 0.85, 1.0, 1.0),
    "maint_plus": (1.0, 1.15, 1.0, 1.0),
    "alloc_minus": (1.0, 1.0, 0.9, 1.0),
    "alloc_plus": (1.0, 1.0, 1.1, 1.0),
}


def pilot():
    pinned = json.loads(store.origin.verified(HERE / "TEACHER50_MANIFEST.json", PRIOR))
    verify(pinned["roster"] == inventory.TABLE_SHA256 and pinned["contract"] == store.contract(), "pilot identity")
    return pinned


def contract():
    store.origin.verified(HERE / "TEACHER_BULK_PROTOCOL.md", PROTOCOL)
    return dict(
        protocol=PROTOCOL,
        roster=inventory.TABLE_SHA256,
        pilot=PRIOR,
        physics=store.native.PHYSICS,
        package=store.PACKAGE,
    )


def scope(site, *, new=False):
    verify(site in SITES, "outside D3 training roster")
    if new:
        verify(site not in store.SITES, "reuse published D2 trajectories")


def station(root, site):
    scope(site)
    return root / OUT / "sites" / site


def arguments(doc, stages):
    p = argparse.ArgumentParser(description=doc)
    for key in ("root", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--site", choices=SITES, required="files" not in stages)
    p.add_argument("--stage", choices=stages, required=True)
    return p


def receipt(folder, stage, site, sources, digest=None):
    r, pin = store.sealed(folder, digest)
    verify(r["stage"] == stage and r["site"] == site and r["contract"] == contract(), "D3 stage identity")
    verify(
        r["physics"] == store.native.PHYSICS
        and r["runtime"]["source_sha256"] == store.PACKAGE
        and r["precision"] == "float64"
        and r["backend"] == "cpu"
        and r["runtime"]["x64"],
        "D3 runtime",
    )
    verify(r["source"] == scripts(sources), "D3 source changed")
    return r, pin


def job(args, sources, work):
    """Each attempt has a separate directory and a success or failure receipt."""
    t = perf_counter(), process_time()
    if args.stage == "files":
        verify(args.site is None, "shared files")
        base = args.root / OUT
    else:
        base = station(args.root, args.site)
    verify(
        args.output.resolve().parent == base.resolve() and args.output.name.startswith(args.stage + "-"), "stage path"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(site=args.site, stage=args.stage)
    proc = None
    try:
        proc, ident = runtime(args)
        r.update(
            identity(args),
            runtime=ident,
            contract=contract(),
            source=scripts(sources),
            env={k: os.getenv(k) for k in compact_run.ENV},
        )
        verify(r["physics"] == store.native.PHYSICS and ident["source_sha256"] == store.PACKAGE, "physical delivery")
        verify(Path(r["module"]).resolve().parents[1] == HERE.resolve().parents[1], "checkout")
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(args.output / "inputs.json", r)
        work(args, r)
        verify(r["source"] == scripts(sources) and r["contract"] == contract(), "inputs changed during execution")
        r.update(**store.elapsed(t), peak_mib=proc.memory_info().peak_wset / 2**20)
        pin = store.seal(args.output, r)
        print("complete", args.site, args.stage, pin, r["cpu_s"], r["wall_s"], r["peak_mib"], flush=True)
        return pin
    except BaseException as error:
        r.update(**store.elapsed(t), error=traceback.format_exc(), reason=str(error), error_type=type(error).__name__)
        if proc is not None:
            r.update(peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "failure.json", r)
        raise


def files(args, record):
    store.files(args, record)
    prior, _ = store.sealed(args.root / D2 / "files01", pilot()["jobs"]["files01"]["report"])
    verify(
        prior["config"]["sha256"] == record["config"]["sha256"]
        and {k: v["sha256"] for k, v in prior["years"].items()} == {k: v["sha256"] for k, v in record["years"].items()},
        "source bytes changed since pilot",
    )


if __name__ == "__main__":
    args = arguments(__doc__, ["files"]).parse_args()
    job(args, SOURCES, files)
