"""D7 outputs only. Historical providers retain their original campaign identity."""

import argparse
import hashlib
import re
import subprocess
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import expand_plan
from . import joint_plan as plan
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write

OUT = common.roster.BASE / plan.NAME
SOURCES = (*cache.SOURCES, "expand_plan", "joint_plan", "joint_common")
D5 = "multisoil_631620da"
D6 = expand_plan.NAME
D7 = plan.NAME
SITES = plan.OLD + plan.EXTRA + plan.UNSEEN
DAYS = 18250


def provider(site):
    verify(site in SITES, "outside D7 nominal panel")
    if site in plan.PILOT:
        return D5
    if site in plan.PREVIOUS or site == plan.HARD:
        return D6
    return D7


def group(site):
    provider(site)
    return "old" if site in plan.OLD else "extra" if site in plan.EXTRA else "unseen"


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    for key in ("root", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--attempt", type=int, choices=range(1, 10), default=1)
    return p


def now():
    return datetime.now().astimezone().isoformat()


def job(args, stage, folder, sources, run):
    plan.registered()
    verify(folder.resolve().is_relative_to((args.root / OUT).resolve()), "wrong study directory")
    args.output = folder
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter(), process_time()
    record = dict(stage=stage, protocol=plan.PROTOCOL, started=now(), attempt=args.attempt)
    proc = None
    try:
        proc, ident = common.runtime(args)
        record.update(common.identity(args), runtime=ident, source=common.scripts(sources))
        verify(record["physics"] == common.native.PHYSICS and ident["source_sha256"] == store.PACKAGE, "physics")
        verify(Path(record["module"]).resolve().parents[1] == plan.HERE.parents[1], "wrong checkout")
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(folder / "inputs.json", record)
        run(args, record)
        verify(record["source"] == common.scripts(sources), "changed study code")
        plan.registered()
        record.update(**store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20, finished=now())
        digest = store.seal(folder, record)
        print("sealed", folder.name, digest, record["wall_s"], flush=True)
        return digest
    except BaseException as error:
        record.update(**store.elapsed(start), error=traceback.format_exc(), reason=str(error), finished=now())
        if proc is not None:
            record["peak_mib"] = proc.memory_info().peak_wset / 2**20
        write(folder / "failure.json", record)
        raise


def receipt(path, stage, pin=None):
    row, actual = store.sealed(path, pin)
    verify(
        row["protocol"] == plan.PROTOCOL
        and row["stage"] == stage
        and row["physics"] == common.native.PHYSICS
        and row["runtime"]["source_sha256"] == store.PACKAGE
        and row["precision"] == "float64"
        and row["backend"] == "cpu",
        "D7 receipt",
    )
    return row, actual


def fingerprint(batch):
    """Check the exact tree, dtypes, shapes and bytes of the actual network arguments."""
    import jax

    leaves, tree = jax.tree.flatten(batch)
    h = hashlib.sha256(str(tree).encode())
    for x in leaves:
        a = np.asarray(x)
        verify(a.dtype.kind in "biuf" and np.isfinite(a).all(), "invalid argument")
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


def use(root, site, attempt=1, pin=None):
    home = provider(site)
    path = root / OUT / "use" / f"{site}-{attempt:02}"
    row, digest = receipt(path, "nominal", pin)
    verify(
        row["site"] == site
        and row["provider"] == home
        and row["group"] == group(site)
        and row["attempt"] == attempt
        and re.fullmatch(r"cache-0[1-9]", row["stages"]["cache"]),
        "D7 station link",
    )
    return row, digest


def example(root, site, row):
    """Read only the pinned nominal array shards. Never switch campaign globals in a learner."""
    from . import multisoil_net

    verify(row["site"] == site and provider(site) == row["provider"], "station provider")
    path = root / common.roster.BASE / row["provider"] / "sites" / site / row["stages"]["cache"]
    r, _ = store.sealed(path, row["pins"]["cache"])
    start = cache.pkg.rebuild(cache.pkg.read_npz(path / "initial.npz", r["initial"]))
    verify(
        r["site"] == site
        and r["stage"] == "cache"
        and r["njsc"] == row["njsc"]
        and r["runtime"] == row["runtime"]
        and r["inputs"] == row["pins"]["input"]
        and r["labels"] == row["pins"]["labels"]
        and r["control"] == row["pins"]["control"]
        and r["arms"]["base"]["link"]["params"] == r["paper"]["parameter_readback"] == row["params"],
        "unmatched nominal shard",
    )
    fields, targets = [], []
    for end in ("1995", "2010"):
        data = cache.read_fields(path / f"forcing-{end}.npz", r["drivers"][end], r["format"])
        fields.append(cache.split(data, "half"))
        token = r["arms"]["base"]["files"][end]
        targets.append(cache.read_fields(path / f"base-{end}.npz", token, r["format"]))
    days = cache.source.check_weather(cache.source.join(fields), r["years"], start)
    ex = cache.example(start, days, cache.join(targets), np.asarray(row["params"]))
    verify(fingerprint(multisoil_net.item(ex, "joint")) == row["batch"], "joint argument mismatch")
    return ex
