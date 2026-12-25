"""Write-once D6 bundles and independent N-drive recovery of both study windows."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import expand_plan as plan
from . import multisoil_archive as tree
from . import multisoil_bundle as bundle
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_stage_cache as view
from . import teacher50_store as store
from .delivery_capture import sha, verify

NEW = "hybrid-expand-837c9fb5"
SOURCES = (
    "expand_store",
    "expand_plan",
    "multisoil_archive",
    "multisoil_bundle",
    "multisoil_stage_cache",
    "multisoil_cache",
    "multisoil_filters",
    "multisoil_common",
)


def targets(args, root):
    site = args.site
    verify(common.CAMPAIGN == plan.NAME and common.scope(site) == plan.SITES[site], "D6 only")
    names = args.stage
    verify(len(names) == len(set(names)), "duplicate stage")
    tags = {n.rsplit("-", 1)[0]: n for n in names}
    verify(
        len(tags) == len(names) and all(v in [k + f"-{i:02}" for i in range(1, 5)] for k, v in tags.items()),
        "one numbered attempt per stage",
    )
    allowed = (
        {"input", "physical", "labels", "control", "cache", "ledger"},
        {"native", "pairs"},
        {"native"},
        {"input", "cold"},
    )
    verify(set(tags) in allowed, "only station evidence or references")
    result, pins = {}, {}
    for stage, tag in tags.items():
        r, digest = common.verified(root / "sites" / site / tag, site, stage)
        result[stage], pins[stage] = r, digest
    if "ledger" in tags:
        report = result["ledger"]
        verify(all(report["inputs" if k == "input" else k] == pins[k] for k in tags if k != "ledger"), "ledger chain")
        verify(result["cache"]["format"] == cache.codec.FORMAT, "compact cache required")
    if "native" in tags:
        verify(result["native"]["last_clock"] == 876000, "incomplete reference")
        if "pairs" in tags:
            verify(result["pairs"]["native"] == pins["native"] and result["pairs"]["full"], "native pair")
    if "cold" in tags:
        from . import expand_cold

        row = result["cold"]
        verify(
            site == expand_cold.SITE
            and row["diagnostic_only"]
            and not row["training_usable"]
            and row["inputs"] == pins["input"]
            and set(row["files"]) == {"failure.json", "inputs.json", "1961.npz", "day1.npz", "step1.npz"}
            and row["failure"] == row["files"]["failure.json"] == expand_cold.FAILURE,
            "rejected warm column evidence",
        )
        for f, token in row["files"].items():
            verify(sha((root / "sites" / site / tags["cold"] / "rejected" / f).read_bytes()) == token, "rejected file")
    return tags, pins, result


def verify_view(batch, pin, live, cache_id, info, last, tmp):
    site = info["site"]
    arms = list(info["arms"])
    size = (last - 1960) * 365
    target = tmp / str(last)
    t = perf_counter()
    digest, record = view.stage(batch, pin, site, cache_id, arms, last, target, 80)
    stage_s = perf_counter() - t
    files = {f.name for f in target.rglob("*") if f.is_file()}
    verify(files == view.selection(arms, last) | {"view.json"}, "unexpected recovered file")
    if last == 1995:
        verify(not any(k.endswith("-2010.npz") for k in files), "suffix in prefix view")
    checks = {}
    for arm in arms:
        t = perf_counter()
        retrieved, drivers = view.load(target, site, arm, last, digest)
        read_s = perf_counter() - t
        expected, raw = cache.load(live, site, arm, last=last, pin=cache_id)
        store.equal(drivers, raw)
        np.testing.assert_array_equal(retrieved.obs, expected.obs, strict=True)
        verify(len(retrieved.obs) == size and int(retrieved.case.days.end_clock[-1]) == size * 48, "view clock")
        check = cache.compare_batch(retrieved, expected)
        saved = info["arms"][arm]["checks"][str(last)]
        verify(all(check[k] == saved[k] for k in ("conditional", "joint")), "training shapes")
        checks[arm] = dict(read_s=read_s, days=size, **check)
        del retrieved, expected, drivers, raw
    return dict(**record, digest=digest, stage_s=stage_s, checked=checks)


def worker(args):
    clocks = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    archive = tree.checked(args.archive)
    verify(archive.name == NEW, "D6 archive name")
    root = tree.checked(args.root / common.OUT)
    tags, pins, reports = targets(args, root)
    area = "evidence" if "cold" in tags else ("data" if "cache" in tags else "reference")
    name = f"{area}-{args.site}-{args.batch:02}"
    receipt = root / "storage" / (name + ".json")
    batch = tree.checked(archive / name)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    verify(not receipt.exists(), "already checked")
    available = shutil.disk_usage(root).free
    verify(available > 84 * 2**30, "E space")
    start = perf_counter()
    if args.pin:
        pin = args.pin
        entries = bundle.inspect(batch, pin)
    else:
        verify(not batch.exists(), "new N bundle required")
        pin, entries = bundle.pack(root / "sites", batch, [args.site], args.stage, 60)
    duration = perf_counter() - start
    verify(set(entries) == {args.site + "/" + tag for tag in args.stage}, "unexpected entries")
    for key in entries:
        what = key.split("/")[1].rsplit("-", 1)[0]
        verify(entries[key]["files"]["run.json"]["sha256"] == pins[what], "packed stage digest")
    start = perf_counter()
    checked = bundle.inspect(batch, pin)
    verify(entries == checked, "index changed")
    bundle.readback(batch, checked, checked)
    readback = perf_counter() - start
    sizes = {key: sum(x["size"] for x in v["files"].values()) for key, v in entries.items()}
    stats = dict(
        index=pin,
        batch=name,
        site=args.site,
        plan=plan.PROTOCOL,
        archived=tags,
        pins=pins,
        files=sum(len(v["files"]) for v in entries.values()),
        stage_bytes=sizes,
        bytes=sum(sizes.values()),
        disk_files=len(list(batch.iterdir())),
        disk_bytes=sum(p.stat().st_size for p in batch.iterdir()),
        free_e_before=available,
        free_n_after=shutil.disk_usage(archive).free,
        pack_s=duration,
        second_read_s=readback,
        pack_this_call=args.pin is None,
        cpu=args.cpu,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source=common.scripts(SOURCES),
    )
    if "cache" in tags:
        scratch = tree.checked(args.root / "tmp" / plan.NAME)
        scratch.mkdir(exist_ok=True, parents=True)
        live = root / "sites" / args.site / tags["cache"]
        stats["windows"] = {}
        for end in (1995, 2010):
            with tempfile.TemporaryDirectory(prefix="restore-", dir=scratch) as directory:
                stats["windows"][str(end)] = verify_view(
                    batch, pin, live, pins["cache"], reports["cache"], end, Path(directory)
                )
    stats.update(
        **store.elapsed(clocks),
        free_e_after=shutil.disk_usage(root).free,
        peak_MiB=proc.memory_info().peak_wset / 2**20,
    )
    tree.write(receipt, stats)
    verify(json.loads(receipt.read_bytes()) == stats, "receipt")
    print(name, pin, sha(receipt.read_bytes()), stats["bytes"], stats["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--site", required=True, choices=plan.SITES)
    p.add_argument("--batch", type=int, default=1, choices=range(1, 10))
    p.add_argument("--stage", required=True, nargs="+")
    p.add_argument("--pin", help="repeat recovery of the named batch with an independently recorded pin")
    worker(p.parse_args())
