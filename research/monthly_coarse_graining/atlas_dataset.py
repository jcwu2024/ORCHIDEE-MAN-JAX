"""File-level D9 training input index, with isolated readback of one station from each storage layout.

The TSV is sufficient for atlas_data.read, not for reconstructing the original physical audits,
the initialization network, or an Adam checkpoint. It never reads from development or test sites.
"""

import argparse
import csv
import hashlib
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

from . import atlas_data as data
from . import atlas_fit as fit
from . import atlas_plan as plan
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import sha, verify


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def receipt(path, token):
    r, _ = store.sealed(path, token)
    return r, {path / "run.json": token, path / "complete.json": digest(path / "complete.json")}


def expected(root, site, item):
    """Exact files opened by the two existing atlas_data readers. Keep the source shard format."""
    plan.fit_only([site])
    index = item["index"]
    verify(index == "index-01", "registered D9 index")
    r, pin = data.index(root, site, index, item["pin"])
    verify(r["eligible"] and r["batch"] == item["batch"], "original training arguments")
    _, files = receipt(root / data.OUT / "sites" / site / index, pin)
    provider, pins = r["provider"], r["pins"]
    if provider in (plan.meta.D2, plan.meta.D3):
        folder, _, _, labels = data.legacy_paths(root, site)
        w, source = receipt(folder, pins["inputs"])
        verify(w["site"] == site and provider == folder.relative_to(root / plan.meta.BASE).parts[0], "legacy")
        for end in map(str, store.ENDS):
            source[folder / f"half-{end}.npz"] = w["blocks"][end]["half"]
            source[labels / end / "labels.npz"] = pins["labels"][end]
    else:
        verify(
            provider in {plan.NAME, *plan.meta.SOURCES} and r["cache_dir"] in ("cache-01", "cache-04"),
            "registered provider",
        )
        folder = root / plan.meta.BASE / provider / "sites" / site / r["cache_dir"]
        w, source = receipt(folder, pins["cache"])
        verify(w["site"] == site and w["inputs"] == pins["inputs"], "cache")
        for end in ("1995", "2010"):
            source[folder / f"forcing-{end}.npz"] = w["drivers"][end]
            source[folder / f"base-{end}.npz"] = w["arms"]["base"]["files"][end]
    source[folder / "initial.npz"] = w["initial"]
    verify(not files.keys() & source.keys(), "duplicate dependency")
    return provider, {**files, **source}


def members(root, site, item):
    provider, files = expected(root, site, item)
    rows = []
    for p, token in sorted(files.items()):
        verify(p.is_file() and p.resolve() == p and p.is_relative_to(root / plan.meta.BASE), "regular local source")
        verify(digest(p) == token, "changed training file " + str(p))
        rows.append(
            dict(
                site=site,
                soil=plan.SITES[site],
                provider=provider,
                index=item["pin"],
                tensor=item["batch"],
                path=p.relative_to(root).as_posix(),
                bytes=p.stat().st_size,
                sha256=token,
            )
        )
    return rows


def replay(root, rows, scratch):
    """Use only the identified files, including the two receipt pairs; do not use the source as fallback."""
    site = rows[0]["site"]
    plan.fit_only([site])
    verify(all(r["site"] == site and r["index"] == rows[0]["index"] for r in rows), "mixed replay")
    scratch.mkdir(exist_ok=True, parents=True)
    verify(shutil.disk_usage(scratch).free > sum(r["bytes"] for r in rows) + 18 * 2**30, "replay space")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        temp = Path(tmp).resolve()
        for r in rows:
            src, dst = root / r["path"], temp / r["path"]
            verify(dst.resolve().is_relative_to(temp) and src.resolve().is_relative_to(root), "training path")
            dst.parent.mkdir(exist_ok=True, parents=True)
            with src.open("rb") as original, dst.open("xb") as fresh:
                shutil.copyfileobj(original, fresh)
            verify(digest(dst) == r["sha256"], "copy hash")
        ex = data.read(temp, site, "index-01", rows[0]["index"], training=True)
        verify(data.batch(ex) == rows[0]["tensor"], "restored training input")
        return dict(
            site=site,
            files=len(rows),
            bytes=sum(r["bytes"] for r in rows),
            tensor=rows[0]["tensor"],
            days=len(ex.obs),
            end_clock=int(ex.case.days.end_clock[-1]),
        )


def run(a):
    root = a.root.resolve()
    data.active(root)
    start = perf_counter(), process_time()
    folder = fit.folder(root, a.epoch, a.attempt)
    r, pin = store.sealed(folder, a.pin)
    b = r["binding"]
    verify(
        r["protocol"] == plan.PROTOCOL
        and r["physics"] == plan.meta.TREE
        and r["epoch"] == a.epoch
        and r["source"] == common.scripts(fit.SOURCES)
        and fit.ck.fingerprint(b) == r["signature"]
        and fit.schedule(a.epoch, b["sites"]) == b["order"]
        and r["completed"] == len(b["sites"]),
        "frozen input roster",
    )
    rows, checked = [], {}
    counts, sizes = Counter(), Counter()
    scratch = plan.HERE.parents[1] / "tmp" / plan.NAME / "dataset"
    for site, item in sorted(b["sites"].items()):
        group = members(root, site, item)
        provider = group[0]["provider"]
        if provider not in checked:
            checked[provider] = replay(root, group, scratch)
            print(provider, checked[provider], flush=True)
        counts[provider] += 1
        sizes[provider] += sum(x["bytes"] for x in group)
        rows.extend(group)
    verify(len({x["path"] for x in rows}) == len(rows), "unique file inventory")
    dest = root / data.OUT / "dataset" / f"epoch-{a.epoch:03}-{a.version:02}"
    dest.mkdir(exist_ok=False, parents=True)
    path = dest / "members.tsv"
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    report = dict(
        epoch=a.epoch,
        fit=pin,
        table=digest(path),
        protocol=plan.PROTOCOL,
        split=plan.SPLIT_SHA,
        physics=plan.meta.TREE,
        source=sha(Path(__file__).read_bytes()),
        files=len(rows),
        bytes=sum(sizes.values()),
        samples=sum(counts.values()),
        by_provider=counts,
        provider_bytes=sizes,
        isolated=checked,
        **store.elapsed(start),
    )
    print(dest, store.seal(dest, report), report["samples"], report["files"], report["bytes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--version", type=int, default=1)
    run(p.parse_args())
