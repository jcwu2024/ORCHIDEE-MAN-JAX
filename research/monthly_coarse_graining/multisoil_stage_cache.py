"""Copy only the requested window and parameter arms from a sealed D5 training cache.

The metadata subdirectory retains the source receipt; the view itself is never
a complete cache or an archive. Reads require an explicit view digest.
"""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

from . import multisoil_archive as tree
from . import multisoil_bundle as bundle
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_dossier as ds
from . import multisoil_labels as labels
from .delivery_capture import verify

META = {"run.json", "complete.json"}


def selection(arms, last):
    verify(arms and len(arms) == len(set(arms)) and set(arms) <= set(labels.ARMS), "parameter arms")
    return (
        META
        | {"initial.npz"}
        | {f"{prefix}-{end}.npz" for _, end in cache.periods(last) for prefix in ("forcing", *arms)}
    )


def copy_view(batch, entries, key, names, output, reserve):
    """Seek past unrelated data. Copy only checked regular members of one cache."""
    output = tree.checked(output)
    batch = tree.checked(batch)
    verify(not output.is_relative_to(batch) and not batch.is_relative_to(output), "overlap")
    files = entries[key]["files"]
    verify(names <= files.keys(), "cache subset missing")
    size = sum(files[n]["size"] for n in names)
    tree.space(output, size + 4096 * (len(names) + 3), reserve)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metadata").mkdir()
    done = set()
    offset = 0
    with (batch / bundle.PAYLOAD).open("rb") as src:
        for owner, name, item in bundle.members(entries):
            pos, offset = offset, offset + item["size"]
            if owner != key or name not in names:
                continue
            tree.component(name)
            src.seek(pos)
            target = (output / "metadata" if name in META else output) / name
            h = hashlib.sha256()
            with target.open("xb") as dest:
                while src.tell() < offset:
                    data = src.read(min(tree.CHUNK, offset - src.tell()))
                    verify(data and dest.write(data) == len(data), name)
                    h.update(data)
            verify(h.hexdigest() == item["sha256"] == tree.stream_file(target)[1], name)
            done.add(name)
    verify(done == names, "partial copy")
    return size


def stage(batch, index, site, receipt, arms, last, output, reserve):
    common.scope(site)
    names = selection(arms, last)
    entries = bundle.inspect(batch, index)
    if common.CAMPAIGN:
        candidates = [
            f"{site}/cache-{i:02}" for i in range(1, 5)
            if entries.get(f"{site}/cache-{i:02}", {}).get("files", {}).get("run.json", {}).get("sha256") == receipt
        ]
        verify(len(candidates) == 1, "one matching D6 training cache required")
        key = candidates[0]
    else:
        key = site + "/" + ds.stages(site)["cache"]
    verify(key in entries and entries[key]["files"]["run.json"]["sha256"] == receipt, "cache receipt")
    size = copy_view(batch, entries, key, names, output, reserve)
    record, _ = common.verified(output / "metadata", site, "cache", receipt)
    verify(record["format"] == cache.codec.FORMAT and set(arms) <= record["arms"].keys(), "stored arms")
    info = dict(index=index, site=site, receipt=receipt, arms=arms, last=last, bytes=size, files=len(names))
    tree.write(output / "view.json", info)
    return tree.stream_file(output / "view.json")[1], info


def load(folder, site, arm, last, pin):
    common.scope(site)
    path = tree.checked(folder / "view.json")
    verify(tree.stream_file(path)[1] == pin, "changed training view")
    view = tree.read(path)
    verify(view["site"] == site and last == view["last"] and arm in view["arms"], "wrong training view")
    for name in selection([arm], last):
        tree.checked((folder / "metadata" if name in META else folder) / name)
    report, _ = common.verified(folder / "metadata", site, "cache", view["receipt"])
    return cache.read_data(folder, site, report, arm, last=last)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", required=True, type=Path)
    p.add_argument("--index", required=True)
    p.add_argument("--site", required=True, choices=common.expand_plan.SITES if common.CAMPAIGN else ds.SITES)
    p.add_argument("--receipt", required=True)
    p.add_argument("--arms", required=True, nargs="+", choices=list(labels.ARMS))
    p.add_argument("--last", required=True, type=int, choices=[1995, 2010])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reserve", type=float, default=60, help="GiB of storage left free")
    a = p.parse_args()
    t = perf_counter()
    digest, info = stage(**vars(a))
    print(a.site, info["bytes"], digest, perf_counter() - t)


if __name__ == "__main__":
    main()
