"""Archive D11 exact inputs or a signed evidence collection, with independent NAS readback."""

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

from . import canopy_data as data
from . import canopy_run as launch
from . import forge_pool as pool
from .delivery_capture import verify

BUNDLE = "0333f74001102c35b94dd98982a3c47f07fa859cb6abb7bbe4778bd8573ffe90"
PREPARATION = "8d94f3389a40c407bf6d08444c9e04bde001565a"
REVISION = "29820e2319362a2ade24f3135ec59ca387b7c654"


def sources(root, home):
    d = home / "transfer"
    index = json.loads(data.checked(d / "data/shards.json", launch.SHARDS).read_bytes())
    verify({k: v["sites"] for k, v in index["shards"].items()} == data.schedule(), "not D11")
    for key, v in index["shards"].items():
        name = "data/" + key + ".zip"
        path = d / name
        verify(path.stat().st_size == v["size"], "truncated shard")
        yield name, path, v["sha256"]
    with zipfile.ZipFile(d / "data/train-001.zip") as z:
        extra = json.loads(z.read("origins.json"))[data.LOOSE]["loose"]
    for year, pin in extra.items():
        raw = f"base-{year}.npz"
        yield "data/" + data.LOOSE + "-" + raw, root / data.ATLAS / "sites" / data.LOOSE / "cache-01" / raw, pin
    yield "data/shards.json", d / "data/shards.json", launch.SHARDS
    yield "tool/shards.json", d / "data/shards.json", launch.SHARDS
    yield "tool/controls.tar", d / "controls.tar", launch.CONTROLS
    yield "tool/d11.bundle", d / "d11.bundle", BUNDLE


def copy(path, dest, pin):
    verify(path.is_file() and not path.is_symlink() and dest.resolve() == dest, "unsafe archive path")
    if not dest.exists():
        temp = dest.with_suffix(f".{time.time_ns()}.upload")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, temp.open("xb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024 * 4)
        verify(not dest.exists(), "concurrent write")
        temp.rename(dest)
    data.checked(dest, pin)
    verify(path.stat().st_size == dest.stat().st_size, "size mismatch")
    return dict(sha256=pin, bytes=dest.stat().st_size)


def write_set(dst, entries, group):
    records = {}
    start = time.monotonic()
    total = sum(p.stat().st_size for _, p, _ in entries)
    dst.mkdir(parents=True, exist_ok=True)
    verify(shutil.disk_usage(dst).free > total + 2**30, "NAS headroom")
    for name, path, pin in entries:
        verify(
            name not in records
            and name != group + ".json"
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            "duplicate or unsafe name",
        )
        records[name] = copy(path, dst / name, pin)
        print(group, len(records), name, records[name]["bytes"], round(time.monotonic() - start, 2), flush=True)
    inventory = dst / (group + ".json")
    encoded = data.encoded(
        dict(
            campaign=data.TAG,
            execution=PREPARATION if group == "transport" else REVISION,
            group=group,
            files=records,
            bytes=total,
            entries=len(records),
        )
    )
    if inventory.exists():
        verify(inventory.read_bytes() == encoded, "inventory collision")
    else:
        with inventory.open("xb") as f:
            f.write(encoded)
        verify(inventory.read_bytes() == encoded, "readback")
    print("verified", group, len(records), total, pool.digest(inventory), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--group", choices=("transport", "preflight", "epoch"), required=True)
    a = p.parse_args()
    home = a.project / data.meta.BASE / "canopy_7fac24de"
    verify(a.archive.name == data.TAG and a.archive.is_absolute() and home.is_dir(), "named D11 paths")
    if a.group == "transport":
        entries = list(sources(a.project, home))
    else:
        # Independent immutable receipts. Never crawl another campaign or cache.
        base = home / "archive" / a.group
        files = [f for f in sorted(base.iterdir()) if f.is_file()]
        verify(not any(f.suffix in (".partial", ".upload") for f in files), "unfinished transfer")
        payload = base / (a.group + ".tar")
        receipt = json.loads((base / (a.group + ".members.json")).read_bytes())
        verify(receipt["group"] == a.group and receipt["sha256"] == pool.digest(payload), "package identity")
        entries = [(f.name, f, pool.digest(f)) for f in files]
    write_set(a.archive.resolve() / a.group, entries, a.group)


if __name__ == "__main__":
    main()
