"""Write immutable D9 ZIP shards, verify each uncompressed member over N, support selective recovery."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from time import perf_counter

from . import atlas_plan as plan

BASE = Path("N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-atlas-f5e254c1")
LOCAL = plan.meta.BASE / plan.NAME
TEMP = plan.HERE.parents[1] / "tmp" / plan.NAME / "archive"
CHUNK = 2**20
GIB = 2**30
need = plan.need


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def legal(key):
    p = PurePosixPath(key)
    need(
        p.parts
        and not p.is_absolute()
        and p.as_posix() == key
        and not any(
            k in ("", ".", "..") or k.endswith((".", " ")) or ":" in k or "\\" in k or Path(k).is_reserved()
            for k in p.parts
        ),
        "invalid member",
    )
    if p.parts[0] == "sites":
        need(len(p.parts) >= 2 and p.parts[1] in plan.SITES, "station outside admitted scope")
    need(p.parts[0] != "archive", "avoid recursion")
    return p


def stream(src, dst=None):
    h = hashlib.sha256()
    while buf := src.read(CHUNK):
        h.update(buf)
        if dst:
            dst.write(buf)
    return h.hexdigest()


def reread(file, items):
    with zipfile.ZipFile(file, "r") as z:
        need(z.namelist() == list(items), "archive member set")
        for key, (size, pin) in items.items():
            with z.open(key) as f:
                need(size == z.getinfo(key).file_size and stream(f) == pin, "readback " + key)


def manifest(path):
    r = json.loads(path.read_bytes())
    need(
        r["protocol"] == plan.PROTOCOL and r["physics"] == plan.meta.TREE and path.stem == r["shard"], "catalog version"
    )
    return r


def done(home):
    known = {}
    for path in sorted((home / "archive").glob("*.json")):
        r = manifest(path)
        need(
            digest(BASE / path.name) == digest(path) and (BASE / (path.stem + ".zip")).stat().st_size == r["bytes"],
            "prior shard",
        )
        for key, value in r["items"].items():
            need(key not in known, "duplicate " + key)
            known[key] = value
    return known


def select(home, keys):
    current = {}
    for key in keys:
        p = home / str(legal(key))
        need(p.exists() and p.resolve() == p, "no links or missing sources")
        for f in [p] if p.is_file() else p.rglob("*"):
            need(f.resolve() == f and not f.is_symlink(), "linked member")
            if f.is_dir():
                continue
            k = f.relative_to(home).as_posix()
            legal(k)
            need(f.is_file() and k not in current, "ambiguous member")
            current[k] = f
    return current


def publish(root, label, keys):
    plan.registered()
    begin = perf_counter()
    home = (root / LOCAL).resolve()
    catalog = home / "archive"
    need(re.fullmatch("[a-z0-9-]{2,60}", label) and BASE.parent.is_dir(), "archive identity")
    catalog.mkdir(exist_ok=True)
    BASE.mkdir(exist_ok=True)
    TEMP.mkdir(exist_ok=True, parents=True)
    dest = BASE / (label + ".zip")
    receipt = catalog / (label + ".json")
    need(not dest.exists() and not receipt.exists() and not (BASE / receipt.name).exists(), "occupied archive")
    known = done(home)
    picks = select(home, keys)
    for k in set(known).intersection(picks):
        f = picks.pop(k)
        need(known[k] == [f.stat().st_size, digest(f)], "previous source changed " + k)
    raw = sum(p.stat().st_size for p in picks.values())
    need(
        0 < raw < 6 * GIB
        and shutil.disk_usage(TEMP).free > raw + 18 * GIB
        and shutil.disk_usage(BASE).free > raw + 100 * GIB,
        "shard capacity",
    )
    print(label, "start", len(picks), raw, flush=True)
    items = {}
    with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
        local = Path(tmp) / dest.name
        with zipfile.ZipFile(local, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True) as z:
            for k, p in sorted(picks.items()):
                size = p.stat().st_size
                info = zipfile.ZipInfo.from_file(p, k)
                info.compress_type = (
                    zipfile.ZIP_STORED if k.endswith((".npz", ".gz", ".bundle")) else zipfile.ZIP_DEFLATED
                )
                with z.open(info, "w", force_zip64=size > 2 * GIB) as dst, p.open("rb") as src:
                    items[k] = [size, stream(src, dst)]
                need(items[k] == [p.stat().st_size, digest(p)], "changed source " + k)
        prep = perf_counter()
        with local.open("rb") as src, dest.open("xb") as dst:
            pin = stream(src, dst)
        sent = perf_counter()
        need(dest.stat().st_size == local.stat().st_size and digest(dest) == pin, "archive transport")
        reread(dest, items)
        end = perf_counter()
    r = dict(
        shard=label,
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256=pin,
        entries=len(items),
        raw_bytes=raw,
        bytes=dest.stat().st_size,
        prepare_s=prep - begin,
        copy_s=sent - prep,
        readback_s=end - sent,
        items=items,
    )
    content = (json.dumps(r, ensure_ascii=False, indent=1) + "\n").encode()
    for future in [BASE / receipt.name, receipt]:
        with future.open("xb") as f:
            f.write(content)
        need(future.read_bytes() == content, "receipt readback")
    print(label, len(items), raw, r["bytes"], pin, digest(receipt), end - begin, flush=True)


def recover(receipt, token, keys, output):
    """Read from NAS only, recover under a previously absent path. Never restore over running assets."""
    need(digest(receipt) == token and not output.exists() and not output.is_symlink(), "receipt or destination")
    r = manifest(receipt)
    archive = receipt.with_suffix(".zip")
    need(digest(archive) == r["sha256"] and archive.stat().st_size == r["bytes"], "archive identity")
    prefixes = [str(legal(k)) for k in keys]
    members = {k: v for k, v in r["items"].items() if any(k == p or k.startswith(p + "/") for p in prefixes)}
    need(prefixes and all(any(k == p or k.startswith(p + "/") for k in members) for p in prefixes), "missing selection")
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive, "r") as z:
        for k, (size, pin) in members.items():
            path = output / str(legal(k))
            need(path.resolve().is_relative_to(output.resolve()), "outside restore")
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(k) as src, path.open("xb") as dst:
                need(stream(src, dst) == pin, "payload")
            need(path.stat().st_size == size and digest(path) == pin, "restore")
    print("restored", len(members), sum(v[0] for v in members.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_subparsers(dest="mode", required=True)
    save = entry.add_parser("publish")
    save.add_argument("--root", type=Path, required=True)
    save.add_argument("--label", required=True)
    read = entry.add_parser("restore")
    read.add_argument("--receipt", type=Path, required=True)
    read.add_argument("--pin", required=True)
    read.add_argument("--output", type=Path, required=True)
    for p in (read, save):
        p.add_argument("--prefix", required=True, nargs="+")
    a = parser.parse_args()
    if a.mode == "publish":
        publish(a.root, a.label, a.prefix)
    else:
        recover(a.receipt, a.pin, a.prefix, a.output)
