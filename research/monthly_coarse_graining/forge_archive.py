"""D10 local/N archive. Never modify D9, follow symlinks or overwrite an earlier shard."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

from . import forge_pool as spec
from .atlas_archive import GIB, digest, legal, reread, select, stream
from .delivery_capture import verify

NAS = Path("N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-forge-6cba639e")
TEMP = spec.HERE.parents[1] / "tmp" / spec.NAME / "archive"


def manifest(path, token):
    verify(digest(path) == token, "manifest pin")
    r = json.loads(path.read_bytes())
    verify(
        r["protocol"] == spec.PROTOCOL
        and r["history"] == spec.HISTORY
        and path.stem == r["shard"]
        and len(r["items"]) == r["entries"]
        and sum(v[0] for v in r["items"].values()) == r["raw_bytes"],
        "archive identity",
    )
    for k in r["items"]:
        legal(k)
    return r


def catalog(base, *, verify_all=False):
    seen, shards = {}, {}
    for file in sorted((base / "archive").glob("*.json")):
        token = digest(file)
        r = manifest(file, token)
        target = NAS / (file.stem + ".zip")
        verify(digest(NAS / file.name) == token and target.stat().st_size == r["bytes"], "archive mismatch")
        if verify_all:
            verify(digest(target) == r["sha256"], "transport mismatch")
        verify(not seen.keys() & r["items"].keys(), "repeated archive member")
        seen.update(r["items"])
        shards[file.stem] = dict(pin=token, **{k: v for k, v in r.items() if k != "items"})
    return seen, shards


def publish(root, label, keys):
    verify(re.fullmatch("[a-z0-9-]{2,60}", label) and NAS.parent.is_dir(), "archive destination")
    home = (root / spec.OUT).resolve()
    (home / "archive").mkdir(exist_ok=True)
    NAS.mkdir(exist_ok=True)
    TEMP.mkdir(exist_ok=True, parents=True)
    receipt = home / "archive" / (label + ".json")
    dest = NAS / (label + ".zip")
    verify(not dest.exists() and not receipt.exists() and not (NAS / receipt.name).exists(), "occupied shard")
    before = perf_counter()
    picks = select(home, keys)
    known, _ = catalog(home)
    for k in set(known) & set(picks):
        value = picks.pop(k)
        verify(known[k] == [value.stat().st_size, digest(value)], "member changed")
    size = sum(x.stat().st_size for x in picks.values())
    verify(
        0 < size < 6 * GIB
        and shutil.disk_usage(TEMP).free > size + 18 * GIB
        and shutil.disk_usage(NAS).free > size + 100 * GIB,
        "capacity",
    )
    print(label, len(picks), size, "preparing", flush=True)
    members = {}
    with tempfile.TemporaryDirectory(dir=TEMP) as staging:
        local = Path(staging) / dest.name
        with zipfile.ZipFile(local, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for k, path in sorted(picks.items()):
                total = path.stat().st_size
                with z.open(k, "w", force_zip64=total > 2 * GIB) as dst, path.open("rb") as src:
                    members[k] = [total, stream(src, dst)]
                verify(members[k] == [path.stat().st_size, digest(path)], "source changed")
        ready = perf_counter()
        with local.open("rb") as src, dest.open("xb") as dst:
            pin = stream(src, dst)
        sent = perf_counter()
        verify(local.stat().st_size == dest.stat().st_size and digest(dest) == pin, "transmission")
        reread(dest, members)
    item = dict(
        protocol=spec.PROTOCOL,
        history=spec.HISTORY,
        shard=label,
        sha256=pin,
        entries=len(members),
        raw_bytes=size,
        bytes=dest.stat().st_size,
        items=members,
        prepare_s=ready - before,
        copy_s=sent - ready,
        readback_s=perf_counter() - sent,
        source=spec.source("forge_archive", "atlas_archive"),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    raw = (json.dumps(item, ensure_ascii=False, indent=1) + "\n").encode()
    for path in (NAS / receipt.name, receipt):
        with path.open("xb") as f:
            f.write(raw)
        verify(path.read_bytes() == raw, "receipt changed")
    print("verified", label, digest(receipt), size, item["bytes"], flush=True)


def recover(receipt, token, target, prefixes):
    verify(not target.exists() and not target.is_symlink() and prefixes, "restore to new location only")
    item = manifest(receipt, token)
    source = receipt.with_suffix(".zip")
    verify(digest(source) == item["sha256"] and source.stat().st_size == item["bytes"], "source file")
    wanted = set()
    for prefix in prefixes:
        legal(prefix)
        subset = {k for k in item["items"] if k == prefix or k.startswith(prefix + "/")}
        verify(subset, "missing selection")
        wanted.update(subset)
    target.mkdir(parents=True)
    with zipfile.ZipFile(source) as archive:
        verify(archive.namelist() == list(item["items"]), "member names")
        for k in sorted(wanted):
            size, expected = item["items"][k]
            path = target / str(legal(k))
            verify(path.resolve().is_relative_to(target.resolve()), "restore path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(k) as src, path.open("xb") as dest:
                verify(stream(src, dest) == expected, "restore payload")
            verify(path.stat().st_size == size and digest(path) == expected, "restore readback")
    print("restored", len(wanted), sum(item["items"][k][0] for k in wanted), flush=True)


def close(root):
    base = (root / spec.OUT).resolve()
    seen, shards = catalog(base, verify_all=True)
    files = select(base, [p.name for p in base.iterdir() if p.name != "archive"])
    verify(files.keys() == seen.keys(), "archive coverage")
    for name, path in files.items():
        verify([path.stat().st_size, digest(path)] == seen[name], "archive input drift " + name)
    print(json.dumps(shards, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    for key in ("prefix", "publish", "close"):
        section = cmd.add_parser(key)
        section.add_argument("--root", type=Path, required=True)
        if key == "publish":
            section.add_argument("--label", required=True)
            section.add_argument("--keys", nargs="+", required=True)
    restore = cmd.add_parser("restore")
    restore.add_argument("--receipt", type=Path, required=True)
    restore.add_argument("--pin", required=True)
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--keys", nargs="+", required=True)
    a = parser.parse_args()
    if a.mode == "publish":
        publish(a.root, a.label, a.keys)
    elif a.mode == "prefix":
        data, _ = spec.catalog(a.root)
        for i in range(3):
            sites = sorted(spec.pool())[i * 121 : (i + 1) * 121]
            label = f"prefix-{i + 1}"
            files = [f"prefix/{s}.npz" for s in sites]
            verify(
                all(
                    digest(a.root / spec.OUT / k) == data["rows"][s]["prefix"]
                    for k, s in zip(files, sites, strict=True)
                ),
                "prefix input",
            )
            if not (a.root / spec.OUT / "archive" / (label + ".json")).exists():
                publish(a.root, label, files)
            archived, _ = catalog(a.root / spec.OUT)
            verify(
                all(archived[k][1] == data["rows"][s]["prefix"] for k, s in zip(files, sites, strict=True)),
                "prefix archive",
            )
    elif a.mode == "restore":
        recover(a.receipt, a.pin, a.output, a.keys)
    else:
        close(a.root)
