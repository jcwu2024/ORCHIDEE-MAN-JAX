"""D5 sequential, write-once bundle with per-member validation."""

import argparse
import hashlib
import json
import os
import re
from contextlib import nullcontext
from pathlib import Path

from . import multisoil_archive as archive
from .multisoil_archive import require

VERSION = "multisoil-631620da-sequential-v1"
PAYLOAD = "payload.bin"


def members(entries):
    for key, entry in sorted(entries.items()):
        for name, item in sorted(entry["files"].items()):
            yield key, name, item


def validate(entries):
    """Validate all index paths and lengths before creating any output."""
    archive.select(entries, (), ())
    for key, entry in entries.items():
        files, dirs = entry["files"], entry["dirs"]
        require(isinstance(files, dict) and isinstance(dirs, list), key)
        require({"complete.json", "run.json"} <= files.keys() and "failure.json" not in files, key)
        require(dirs == sorted(set(dirs)), key)
        names = set()
        for name in [*dirs, *files]:
            for part in name.split("/"):
                archive.component(part)
            require(name.lower() not in names, name)
            names.add(name.lower())
            parent, _, _ = name.rpartition("/")
            require(not parent or parent in dirs, name)
        for item in files.values():
            require(type(item["size"]) is int and item["size"] >= 0, key)
            require(re.fullmatch("[a-f0-9]{64}", item["sha256"]), key)


def inspect(batch, pin):
    batch = archive.checked(batch)
    files, dirs = archive.tree(batch)
    require(not dirs and files.keys() == {"complete.json", "index.json", PAYLOAD}, batch)
    require(files["complete.json"] <= 4096 and files["index.json"] <= archive.CHUNK * 128, batch)
    require(archive.read(batch / "complete.json") == {"index": pin}, "incomplete batch")
    require(archive.stream_file(batch / "index.json")[1] == pin, "index digest")
    index = archive.read(batch / "index.json")
    require(index["format"] == VERSION, "bundle format")
    entries = index["entries"]
    validate(entries)
    require(files[PAYLOAD] == sum(item["size"] for _, _, item in members(entries)), "payload length")
    return entries


def readback(batch, entries, chosen, output=None):
    """Sequential full readback or direct seeks to selected members."""
    with (batch / PAYLOAD).open("rb") as stream:
        for key, name, item in members(entries):
            remaining = item["size"]
            if key not in chosen:
                stream.seek(remaining, os.SEEK_CUR)
                continue
            target = output / "sites" / key / name if output else None
            digest = hashlib.sha256()
            with target.open("xb") if target else nullcontext() as dest:
                while remaining:
                    block = stream.read(min(remaining, archive.CHUNK))
                    require(block, f"truncated: {key}/{name}")
                    remaining -= len(block)
                    digest.update(block)
                    if dest:
                        require(dest.write(block) == len(block), target)
                require(digest.hexdigest() == item["sha256"], f"corrupt: {key}/{name}")
                if dest:
                    dest.flush()
                    os.fsync(dest.fileno())
        require(not stream.read(1), "trailing payload")


def prepare(batch, source, entries, version, reserve):
    require(not source.is_relative_to(batch) and not batch.is_relative_to(source), "overlap")
    files, dirs = archive.layout(entries)
    index = dict(format=version, entries=entries)
    manifest_size = len(json.dumps(index, sort_keys=True, indent=2)) + 1
    require(manifest_size <= 128 * archive.CHUNK, "split oversized index")
    nodes = 4 if version == VERSION else len(files) + len(dirs) + 3
    archive.space(batch, sum(files.values()) + 4096 * nodes + manifest_size, reserve)
    batch.mkdir(parents=True, exist_ok=False)
    archive.write(batch / "index.json", index)
    pin = archive.stream_file(batch / "index.json")[1]
    require(archive.read(batch / "index.json") == index, "index readback")
    return pin


def pack(source, batch, sites, stages, reserve):
    source, batch = archive.checked(source), archive.checked(batch)
    keys = {f"{s}/{t}": None for s in sites for t in stages}
    entries = {key: archive.scan(source, key) for key in archive.select(keys, sites, stages)}
    validate(entries)
    pin = prepare(batch, source, entries, VERSION, reserve)
    with (batch / PAYLOAD).open("xb") as stream:
        for key, name, item in members(entries):
            actual = archive.stream_file(source / key / name, stream)
            require(actual == (item["size"], item["sha256"]), f"source changed: {key}/{name}")
        stream.flush()
        os.fsync(stream.fileno())
    readback(batch, entries, entries)
    archive.write(batch / "complete.json", {"index": pin})
    require(inspect(batch, pin) == entries, "readback")
    return pin, entries


def restore(batch, entries, chosen, output, reserve):
    output = archive.checked(output)
    pin = prepare(output, batch, chosen, archive.VERSION, reserve)
    _, folders = archive.layout(chosen)
    for folder in sorted(folders):
        (output / folder).mkdir()
    readback(batch, entries, chosen, output)
    archive.check_tree(output, chosen, partial=True)
    for key, entry in chosen.items():
        require(archive.scan(output / "sites", key) == entry, key)
    require(archive.stream_file(output / "index.json")[1] == pin, "output index")
    archive.write(output / "complete.json", {"index": pin})
    archive.check_tree(output, chosen)
    require(archive.read(output / "complete.json") == {"index": pin}, "output seal")
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("pack", "restore", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("--batch", type=Path, required=True)
        for name in ("site", "stage"):
            sub.add_argument("--" + name, action="append", required=mode == "pack", default=[])
        if mode == "pack":
            sub.add_argument("--sites-root", type=Path, required=True)
        else:
            sub.add_argument("--pin", required=True)
        if mode == "restore":
            sub.add_argument("--output", type=Path, required=True)
        if mode != "verify":
            sub.add_argument("--reserve-gib", type=float, default=20)
    args = parser.parse_args()
    batch = archive.checked(args.batch)
    if args.mode == "pack":
        pin, chosen = pack(args.sites_root, batch, args.site, args.stage, args.reserve_gib)
    else:
        entries = inspect(batch, args.pin)
        chosen = archive.select(entries, args.site, args.stage)
        if args.mode == "restore":
            pin = restore(batch, entries, chosen, args.output, args.reserve_gib)
        else:
            readback(batch, entries, chosen)
            pin = args.pin
    files, dirs = archive.layout(chosen)
    print(
        json.dumps(
            dict(
                pin=pin,
                stages=list(chosen),
                files=len(files),
                directories=len(dirs),
                bytes=sum(files.values()),
                stage_bytes={k: sum(f["size"] for f in v["files"].values()) for k, v in chosen.items()},
            )
        )
    )


if __name__ == "__main__":
    main()
