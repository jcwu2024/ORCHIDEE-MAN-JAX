"""D5 write-once, byte-for-byte stage archive and selective restore."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
from pathlib import Path

SITE = r"[0-9]{3}\.0-[0-9]{3}\.0"
STAGE = r"[a-z][a-z0-9_-]*-[0-9]+"
CHUNK = 1024 * 1024
VERSION = "multisoil-631620da-v1"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key {key}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write(path, data):
    with path.open("xb") as stream:
        stream.write(json.dumps(data, sort_keys=True, indent=2).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def direct(path):
    meta = path.lstat()
    require(
        not stat.S_ISLNK(meta.st_mode)
        and not getattr(meta, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
        f"link: {path}",
    )
    require(
        stat.S_ISDIR(meta.st_mode) or (stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1),
        f"special file or hard link: {path}",
    )
    return meta


def checked(path):
    path = Path(path).absolute()
    for part in (*reversed(path.parents), path):
        require(part.name.casefold() != "hybrid-storage-20261224", "historical archive excluded")
        try:
            direct(part)
        except FileNotFoundError:
            break
    return path


def component(name):
    require(
        re.fullmatch(r"[a-zA-Z0-9_.+-]+", name)
        and not name.endswith(".")
        and name.split(".")[0].upper() not in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
        and not re.fullmatch(r"(COM|LPT)[0-9]", name.split(".")[0].upper()),
        f"unsafe name {name}",
    )


def tree(root):
    """Inventory all files and empty directories. Reject aliases before descent."""
    files, dirs = {}, []
    if root.exists():
        require(root.is_dir(), root)
        names = set()
        for child in sorted(root.iterdir()):
            component(child.name)
            require(child.name.lower() not in names, child)
            names.add(child.name.lower())
            meta = direct(child)
            if stat.S_ISDIR(meta.st_mode):
                dirs.append(child.name)
                subfiles, subdirs = tree(child)
                dirs.extend(child.name + "/" + name for name in subdirs)
                files.update({child.name + "/" + name: item for name, item in subfiles.items()})
            else:
                files[child.name] = meta.st_size
    return files, sorted(dirs)


def stream_file(path, output=None):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as source:
        while block := source.read(CHUNK):
            count += len(block)
            digest.update(block)
            if output is not None:
                require(output.write(block) == len(block), path)
    return count, digest.hexdigest()


def scan(root, key):
    site, stage = key.split("/")
    path = checked(root / site / stage)
    files, dirs = tree(path)
    require({"complete.json", "run.json"} <= files.keys() and "failure.json" not in files, path)
    for name in ("complete.json", "run.json"):
        require(files[name] <= 64 * CHUNK, path / name)
    record = read(path / "run.json")
    require(record["site"] == site and record["stage"] == stage.rsplit("-", 1)[0], key)
    entries = {}
    for name, size in files.items():
        count, digest = stream_file(path / name)
        require(size == count, path / name)
        entries[name] = dict(size=count, sha256=digest)
    require(read(path / "complete.json") == {"report": entries["run.json"]["sha256"]}, key)
    return dict(files=entries, dirs=dirs)


def select(keys, sites, stages):
    for values, pattern in ((sites, SITE), (stages, STAGE)):
        require(len(set(values)) == len(values) and all(re.fullmatch(pattern, v) for v in values), values)
    selected = {}
    for key in keys:
        site, stage = key.split("/")
        require(re.fullmatch(SITE, site) and re.fullmatch(STAGE, stage) and key == site + "/" + stage, key)
        if (not sites or site in sites) and (not stages or stage in stages):
            selected[key] = keys[key]
    require(
        selected
        and set(sites) <= {key.split("/")[0] for key in selected}
        and set(stages) <= {key.split("/")[1] for key in selected},
        "missing selection",
    )
    return selected


def layout(entries):
    files, dirs = {}, {"sites"}
    for key, entry in entries.items():
        prefix = "sites/" + key
        dirs.update(("sites/" + key.split("/")[0], prefix))
        dirs.update(prefix + "/" + name for name in entry["dirs"])
        files.update({prefix + "/" + name: item["size"] for name, item in entry["files"].items()})
    return files, dirs


def check_tree(batch, entries, partial=False):
    actual, folders = tree(batch)
    expected, dirs = layout(entries)
    expected["index.json"] = (batch / "index.json").stat().st_size
    if not partial:
        expected["complete.json"] = (batch / "complete.json").stat().st_size
    require(actual.items() <= expected.items() and set(folders) <= dirs, "unexpected member or size")
    require(partial or (expected == actual and len(folders) == len(dirs)), "incomplete archive")


def verify(batch, pin, sites=(), stages=()):
    batch = checked(batch)
    for name in ("complete.json", "index.json"):
        checked(batch / name)
    require(
        stream_file(batch / "index.json")[1] == pin and read(batch / "complete.json") == {"index": pin},
        "index mismatch",
    )
    index = read(batch / "index.json")
    require(index["format"] == VERSION, "format")
    entries = select(index["entries"], (), ())
    check_tree(batch, entries)
    chosen = select(entries, sites, stages)
    for key, entry in chosen.items():
        require(scan(batch / "sites", key) == entry, key)
    return chosen


def space(output, size, reserve):
    require(math.isfinite(reserve) and reserve >= 0, "reserve")
    parent = next(p for p in (output, *output.parents) if p.exists())
    require(shutil.disk_usage(parent).free >= size + math.ceil(reserve * 2**30), "insufficient free space")


def transfer(source, batch, entries, reserve, resume=False):
    require(not source.is_relative_to(batch) and not batch.is_relative_to(source), "overlap")
    require(entries, "empty batch")
    index = dict(format=VERSION, entries=entries)
    files, dirs = layout(entries)
    if resume:
        require(read(checked(batch / "index.json")) == index, "changed inputs")
        check_tree(batch, entries, partial=True)
    else:
        space(
            batch, sum(files.values()) + 4096 * (len(files) + len(dirs) + 2) + len(json.dumps(index, indent=2)), reserve
        )
        batch.mkdir(parents=True, exist_ok=False)
        write(batch / "index.json", index)
    pin = stream_file(batch / "index.json")[1]
    require(read(batch / "index.json") == index, "index readback")
    for folder in sorted(dirs):
        (batch / folder).mkdir(exist_ok=True)
    for key, entry in entries.items():
        for name, item in entry["files"].items():
            target = batch / "sites" / key / name
            if resume and target.exists():
                continue
            space(batch, item["size"], reserve)
            with target.open("xb") as stream:
                actual = stream_file(source / key / name, stream)
                stream.flush()
                os.fsync(stream.fileno())
            require(actual == (item["size"], item["sha256"]), target)
    check_tree(batch, entries, partial=True)
    for key, entry in entries.items():
        require(scan(batch / "sites", key) == entry, key)
    write(batch / "complete.json", dict(index=pin))
    check_tree(batch, entries)
    require(
        read(batch / "complete.json") == {"index": pin} and stream_file(batch / "index.json")[1] == pin,
        "batch readback",
    )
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
            sub.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = checked(args.batch)
    if args.mode == "pack":
        source = checked(args.sites_root)
        keys = {f"{s}/{t}": None for s in args.site for t in args.stage}
        entries = {key: scan(source, key) for key in select(keys, args.site, args.stage)}
    else:
        entries = verify(batch, args.pin, args.site, args.stage)
        source = batch / "sites"
    pin = (
        args.pin
        if args.mode == "verify"
        else transfer(
            source, batch if args.mode == "pack" else checked(args.output), entries, args.reserve_gib, args.resume
        )
    )
    files, dirs = layout(entries)
    print(
        json.dumps(
            dict(
                pin=pin,
                stages=list(entries),
                files=len(files),
                directories=len(dirs),
                bytes=sum(files.values()),
                stage_bytes={k: sum(f["size"] for f in v["files"].values()) for k, v in entries.items()},
            )
        )
    )


if __name__ == "__main__":
    main()
