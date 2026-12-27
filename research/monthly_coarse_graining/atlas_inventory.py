"""Close D9 storage without rewriting any member. Includes failed and diagnostic evidence.

Every E: campaign file except the shard catalog needs exactly one N: archive
member. Publish already rereads every decompressed member. For closure hash
the current local files and the ZIP files again and export only the small
receipt index. Other campaigns referenced by the training manifest are
deliberately outside this check.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from . import atlas_archive as archive
from .atlas_plan import need


def walk(home, folder):
    """Reject unregistered station directories before descending into them."""
    for p in folder.iterdir():
        key = p.relative_to(home).as_posix()
        need(not p.is_symlink() and p.resolve() == p, "nonlocal member " + key)
        if key == "archive":
            need(p.is_dir(), "receipt directory")
            continue
        if key != "sites":
            archive.legal(key)
        if p.is_dir():
            yield from walk(home, p)
        else:
            need(p.is_file() and key != "sites", "regular file " + key)
            yield key, p


def inventory(home, *, close):
    known = archive.done(home)
    rows = []
    for path in sorted((home / "archive").glob("*.json")):
        r = archive.manifest(path)
        items = r.pop("items")
        need(r["entries"] == len(items) and r["raw_bytes"] == sum(x[0] for x in items.values()), "shard totals")
        if close:
            z = archive.BASE / path.with_suffix(".zip").name
            need(archive.digest(z) == r["sha256"], "archive changed " + r["shard"])
        rows.append(dict(receipt_sha256=archive.digest(path), **r))

    waiting, sizes = Counter(), Counter()
    for key, p in walk(home, home):
        n = p.stat().st_size
        if key not in known:
            group = "/".join(key.split("/")[:2])
            waiting[group] += 1
            sizes[group] += n
        else:
            size, pin = known.pop(key)
            need(size == n and (not close or archive.digest(p) == pin), "changed local member " + key)
    need(not known, "missing local members " + str(list(known)[:3]))
    need(not close or (rows and not waiting), "unarchived files " + str(waiting.most_common(5)))
    return rows, waiting, sizes


def run(root, output):
    archive.plan.registered()
    home = (root / archive.LOCAL).resolve()
    if output:
        need(not output.exists() and not output.resolve().is_relative_to(home), "write index outside campaign")
    rows, waiting, sizes = inventory(home, close=bool(output))
    print("archived", len(rows), {k: sum(r[k] for r in rows) for k in ("entries", "raw_bytes", "bytes")})
    print("outstanding", len(waiting), sum(waiting.values()), sum(sizes.values()))
    for k in sorted(waiting):
        print(k, waiting[k], sizes[k])
    if output:
        with output.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(output, archive.digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--close", type=Path, help="new external TSV, only for a stationary complete campaign")
    args = parser.parse_args()
    run(args.root, args.close)
