"""Count restart windows by signed receipt only. Do not open station arrays or declare them admitted."""

import argparse
import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .. import forge_pool as pool
from ..delivery_capture import verify
from . import windows

ARCHIVE = "701702c3691e54bd3fc43728ebbebcc4a17ecf4ce30d1a4e93f2b59269df248b"


def required(year):
    """Member paths for Reader.records from the D9 training archive."""
    last = year + 4
    blocks = [last] if year == 1961 else [last - 5, last]
    wanted = {"input-01/initial.npz", f"input-01/half-{last}.npz", f"labels-01/base/{last}/labels.npz"}
    for end in blocks:
        wanted.add(f"labels-01/base/{end}/end.npz")
    for parent in ("index-01", "input-01", "labels-01", *(f"labels-01/base/{end}" for end in blocks)):
        wanted.update(f"{parent}/{name}.json" for name in ("run", "complete"))
    return wanted


def legacy(home):
    """Follow the five older training schemas through immutable report links. Only stat the payloads."""
    reader = windows.Reader(home)
    reader.report = lru_cache(maxsize=32)(reader.report)
    with (pool.HERE / "ATLAS_TRAINING.tsv").open(encoding="utf8", newline="") as f:
        providers = {
            r["site"]: r["provider"]
            for r in csv.DictReader(f, delimiter="\t")
            if r["site"] in reader.pool and r["provider"] != windows.PROVIDER
        }
    rows = {}
    for station, provider in sorted(providers.items()):
        payload, valid = {}, []
        before = None
        for first in windows.YEARS:
            files, _, header, category = reader.resolve(station, first)
            verify(
                files["origin"][0].startswith(provider + "/") and files.get("restart") == before,
                "independent archive chain",
            )
            before = files["last"]
            verify(header["before"] == (first - 1961) * 17520 and header["after"] == header["before"] + 87600, "clock")
            for name, pin in files.values():
                if name not in payload:
                    size = (home / name).stat().st_size
                    verify(len(pin) == 64 and size > 0, "legacy file size")
                    payload[name] = (pin, size)
                verify(payload[name][0] == pin, "legacy pin")
            valid.append(first)
        rows[station] = dict(
            provider=provider,
            category=category,
            first=valid,
            members=len(payload),
            bytes=sum(size for _, size in payload.values()),
            soil=reader.catalog["rows"][station]["soil"],
        )
    reports = {k for k in reader.pins if not k.startswith(windows.NORM + "/")}
    return dict(
        source="reports, pinned paths and file sizes only, not array or scientific admission",
        sites=len(rows),
        windows=sum(len(v["first"]) for v in rows.values()),
        rows=rows,
        providers=dict(Counter(providers.values())),
        reports=len(reports),
        members=len(reports) + sum(v["members"] for v in rows.values()),
        bytes=sum((home / name).stat().st_size for name in reports) + sum(v["bytes"] for v in rows.values()),
    )


def coverage(home):
    reader = windows.Reader(home)
    table = pool.HERE / "ATLAS_ARCHIVE.tsv"
    verify(pool.digest(table) == ARCHIVE, "archive table")
    with table.open(encoding="utf8", newline="") as f:
        manifest = {r["shard"]: r for r in csv.DictReader(f, delimiter="\t")}
    with (pool.HERE / "ATLAS_TRAINING.tsv").open(encoding="utf8", newline="") as f:
        ledger = {r["site"]: r for r in csv.DictReader(f, delimiter="\t") if r["site"] in reader.pool}
    verify(set(reader.pool) == set(ledger), "train-only station set")
    atlas = {s: row for s, row in ledger.items() if row["provider"] == windows.PROVIDER}
    shards = ({row["batch"] for row in atlas.values()} - {"pilot"}) | {"pilot1", "pilot4"}
    fields = {s: {} for s in atlas}
    receipts = {}
    for shard in sorted(shards):
        row = manifest[shard]
        path = home / windows.PROVIDER / "archive" / (shard + ".json")
        receipts[shard] = pool.digest(path)
        verify(receipts[shard] == row["receipt_sha256"], "receipt " + shard)
        receipt = json.loads(path.read_bytes())
        verify(
            receipt["physics"] == pool.PHYSICS and receipt["shard"] == shard and receipt["sha256"] == row["sha256"],
            shard,
        )
        for member, value in receipt["items"].items():
            if member.startswith("sites/"):
                _, station, tail = member.split("/", 2)
                if station in atlas:
                    verify(
                        shard == atlas[station]["batch"]
                        or (shard in ("pilot1", "pilot4") and atlas[station]["batch"] == "pilot"),
                        station,
                    )
                    verify(tail not in fields[station], "overlap")
                    fields[station][tail] = value
    rows, totals = {}, Counter()
    for station, files in sorted(fields.items()):
        catalog = reader.catalog["rows"][station]
        index = files.get("index-01/run.json", [None, None])[1]
        matched = (
            catalog["index"] == "index-01"
            and index == catalog["pin"]
            and catalog["batch"] == reader.pool[station]
            and catalog["soil"] == int(ledger[station]["soil"])
        )
        valid, included = [], set()
        for first in windows.YEARS:
            wanted = required(first)
            if matched and wanted <= files.keys():
                valid.append(first)
                included.update(wanted)
        sizes = Counter()
        for member in included:
            size, pin = files[member]
            verify(len(pin) == 64 and size > 0, "receipt data")
            sizes["reports" if member.endswith(".json") else Path(member).name.split("-")[0].split(".")[0]] += size
        totals.update(sizes)
        rows[station] = dict(
            index_match=matched, soil=catalog["soil"], first=valid, bytes=sum(sizes.values()), members=len(included)
        )
    pairs = [(s, year) for s, item in rows.items() for year in item["first"]]
    batches = {}
    for width in (8, 16, 32):
        seed, groups = windows.shuffle(pairs, 0, width)
        verify(sorted(k for group in groups for k in group) == sorted(pairs), "shuffle")
        batches[width] = dict(seed=seed, batches=len(groups), last=len(groups[-1]))
    return dict(
        source="training catalog and receipts only, no payload verification or further admission",
        providers=dict(Counter(row["provider"] for row in ledger.values())),
        archive=ARCHIVE,
        receipts=receipts,
        sites=len(rows),
        full=sum(len(v["first"]) == 10 for v in rows.values()),
        windows=len(pairs),
        members=sum(v["members"] for v in rows.values()),
        components=dict(totals),
        bytes=sum(totals.values()),
        batches=batches,
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--legacy", action="store_true")
    args = cli.parse_args()
    data = legacy(args.home) if args.legacy else coverage(args.home)
    with args.receipt.open("x", encoding="utf8") as w:
        json.dump(data, w, sort_keys=True, indent=2)
    del data["rows"]
    data.pop("receipts", None)
    print(json.dumps(data, indent=2))
