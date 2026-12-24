"""Audit N-archive read-back receipts and bind the pilot summaries to exact stored bytes."""

import argparse
import csv
import json
from pathlib import Path

from . import multisoil_archive as tree
from . import multisoil_bundle as bundle
from . import multisoil_dossier as ds
from . import multisoil_roster as roster
from . import multisoil_stage_cache as view
from .delivery_capture import sha, verify


def verified_keys(entries, pin, published, tested):
    sizes = {k: sum(f["size"] for f in v["files"].values()) for k, v in entries.items()}
    files = sum(len(v["files"]) for v in entries.values())
    for run, mode in ((published, "pack"), (tested, "verify")):
        verify(run["mode"] == mode and run["pin"] == pin and run["stage_bytes"] == sizes, "unverified or changed batch")
        verify(
            run["files"] == files and run["bytes"] == sum(sizes.values()) and set(run["stages"]) == set(entries),
            "batch totals",
        )
    verify(published["target_batch"] == tested["target_batch"], "read-back destination")
    return sizes


def trial(root, number, index, entries):
    """Confirm zero-training consumption from the independently archived cache."""
    mode = {
        "window_receipt": "",
        "prefix_bytes": "",
        "full_bytes": "",
        "prefix_stage_s": "",
        "full_stage_s": "",
        "prefix_read_s": "",
        "full_read_s": "",
    }
    if number < 11:
        return mode
    site = ds.SITES[number - 11]
    name = f"batch-{number:03}"
    path = root / f"{name}-window-01.json"
    proof = tree.read(path)
    verify(proof["batch"] == name, "window batch")
    files = entries[site + "/" + ds.stages(site)["cache"]]["files"]
    mode["window_receipt"] = sha(path.read_bytes())
    for (label, last, arms), record in zip((("prefix", 1995, 1), ("full", 2010, 5)), proof["views"], strict=True):
        verify(record["index"] == index and record["site"] == site and record["last"] == last, "view origin")
        verify(record["receipt"] == files["run.json"]["sha256"], "view metadata")
        checks = record["checks"]
        verify(len(checks) == arms and set(record["arms"]) == set(checks) and "base" in checks, "view arms")
        members = view.selection(record["arms"], last)
        payload = sum(files[k]["size"] for k in members)
        verify(record["bytes"] == payload and record["files"] == len(members), "view files")
        for report in checks.values():
            verify(report["days"] == (last - 1960) * 365 and report["raw"] == 44 * report["days"], "view duration")
            verify([report[k]["fields"] for k in ("conditional", "joint")] == [16, 158], "training input")
        mode[label + "_bytes"] = payload
        mode[label + "_stage_s"] = record["stage_s"]
        mode[label + "_read_s"] = sum(s["read_s"] for s in checks.values())
    return mode


def inspect(folder, number, root, deep):
    name = f"batch-{number:03}"
    target = tree.checked(folder / name)
    data = [(root / f"{name}-{mode}.json").read_bytes() for mode in ("pack", "verify")]
    published, tested = map(json.loads, data)
    verify(Path(published["target_batch"]).name == name, "recorded batch")
    pin = published["pin"]
    contents = tree.read(target / "index.json")
    if contents["format"] == tree.VERSION:
        verify(
            tree.stream_file(target / "index.json")[1] == pin and tree.read(target / "complete.json") == {"index": pin},
            "tree pin",
        )
        entries = tree.select(contents["entries"], (), ())
        tree.check_tree(target, entries)
        if deep:
            tree.verify(target, pin)
    else:
        entries = bundle.inspect(target, pin)
        if deep:
            bundle.readback(target, entries, entries)
    sizes = verified_keys(entries, pin, published, tested)
    restore = root / f"{name}-restore.json"
    recovered = json.loads(restore.read_bytes()) if restore.exists() else None
    if recovered:
        verify(
            recovered["target_batch"] == published["target_batch"] and recovered["mode"] == "restore", "restore target"
        )
        verify(all(sizes[k] == size for k, size in recovered["stage_bytes"].items()), "restore scope")
    stored, folders = tree.tree(target)
    files_bytes = sum(stored.values())
    verify(files_bytes == published["bytes"] + stored["index.json"] + stored["complete.json"], "archive footprint")
    row = dict(
        batch=name,
        format=contents["format"],
        index=pin,
        payload_B=published["bytes"],
        source_files=published["files"],
        stored_bytes=files_bytes,
        stored_files=len(stored),
        stored_dirs=len(folders),
        pack_s=published["elapsed_s"],
        verify_s=tested["elapsed_s"],
        pack_receipt=sha(data[0]),
        verify_receipt=sha(data[1]),
        restored_pin=recovered["pin"] if recovered else "",
        restored_bytes=recovered["bytes"] if recovered else "",
        restore_s=recovered["elapsed_s"] if recovered else "",
        stages="|".join(sorted(entries)),
    )
    row.update(trial(root, number, pin, entries))
    return row, entries


def ledger(folder, root, receipts, deep=False):
    verify(folder.name == "hybrid-multisoil-631620da", "new D5 archive required")
    pins = {r["site"] + "/" + r["stage"]: r["receipt"] for r in receipts}
    verify(len(pins) == len(receipts) > 0 and {r["site"] for r in receipts} == set(ds.SITES), "pilot runs")
    batches = []
    seen = {}
    for number in range(1, 17):
        row, entries = inspect(folder, number, root, deep)
        extra = 0
        for key, v in entries.items():
            verify(key.split("/")[0] in ds.SITES, "outside pilot")
            if key in seen:
                verify(seen[key] == v, "conflicting archives")
            else:
                extra += sum(f["size"] for f in v["files"].values())
            if key in pins:
                verify(v["files"]["run.json"]["sha256"] == pins[key], "stage receipt")
            seen[key] = v
        row["new_stage_bytes"] = extra
        batches.append(row)
    verify(set(pins) <= set(seen), "missing stored stages")
    return batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--deep", action="store_true", help="add one more payload read to the previous independent verification"
    )
    args = p.parse_args()
    with args.runs.open(encoding="utf8") as f:
        receipts = list(csv.DictReader(f, delimiter="\t"))
    rows = ledger(args.archive, args.storage, receipts, args.deep)
    roster.write_table(args.out, rows)
    print(
        len(rows),
        {
            k: sum(r[k] for r in rows)
            for k in ("source_files", "stored_files", "stored_dirs", "payload_B", "stored_bytes", "new_stage_bytes")
        },
    )


if __name__ == "__main__":
    main()
