"""Freeze the first 31 expansion candidates from static, read-only rosters."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from . import archive_panel, compact_archive
from .compact_audit import read_json, sha
from .delivery_capture import verify

CANDIDATES = Path(__file__).with_name("SCALING_CANDIDATES.tsv")
CANDIDATES_SHA = "dc01e5a5c27ea3f0d1fb008aff512c65b7bad3c34471a8a195d02460340e0611"
ORIGINAL_SHA = "9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1"
CONFIRM_SHA = "3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6"
CONTROL = "021.0-111.0"
PILOT_COUNT = 4
COUNT = 31
CONTROL_RECEIPTS = {
    "bundle-receipts": "31c1d298d2d78cc202e20cfd78f687144ec420b0e7c25a5fd743a50c331b9340",
    "receipts": "b4aab452d5699e9d99e14ee9d9fc3f5e1d9bebe11fa8afe99d9929d1409aed72",
    "label-receipts": "74c609e5fbeeecf1b1a755ee631e12084f39b60c0b3a161452192beb83f23f0f",
}
FORCING_SHA = "9515704589f84109a32bbbbef43b7a9e4cec07ead46f820af8c00727ad8edaab"
BASE = Path("outputs/research/monthly_coarse_graining")
OUTPUT = BASE / "scaling_round1_3fed736e/expansion"
ORIGINAL = BASE / "compact_20261219/panel"
CONFIRM = BASE / "shared_20261219/confirmation/panel"


def block(site):
    return compact_archive.block(site)


def order_key(tag, value):
    return hashlib.sha256(f"man-scale-v1|{tag}|{value}".encode("ascii")).hexdigest()


def extra_order(screened, groups, excluded, confirmation):
    """Round-robin through available training blocks with original exclusions."""
    train_blocks = set(map(block, groups["train"]))
    independent = set(map(block, groups["validation"] + groups["test"] + confirmation))
    verify(not train_blocks & independent, "frozen independent blocks overlap training")
    forbidden = independent | set(map(block, excluded))
    selected = {s for sites in groups.values() for s in sites}
    buckets = defaultdict(list)
    for row in screened:
        site = row["site"]
        key = block(site)
        if not row["failures"] and site not in selected and key in train_blocks - forbidden:
            buckets[key].append(site)
    keys = sorted(buckets, key=lambda b: order_key("block", f"{b[0]},{b[1]}"))
    for sites in buckets.values():
        sites.sort(key=lambda s: order_key("extra", s))
    result = []
    for index in range(max(map(len, buckets.values()), default=0)):
        result.extend(buckets[b][index] for b in keys if index < len(buckets[b]))
    return result, forbidden


def table(root):
    original = read_json(root / ORIGINAL / "selection.json", ORIGINAL_SHA)
    confirm = read_json(root / CONFIRM / "selection.json", CONFIRM_SHA)
    verify(read_json(root / CONFIRM / "selection-complete.json")["run"] == CONFIRM_SHA, "confirmation seal")
    archive_panel.selection(root / ORIGINAL / "selection.json")
    verify(
        original["source"] == "45e4293f3c25b0aceefceff5c7898a05729b0cc6750aa84d5e63bc2a662b6ee8",
        "original selection source",
    )
    verify(original["excluded"] == list(compact_archive.EXCLUDED), "original exclusions")
    verify(confirm["selection"] == ORIGINAL_SHA and set(confirm["groups"]) == {"confirm"}, "confirmation selection")
    verify(
        len(confirm["groups"]["confirm"]) == len(set(map(block, confirm["groups"]["confirm"]))) == 16,
        "confirmation blocks",
    )
    verify(sha(CANDIDATES) == CANDIDATES_SHA, "candidate source digest")
    with CANDIDATES.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    old = root / ORIGINAL
    completed = []
    for site in original["groups"]["train"]:
        receipt = read_json(old / "label-receipts" / f"{site}.json")
        verify(
            receipt["site"] == site and receipt["group"] == "train" and receipt["selection"] == ORIGINAL_SHA,
            "original training receipt",
        )
        if receipt["status"] == "admitted":
            completed.append(site)
    completed.sort(key=lambda s: order_key("core", s))
    extras, forbidden = extra_order(
        original["screened"], original["groups"], original["excluded"], confirm["groups"]["confirm"]
    )
    verify(len(completed) == 29 and len(extras) == 57 and len(rows) == 86, "frozen roster counts")
    verify([r["site"] for r in rows] == completed + extras, "candidate ordering")
    for index, row in enumerate(rows):
        site = row["site"]
        existing = index < len(completed)
        rank = index + 1 if existing else index + 1 - len(completed)
        batch = (
            "existing" if existing else "pilot_4" if rank <= PILOT_COUNT else "to_31" if rank <= COUNT else "reserve_26"
        )
        subset = ("A" if rank <= 10 else "B" if rank <= 20 else "none") if existing else "none"
        verify(
            row
            == dict(
                site=site,
                block_lon_index=str(block(site)[0]),
                block_lat_index=str(block(site)[1]),
                pool="existing" if existing else "candidate",
                rank_in_pool=str(rank),
                small_subset=subset,
                batch=batch,
                prior_block=str(int(block(site) in forbidden)),
            ),
            "candidate table metadata",
        )
    for name, digest in CONTROL_RECEIPTS.items():
        read_json(old / name / f"{CONTROL}.json", digest)
    read_json(old / "receipts/forcing.json", FORCING_SHA)
    return original, extras[:COUNT]


def freeze(root):
    original, sites = table(root)
    origins = compact_archive.inventory(root)
    allowed = {r["site"]: r for r in original["screened"] if not r["failures"]}
    (old_control,) = [r for r in original["sites"] if r["site"] == CONTROL]
    verify(old_control["group"] == "train" and old_control["origin"] == origins[CONTROL], "control origin")

    def make(site, rank):
        return dict(
            site=site,
            group="train",
            rank=rank,
            block=list(block(site)),
            coordinate=list(compact_archive.coordinate(site)),
            static=allowed[site],
            origin=origins[site],
        )

    return dict(
        format=1,
        root=str(root.resolve()),
        physics="6219279e75803ed1d36847771e56e18689a55001",
        sources=dict(
            original=ORIGINAL_SHA,
            confirmation=CONFIRM_SHA,
            candidates=CANDIDATES_SHA,
            control=CONTROL_RECEIPTS,
            forcing=FORCING_SHA,
            original_selection=original["source"],
        ),
        control=make(CONTROL, 0),
        rows=[make(s, i) for i, s in enumerate(sites, start=1)],
        pilot=PILOT_COUNT,
        count=COUNT,
        years=list(archive_panel.YEARS),
        clock=archive_panel.CLOCK,
    )
