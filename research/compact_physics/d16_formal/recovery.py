"""Reconcile signed station attempts, never expose protected membership or replay a ZIP."""

import json
import os
from pathlib import Path

from . import archive as ar
from .plan import require, sha

FIRST_CODE = "434e7735e79180e00ccba6d8b45344fe5e1a00be"
FIRST_JOB = "17822307"
INITIAL = "batch-01"
FOLLOW = "batch-02"


def manifest(path, pin):
    require(path.resolve(strict=True) == path, "manifest alias")
    raw = path.read_bytes()
    require(sha(raw) == pin, "manifest digest")
    value = json.loads(raw)
    require(ar.encode(value) == raw, "manifest encoding")
    return value


def signed_index(path):
    proof = path / "index.sha256"
    require(proof.resolve(strict=True) == proof, "checksum alias")
    pin = proof.read_text().strip()
    m = manifest(path / "index.json", pin)
    require(
        m["root"] == path.parent.as_posix()
        and m["label"] == path.name
        and m["kind"] == "production"
        and ar.bound(m)
        and not m["fit_authorized"],
        "route binding",
    )
    return m, pin


def scope(root):
    require(root.name == FOLLOW and root.resolve(strict=True) == root and os.getenv("SLURM_JOB_ID"), "job root")
    blind = root.parent == ar.VAULT
    route = "sealed" if blind else "public"
    require(
        (blind or root.parent == ar.OUTPUT)
        and os.getenv("COMPACT_ROUTE") == route
        and Path(os.environ["TMPDIR"]) == root,
        "isolated recovery",
    )
    return blind


def subset(index, existing, rows):
    """Reject orphaned station files. Such cases need metadata recovery, not new integration."""
    require(
        index["expected"] == len(rows)
        and index["job"] == FIRST_JOB
        and index["code"] == FIRST_CODE
        and index["label"] == INITIAL,
        "prior attempt",
    )
    completed = index["sites"]
    require(
        {k + ".zip" for k in completed} == existing and completed.keys() <= rows.keys(), "orphan or missing archive"
    )
    require(
        all(
            v["key"] == k
            and v["role"] == rows[k]["role"]
            and v["panel"] == rows[k]["panel"]
            and v["code"] == FIRST_CODE
            and v["job"] == FIRST_JOB
            and v["technical"]
            and not v["fit_authorized"]
            and not v["independent_certified"]
            and v["status"] == "complete"
            and v["path"] == f"{INITIAL}/shards/{k}.zip"
            and len(v["windows"]) == 10
            for k, v in completed.items()
        ),
        "changed initial records",
    )
    missing = sorted(rows.keys() - completed.keys())
    require(missing == index["missing"], "prior completeness")
    return missing


def schedule(root, rows, permit):
    blind = scope(root)
    require(
        permit["prior"] == [INITIAL]
        and permit["label"] == FOLLOW
        and 0 < permit["used"] <= 24 * 37800
        and permit["first_job"] == FIRST_JOB
        and os.environ["SLURM_JOB_ID"] != FIRST_JOB
        and all((v["role"] == "test") == blind for v in rows.values()),
        "attempt accounting",
    )
    home = root.parent / INITIAL
    previous, pin = signed_index(home)
    shards = home / "shards"
    require(shards.resolve(strict=True) == shards, "prior shards")
    members = list(shards.iterdir())
    require(all(not p.is_symlink() and p.is_file() for p in members), "prior file alias")
    keys = subset(previous, {p.name for p in members}, rows)
    if blind:
        # Only the blind step resolves names from the private index.
        prior = manifest(ar.TRANSFER / "permits" / (INITIAL + "-counts.json"), permit["sealed_counts_sha"])
        require(
            prior["job"] == FIRST_JOB
            and prior["code"] == FIRST_CODE
            and not prior["fit_authorized"]
            and prior["stored"] == len(previous["sites"])
            and prior["expected"] == len(rows) == 150
            and prior["missing"] == len(keys),
            "count envelope",
        )
    else:
        require(
            pin == permit["public_index_sha"] and sha(ar.encode(keys)) == permit["public_keys_sha"], "public subset"
        )
    return keys


def combine(previous, current, rows, old_digest, new_digest):
    before = previous["sites"]
    added = current["sites"]
    targeted = set(previous["missing"])
    require(
        previous["label"] == INITIAL
        and current["label"] == FOLLOW
        and previous["root"] == current["root"]
        and previous["job"] == FIRST_JOB != current["job"]
        and previous["code"] == FIRST_CODE
        and previous["expected"] == len(rows)
        and not (before.keys() & added.keys())
        and sorted(rows.keys() - before.keys()) == previous["missing"]
        and before.keys() <= rows.keys()
        and current["expected"] == len(targeted)
        and current["missing"] == sorted(targeted - added.keys())
        and added.keys() <= targeted,
        "no duplicates",
    )
    sites = before | added
    for key, v in sites.items():
        active = previous if key in before else current
        require(
            v["key"] == key
            and v["code"] == active["code"]
            and v["job"] == active["job"]
            and v["role"] == rows[key]["role"]
            and v["panel"] == rows[key]["panel"]
            and v["path"] == f"{active['label']}/shards/{key}.zip"
            and v["technical"]
            and not v["fit_authorized"]
            and not v["independent_certified"]
            and v["status"] == "complete"
            and len(v["windows"]) == 10
            and all(w["technical"] and not w["fit_authorized"] for w in v["windows"]),
            "station lineage",
        )
    return dict(
        **ar.BIND,
        kind="production",
        root=current["root"],
        sites=sites,
        expected=len(rows),
        missing=sorted(rows.keys() - sites.keys()),
        fit_authorized=False,
        independent_certified=False,
        assembly_code=current["code"],
        attempts=[
            dict(
                label=d["label"],
                code=d["code"],
                job=d["job"],
                index_sha256=p,
                accepted=len(d["sites"]),
                missing=len(d["missing"]),
                rank_alerts=len(d["failed_ranks"]),
            )
            for d, p in ((previous, old_digest), (current, new_digest))
        ],
    )


def finish(root, rows):
    blind = scope(root)
    a, left = signed_index(root.parent / INITIAL)
    b, right = signed_index(root)
    require(b["job"] == os.environ["SLURM_JOB_ID"], "wrong job")
    out = combine(a, b, rows, left, right)
    token = ar.write(root / "combined.json", ar.encode(out))
    ar.write(root / "combined.sha256", (token + "\n").encode())
    if blind:
        ack = dict(
            code=b["code"],
            job=b["job"],
            expected=len(rows),
            stored=len(out["sites"]),
            missing=len(out["missing"]),
            verified=not out["missing"] and not b["failed_ranks"],
            fit_authorized=False,
        )
        ar.write(ar.TRANSFER / "permits" / (FOLLOW + "-cumulative.json"), ar.encode(ack))
    return token
