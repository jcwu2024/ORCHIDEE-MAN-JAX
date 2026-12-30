"""Rebuild one nonsealed station ledger from immutable, single-collector receipts.

No fitting roster, target arrays or private metadata are inputs to this module.
The two batch indexes retain the schema required by the original D16 reader.
"""

import sys
from pathlib import Path

from . import archive as ar
from . import handoff, recovery
from .plan import PUBLIC, require, sha


def verify_parts(index, parts, rows):
    """Check a one-to-one routing, including per-station collector and job."""
    require(
        index["root"] == ar.OUTPUT.as_posix()
        and ar.bound(index)
        and index["kind"] == "production"
        and index["fit_authorized"] is False
        and index["independent_certified"] is False
        and len(index["attempts"]) == len(parts) == 2
        and index["expected"] == len(rows),
        "publication identity",
    )
    route = {}
    for label, ref, part in zip((recovery.INITIAL, recovery.FOLLOW), index["attempts"], parts, strict=True):
        require(
            ar.bound(part)
            and part["kind"] == index["kind"]
            and part["root"] == index["root"]
            and part["fit_authorized"] is False
            and ref["label"] == label == part["label"]
            and ref["job"] == part["job"]
            and ref["code"] == part["code"]
            and ref["index_sha256"] == sha(ar.encode(part))
            and ref["accepted"] == len(part["sites"])
            and ref["missing"] == len(part["missing"])
            and ref["rank_alerts"] == len(part["failed_ranks"]),
            "batch seal",
        )
        require(
            set(part["sites"]) <= rows.keys()
            and set(part["missing"]) <= rows.keys()
            and set(part["errors"]) <= set(part["missing"]),
            "nonsealed roster",
        )
        for key, value in part["sites"].items():
            require(
                key not in route
                and rows[key]["role"] in PUBLIC
                and value["role"] == rows[key]["role"]
                and value["code"] == part["code"]
                and value["job"] == part["job"]
                and value["key"] == key
                and value["path"] == f"{label}/shards/{key}.zip"
                and value["fit_authorized"] is False
                and index["sites"].get(key) == value,
                "station partition",
            )
            route[key] = label
    require(
        route.keys() == index["sites"].keys()
        and index["missing"] == sorted(rows.keys() - route.keys())
        and index["assembly_code"] == parts[-1]["code"],
        "incomplete partition",
    )
    return route


def verify_joint(root, rows, digest):
    """Offline, metadata-only verification. Opens the two named indexes, never a shard."""

    def load(folder, pin):
        f = folder / "index.json"
        require(
            handoff.pin(pin)
            and (folder / "index.sha256").read_text().strip() == pin
            and f"{pin}  index.json" in (folder / "SHA256SUMS").read_text().splitlines(),
            "published digest",
        )
        return recovery.manifest(f, pin)

    index = load(root, digest)
    require([x["label"] for x in index["attempts"]] == [recovery.INITIAL, recovery.FOLLOW], "unknown batch")
    parts = [load(root / "batches" / v["label"], v["index_sha256"]) for v in index["attempts"]]
    route = verify_parts(index, parts, rows)
    return index, parts, route


def checksums(directory, files):
    return "".join(f"{ar.digest(directory / f)}  {f}\n" for f in sorted(files)).encode("ascii")


def publish_batch(folder, dest, pin, rows):
    require(folder.name in (recovery.INITIAL, recovery.FOLLOW), "batch only")
    raw = (folder / "index.json").read_bytes()
    require(sha(raw) == pin and pin == (folder / "index.sha256").read_text().strip(), "attempt digest")
    index = recovery.manifest(folder / "index.json", pin)
    require(
        index["root"] == ar.OUTPUT.as_posix()
        and ar.bound(index)
        and index["label"] == folder.name
        and all(rows[k]["role"] in PUBLIC for k in set(index["sites"]) | set(index["missing"]) | set(index["errors"]))
        and all(v["role"] == rows[k]["role"] and v["fit_authorized"] is False for k, v in index["sites"].items()),
        "public evidence only",
    )
    part = dest / "batches" / folder.name
    part.mkdir(parents=True, exist_ok=True)

    def put(name, data):
        path = part / name
        if path.exists():
            require(ar.digest(path) == sha(data), "existing batch was changed")
        else:
            ar.write(path, data)

    put("index.json", raw)
    put("index.sha256", (pin + "\n").encode("ascii"))
    put("SHA256SUMS", checksums(part, ["index.json", "index.sha256"]))


def assemble(campaign, prior, output, job, permit_digest):
    """Independently rebuild and compare the cumulative *public* compute receipt."""
    deploy = campaign / "deploy"
    rows = handoff.public_rows(deploy / "master.json")
    alerts = handoff.water_evidence(rows, prior)
    a = campaign / recovery.INITIAL
    b = campaign / recovery.FOLLOW
    old, _, p1, proof1 = handoff.checked_batch(a, deploy, rows, alerts)
    current, auth, p2, proof2 = handoff.checked_batch(b, deploy, rows, alerts, follow=(job, permit_digest))
    require(
        auth["public_index_sha"] == p1 and auth["public_keys_sha"] == sha(ar.encode(old["missing"])),
        "signed supplement scope",
    )
    index = recovery.combine(old, current, rows, p1, p2)
    raw = ar.encode(index)
    pin = sha(raw)
    require(
        ar.digest(b / "combined.json") == pin and (b / "combined.sha256").read_text().strip() == pin,
        "independent assembly",
    )
    verify_parts(index, [old, current], rows)
    summary = dict(
        **ar.BIND,
        kind=index["kind"],
        root=index["root"],
        index_sha256=pin,
        fit_authorized=False,
        independent_certified=False,
        attempts=index["attempts"],
        proofs=[proof1, proof2],
        complete=not index["missing"] and not current["failed_ranks"],
        expected=len(rows),
        missing=index["missing"],
        errors=current["errors"],
        failed_ranks=current["failed_ranks"],
        first_attempt_errors=old["errors"],
        first_attempt_failed_ranks=old["failed_ranks"],
        recovered=sorted(current["sites"]),
    )
    handoff.summarize(output, rows, index["sites"], summary)
    publish_batch(a, output, p1, rows)
    publish_batch(b, output, p2, rows)
    ar.write(output / "index.json", raw)
    ar.write(output / "index.sha256", (pin + "\n").encode("ascii"))
    files = ["index.json", "index.sha256", "sites.tsv", "windows.tsv", "audit.json"]
    for batch in (a, b):
        files.extend(f"batches/{batch.name}/{f}" for f in ("index.json", "index.sha256", "SHA256SUMS"))
    ar.write(output / "SHA256SUMS", checksums(output, files))
    # Deliberately use only role metadata here, as a receiving process would.
    received, _, route = verify_joint(output, {k: {"role": v["role"]} for k, v in rows.items()}, pin)
    require(received == index and len(route) == len(index["sites"]), "round trip")
    print("PUBLIC", len(route), pin)


if __name__ == "__main__":
    campaign, prior, out = (Path(v).resolve() for v in sys.argv[1:4])
    require(len(sys.argv) == 6 and campaign.name == "20261230-d16-formal" and not out.exists(), "new evidence path")
    assemble(campaign, prior, out, *sys.argv[4:])
