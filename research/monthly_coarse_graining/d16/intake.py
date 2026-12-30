"""Immutable selection, receipts and per-window checks. No use of a previous generation's training list."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from ..delivery_capture import verify
from . import access, epoch, normalization, packets, routing, windows


def digest(doc):
    return sha256(epoch.encode(doc)).hexdigest()


def open_store(rosters, index_path, index_sha, assignment_path, assignment_sha, *, probe):
    rows = access.roster(rosters)
    doc = access.signed(assignment_path.read_bytes(), assignment_sha)
    usage = access.assignment(rows, doc, probe=probe)
    if not probe:
        verify(doc["index_sha256"] == index_sha, "assignment targets different data")
        verify(index_path == rosters.resolve(strict=True) / "teacher" / "index.json", "only the public joint index")
        db = routing.JointStore(index_path, index_sha, rows, usage)
    else:
        index = access.signatures(index_path, index_sha)
        db = packets.Store(index_path.parent, index, rows, usage, probe=True)
    return db, dict(
        provider=epoch.SOURCE_ID,
        physical=epoch.REF,
        tree=access.TREE,
        split=access.SPLIT,
        kind=db.kind,
        index=index_sha,
        group_sha=assignment_sha,
        train=doc["train"],
        evaluate=doc["evaluate"],
        parameter_set="original",
        seed=101,
        units=normalization.UNITS,
        **({} if probe else {"supply": db.lineage}),
    )


def inventory(db):
    """No file accesses. Each station remains in its own denominator even if it has no release."""
    rows = {}
    for site, use in sorted(db.usage.items()):
        info = db.index.get(site, {})
        ws = info.get("windows", [])
        rows[site] = dict(
            use=use,
            historical=db.public[site]["role"],
            scheduled=10,
            published=len(ws),
            eligible=sum(not access.technical(w) for w in ws),
            status=info.get("status", "missing"),
        )
    return rows


class Once:
    """Validate an already opened training packet without rereading and decompressing it."""

    sample = windows.Reader.sample

    def __init__(self, packet):
        self.packet = packet
        m = packet.meta
        self.catalog = dict(rows={m["key"]: dict(soil=m["input"]["njsc"])})

    def records(self, site, first):
        verify((self.packet.meta["key"], self.packet.meta["first"]) == (site, first), "wrong window")
        return self.packet.training()


def station(db, s, *, probe):
    """Check all 70 boundary fields before allowing a later window, even after an out-of-domain interval."""
    verify(db.usage[s] == "train", "development record in training intake")
    seq = db.index.get(s, {}).get("windows", [])
    if not probe and [w["first"] for w in seq] != list(windows.YEARS):
        yield None, None, dict(reason="not a complete physical station chain", received=len(seq))
        return
    previous = None
    for w in seq:
        key = s, w["first"]
        packet = db.read(*key, use="train")
        if previous is not None:
            packet.connect(previous)
        previous = packet.link()
        info = dict(
            receipt=packet.receipt,
            code=previous["code"],
            parameters=previous["parameters"],
            flags=w["flags"],
            soil=w["njsc"],
            end=previous["end"],
        )
        issues = access.technical(w)
        if issues:
            yield key, None, dict(**info, reason=issues)
            continue
        try:
            ex, meta = Once(packet).sample(*key)
        except windows.OutsideDomain as exc:
            yield key, None, dict(**info, reason=str(exc))
            continue
        yield key, ex, dict(**info, ledger=meta["signed_water_residual_mm"])


def freeze(db, source):
    """Future compute-node preflight, after the authorized allocation and grouping. No evaluation targets here."""
    verify(db.kind == source["kind"] == "production", "sample is not a training source")
    start = perf_counter()
    stats = normalization.Streaming(source["train"])
    checked, usable = {}, []
    for site in source["train"]:
        inspected = []
        for key, example, info in station(db, site, probe=False):
            inspected.append(dict(window=list(key) if key else None, **info))
            if example is not None:
                stats.add(key, example)
                usable.append(list(key))
            del example
        checked[site] = inspected
    verify(usable and usable == sorted(usable), "training list empty or not canonical")
    scales = stats.freeze(usable)
    binding = dict(**source, windows=usable, norm_sha=digest(scales), checks=digest(checked))
    return dict(binding=binding, normalization=scales, checked=checked, seconds=perf_counter() - start)


def read_frozen(record, source):
    identity = record["binding"]
    verify(
        identity["kind"] == "production" and all(identity[k] == v for k, v in source.items()), "release or use changed"
    )
    verify(
        identity["norm_sha"] == digest(record["normalization"]) and identity["checks"] == digest(record["checked"]),
        "statistics or admission changed",
    )
    passed = [r["window"] for s in source["train"] for r in record["checked"][s] if "reason" not in r]
    verify(identity["windows"] == passed and len(set(map(tuple, passed))) == len(passed) > 0, "changed membership")
    for (mu, sd), shape in zip(record["normalization"], [(13,), (), (11,)], strict=True):
        verify(
            np.shape(mu) == np.shape(sd) == shape
            and np.isfinite(mu).all()
            and np.isfinite(sd).all()
            and (np.asarray(sd) > 0).all(),
            "statistics schema",
        )
    return identity
