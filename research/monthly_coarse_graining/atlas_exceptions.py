"""Locate discrepancies in *already returned* nominal six-field comparisons.

Compact here always means the D9 Windows teacher or its refused prefix.
Native means Linux full JAX. This never mends a failed day, changes an
admission or invokes a simulator. A first recorded difference is not a
physical attribution. No neural results or sealed outcomes are inputs.
"""

import argparse
from pathlib import Path

import numpy as np

from . import atlas_audit as audit
from . import atlas_data as data
from . import atlas_plan as plan
from . import teacher50_store as store
from .delivery_capture import sha, verify


def stamp(i):
    return dict(day=i + 1, year=1961 + i // 365, doy=i % 365 + 1)


def difference(native, compact, record):
    verify(audit.compare(native, compact) == record and record["alert"], "expected the registered alert")
    gap = compact - native
    dates = {}
    masks = {
        "recorded": (abs(gap) > 1e-8).any(axis=1) | (np.sign(compact[:, 0]) != np.sign(native[:, 0])),
        "daily_gt_001": (abs(gap) > 0.001).any(axis=1),
        "gpp_sign": np.sign(compact[:, 0]) != np.sign(native[:, 0]),
        "stock_gt_001": (abs(gap[:, 2:4]) > 0.001).any(axis=1),
    }
    indices = {len(gap) - 1}
    for k, cond in masks.items():
        where = np.flatnonzero(cond)
        dates[k] = None
        if where.size:
            i = int(where[0])
            indices.update(range(max(0, i - 1), min(i + 2, len(gap))))
            dates[k] = stamp(i)
    verify((dates["recorded"] or {}).get("day") == record["first_different"], "first mismatch")
    return dict(
        first=dates,
        differences=record,
        daily=[dict(**stamp(i), compact=compact[i].tolist(), native=native[i].tolist()) for i in sorted(indices)],
    )


def rejected(native, r):
    """The rejected compact transition is diagnostic only, never a valid reference."""
    i = (r["year"] - 1961) * 365 + r["doy"] - 1
    verify(0 <= i < len(native) and 1 <= r["doy"] <= 365 and r["clock"] == (i + 1) * 48, "refusal clock")
    return dict(
        **stamp(i),
        reasons=r["reasons"],
        refused_gpp=r["gpp"],
        refused_npp=r["npp"],
        refused_leaf=r["after"]["leaf"],
        native=native[i].tolist(),
        native_negative_days=int((native[:, 0] < 0).sum()),
    )


def extract(root, s):
    home = root / data.OUT
    r, token = audit.reviewed(home, s)
    verify(audit.solar.compatible(r), "input mismatch, do not compare")
    directory = home / "remote" / r["tag"]
    w, digest, m = audit.receipts.identity(root, directory)
    verify(r["native"] == digest, "native binding")
    raw, _ = audit.receipts.trajectory(directory, w, m)
    native = raw[:, :6]
    out = dict(
        site=s,
        tag=r["tag"],
        role=r["role"],
        njsc=r["njsc"],
        audit=token,
        native=digest,
        inputs=r["inputs"],
        fields=list(audit.receipts.h.FIELDS[:6]),
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        source=sha(Path(__file__).read_bytes()),
    )
    if "comparison" in r:
        if s in plan.TRAIN:
            compact = data.read(root, s, "index-01", r["index"], training=False).obs
            out["index"] = r["index"]
        else:
            site = home / "sites" / s
            weather, _ = store.sealed(site / "input-01", r["inputs"])
            _, pin, daily, _ = audit.physical.load(site / "physical-01", s, r["inputs"], pin=r["compact"])
            compact = audit.physical.cold.ledger(daily, weather["seed_gC"])[:, :6]
            out["compact"] = pin
        out.update(difference(native, compact, r["comparison"]))
    else:
        d, pin = store.sealed(home / "domain" / s)
        verify(
            "unsupported daily plant transition" in r["absence"]
            and d["inputs"] == r["inputs"]
            and d["protocol"] == plan.PROTOCOL
            and d["site"] == s
            and d["sources"] == audit.common.scripts((*audit.physical.SOURCES, "atlas_domain"))
            and d["failure"] == sha((home / "sites" / s / "physical-01/failure.json").read_bytes()),
            "recorded refusal only",
        )
        out.update(domain=pin, refusal=rejected(native, d))
    return out


def run(root, indices):
    data.active(root)
    verify(len(set(indices)) == len(indices) and set(indices) <= set(range(1, len(audit.remote.SITES))), "sample")
    for i in indices:
        r = extract(root, audit.remote.SITES[i])
        folder = root / data.OUT / "exceptions" / r["tag"]
        folder.mkdir(parents=True, exist_ok=False)
        pin = store.seal(folder, r)
        print(i, r["site"], pin, r.get("first", r.get("refusal")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--index", nargs="+", required=True, type=int)
    args = p.parse_args()
    run(args.root, args.index)
