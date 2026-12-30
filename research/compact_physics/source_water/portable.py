"""Read-only transport check. Keep original exact NumPy reductions and the host's result distinct.

For each packet compare every step/bit/peak first. Independently build a
math.fsum signature over the same ordered finite arrays, also for each year.
An exact match here never converts an original rejection to acceptance.
"""

import argparse
import hashlib
import math
import os
import platform
import re
from pathlib import Path

import numpy as np

from research.compact_physics.renewal import judge, records
from research.compact_physics.source_water import evidence, ledger, worker
from research.monthly_coarse_graining.delivery_capture import sha, verify

CODE = "21f8b010c6aaecdc2f91222a789e3af35c25bf24"
PROOF = "a5969e88edfedf1467d8fca3e324d3e800459437103c36f5a70d0450d0d07802"
JOBS = {"pilot-01": None, "nine-01": "17804075"}
ADDITIVE = ("signed", "absolute", "warning_signed", "warning_absolute")


def recompute(data, bits, origin, source):
    local = ledger.describe_all(data, bits, origin)
    fixed = {}
    diffs = []
    for k in ("strict", "warnings", "first"):
        verify(local[k] == source[k], "water disposition")
    for key, x in data.items():
        a, b = local[key], source[key]
        verify(a.keys() == b.keys() and all(a[k] == b[k] for k in a if k not in ADDITIVE), "counts or extrema")
        y = x[np.abs(x) >= ledger.LIMIT]
        r = dict(a)
        for k, v in zip(ADDITIVE, (x, abs(x), y, abs(y)), strict=True):
            r[k] = math.fsum(np.ravel(v))
            if a[k] != b[k]:
                diffs.append(
                    dict(
                        channel=key,
                        name=k,
                        origin=origin,
                        steps=x.size,
                        issued=b[k],
                        reader=a[k],
                        fsum=r[k],
                        gap=float(a[k] - b[k]),
                    )
                )
        fixed[key] = r
    return fixed, diffs


def validate(home, key, scope, role, case):
    m, pin = records.read(home, CODE, key, scope)
    verify(
        m["prior"] == case
        and m["input"]["role"] == role
        and sha(records.encode(m["input"])) == case["inputs"]
        and m["cases"] == worker.CASES
        and m["job"] == JOBS[m["label"]]
        and not m["teacher"]
        and not m["assimilation"],
        "input or authorization",
    )
    verify(m["status"] == ("probe" if scope == "pilot" else "complete"), "not complete " + key)

    def load(k):
        return records.load(home, m, k)

    raw = load("water")
    first = case["k"]
    if "section" in m:
        origin, end = m["section"]
        bits = load("bits")["bits"]
        verify(
            end - origin + 1 == 17520
            and origin == (case["through"] - 1960) * 17520 + 1
            and first in range(origin, end + 1),
            "pilot clock",
        )
        report = next(iter(m["annual_water"].values()))
        verify(len(m["annual_water"]) == 1 and not m["section_restart"]["bits_different"], "pilot restart")
    else:
        origin = 1
        h = load("history")
        jan, dec = load("jan"), load("dec")
        n = 730 if first is None else 18250
        verify(
            m["validated_days"] == n and h["days"].shape == (n, 10) and len(m["annual_water"]) == n // 365, "full years"
        )
        bits = h["bits"]
        np.testing.assert_array_equal(h["clock"], np.arange(1, n + 1) * 48)
        np.testing.assert_array_equal(h["carbon"][::365], jan["column.plant.carbon"])
        np.testing.assert_array_equal(h["carbon"][364::365], dec["column.plant.carbon"])
        for k, v in zip(ledger.CHANNELS, ("soil", "snow_error", "water_peak"), strict=True):
            np.testing.assert_array_equal(np.max(abs(raw[k]), axis=1), h[v])
        verify(
            m["restarts"].keys() == m["water_restarts"].keys()
            and all(x["bits_different"] == 0 for x in m["water_restarts"].values()),
            "water restarts",
        )
        calls = [r for r in m["calls"] if r["kernel"].endswith("-source")]
        judge.checkpoint_audit(dict(m, calls=calls), jan, dec, load("first"), load)
        report = m["audit"]
    verify(report["first"] == first and report["strict"] == (first is None), "strict onset")
    fixed, diffs = recompute(raw, bits, origin, report)
    digest = hashlib.sha256()
    digest.update(records.encode(fixed))
    for year, v in sorted(m["annual_water"].items()):
        start = 17520 * (int(year) - 1961) + 1
        i = (start - origin) // 48
        verify(0 <= i <= len(bits) - 365 and v["solve_defect"] < ledger.LIMIT, "invalid solve or clock")
        check, gaps = recompute({k: x[i : i + 365] for k, x in raw.items()}, bits[i : i + 365], start, v)
        digest.update(records.encode([year, check]))
        if "section" not in m:
            diffs += gaps
    if first is not None:
        ev = load("events")
        mask = ledger.warnings(raw, bits)
        np.testing.assert_array_equal(ev["clock"], np.flatnonzero(mask) + origin)
        for k, z in raw.items():
            np.testing.assert_array_equal(ev[k], z[mask])
        verify(records.tree_signature(load("inlet")) == m["strict_replay"]["observed"]["inlet_hash"], "inlet")
        verify(worker.compare_valid(m, vanilla=scope == "pilot"), "counterfactual")
    return dict(
        key=key,
        pin=pin,
        raw=m["files"]["water"]["arrays"],
        fsum=fixed,
        annual_digest=digest.hexdigest(),
        steps=bits.size,
        disposition=report["strict"],
        warnings=report["warnings"],
        first=first,
    ), diffs


def check(base, label, cases):
    verify(label in JOBS and base.name == label and base.resolve(strict=True) == base, "registered trial")
    pending = set(evidence.PILOT if label == "pilot-01" else evidence.WATER)
    ranks = {}
    entries = {}
    reductions = []
    for rank in range(1 if label == "pilot-01" else 2):
        folder = base / f"rank-{rank}"
        token = sha((folder / "read.json").read_bytes())
        verify(label != "pilot-01" or token == PROOF, "pilot proof")
        doc = records.data(folder / "read.json", token)
        verify(
            doc["code"] == CODE and not doc["release"] and doc["label"] == label and doc["cases"] == worker.CASES,
            "proof",
        )
        log = records.data(folder / "report.json", doc["rank_pin"])
        verify(
            log["rank"] == rank
            and log["job"] == JOBS[label]
            and log["label"] == label
            and doc["rank_pin"] == (folder / "report.sha").read_text().strip()
            and log["results"].keys() == doc["sites"].keys()
            and log["env"]["runtime"]["x64"]
            and log["env"]["runtime"]["backend"] == "cpu",
            "rank",
        )
        verify(
            "readback " + token in (base / f"worker-{rank}.log").read_text(encoding="utf8").splitlines(), "reader log"
        )
        ranks[str(rank)] = token
        for site, info in doc["sites"].items():
            verify(site in pending and info["pin"] == log["results"][site], "not unique")
            pending.remove(site)
            row = cases[site]
            role = row["role"]
            home = base / role / site
            packet, gaps = validate(home, site, label.split("-")[0], role, row)
            verify(packet["pin"] == info["pin"], "station proof")
            entries[site] = dict(**packet, producer_control=info["controls"])
            reductions.extend(dict(site=site, **v) for v in gaps)
    verify(not pending, ("incomplete", pending))
    return dict(label=label, job=JOBS[label], code=CODE, ranks=ranks, sites=entries), reductions


def report(base, label, cases):
    results, gaps = check(base, label, cases)
    return dict(
        verified=results,
        numpy=np.__version__,
        system=platform.system(),
        reduction_differences=gaps,
        script=sha(Path(__file__).read_bytes()),
        hash=sha(records.encode(results)),
    )


def read_remote(label):
    verify(
        platform.system() == "Linux"
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.environ.get("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1,
        "test only",
    )
    r = report(worker.HOME / label, label, worker.inputs())
    verify(not r["reduction_differences"], "issuer reduction changed")
    print(label, r["hash"], records.write(worker.HOME / ("portable-" + label + ".json"), records.encode(r)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=JOBS)
    a = p.parse_args()
    read_remote(a.label)
