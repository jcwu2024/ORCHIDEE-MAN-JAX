"""Independent historical endpoints (C108), not substitutes for current daily/state pairs.

The 519 compare-only records are read from the main audit's numerical reduction.
No historical physical-audit-only checkpoint is opened. Full historical pass
counts are reproduced separately by oracle.validate from the paper audit.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from . import baseline, evidence, ledger, oracle, secondary
from . import inventory as inv

HISTORY = "f564af257d2e7d8d6b1740a26cb777f8c3e0882dbd0f3d4f0385c905beb996d2"
BRIDGE = "283857af8f9ab7f37ddfa47793b6d98ca881d416cce001f28ea408567329fdac"
ARCHIVE = "1fc15538843ac8d323d84ab455cc55ba9d9a7fee40886bf4a3dfb7852a46d5da"
TREE = "551ac6878b271fa4df1863bf7274e0a889b303d1"
RUNTIME = "9e189d2353ddbeeaec75a3948bb6a67483ed4d2ad35e13a4213ea86ae9a09949"


def allowed(plan, index):
    permit = {}
    for item in index:
        s = item["site"]
        row = plan[s]
        if row["isolation"] == "test":
            verify(item["access"] == "physical_audit_only", "unexpected holdout scope")
            continue
        verify(
            item["access"] == "compare_only" and item["trajectory"] == "natural" and s not in permit,
            "duplicate or unknown",
        )
        p = row["paper"]
        verify(
            item["physics"] == TREE
            and item["source_sha256"] == RUNTIME
            and item["cold"] == "NONE x 3"
            and item["original_def_sha256"] == p["original_sha"]
            and item["prior_used_sha"] == p["used_sha"]
            and item["original_calibration"] == "1"
            and item["calendar"] == "noleap"
            and item["seconds"] == "1800"
            and item["first_k"] == "1"
            and item["end_k"] == "876000"
            and item["checkpoint_years"] == "50"
            and item["training_authorized_by_index"] == "0"
            and item["full_50y_half_hour_verified"] == "0"
            and [float(item[k]) for k in ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME", "ARJV")]
            == p["parameter_readback"] + [p["arjv"]],
            "historical identity " + s,
        )
        permit[s] = item
    return permit


def read_csv(folder, file, pin):
    return csv.DictReader(inv.pinned(folder / file, pin).decode("utf-8-sig").splitlines())


def extract(root, batch, dest):
    pop = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))["sites"]
    refs = baseline.oracles(batch)
    idx = allowed(pop, read_csv(root / secondary.INDEX, "C108-669.csv", HISTORY))
    verify(
        len(idx) == 519 and idx.keys() == {s for s, row in pop.items() if row["isolation"] != "test"},
        "comparison scope",
    )
    home = root / oracle.PHYSICAL
    report = json.loads(inv.pinned(home / "archive-proof.json", ARCHIVE))
    verify(
        report["sites"] == 669 and report["years"] == 33450 and not report["missing"] and len(report["archives"]) == 85,
        "audit",
    )
    archived = {}
    for a in report["archives"]:
        for s, value in a["sites"].items():
            if s not in idx:
                continue
            r = idx[s]
            verify(
                r["archive_sha256"] == a["sha"]
                and r["archive"] == a["path"].replace("\\", "/")
                and r["receipt_sha256"] == value["receipt_sha"]
                and s not in archived,
                "archive fingerprint",
            )
            archived[s] = a["sha"]
    verify(set(archived) == set(idx), "receipt inventory")
    end = {s: np.full((50, 2), np.nan) for s in idx}
    annual = {s: np.full((50, 4), np.nan) for s in idx}
    for r in oracle.catalog(home, "annual-evidence.csv.gz"):
        s = r["site"]
        if s not in idx:
            continue
        i = int(r["year"]) - 1961
        verify(
            0 <= i < 50
            and not np.isfinite(end[s][i]).any()
            and int(r["k_end"]) == 17520 * (i + 1)
            and int(r["njsc"]) == pop[s]["njsc"]
            and len(r["sha"]) == 64,
            "annual checkpoint",
        )
        end[s][i] = [float(r[k + "_end"]) for k in ("agb", "bgb")]
        annual[s][i] = [float(r[k + "_model_J"]) for k in oracle.FIELDS]
        np.testing.assert_array_equal(refs[s][1][i], [float(r[k + "_model_F"]) for k in oracle.FIELDS])
    seen = set()
    for r in read_csv(home, "endpoint-screen.csv", BRIDGE):
        s = r["site"]
        if s not in idx:
            continue
        y = int(r["year"])
        j = ("AGB", "BGB").index(r["quantity"])
        verify(
            y in (2009, 2010)
            and (s, y, j) not in seen
            and end[s][y - 1961, j] == float(r["actual"])
            and refs[s][2][y - 2009, j] == float(r["reference"]),
            "historical endpoints",
        )
        seen.add((s, y, j))
    verify(len(seen) == 4 * len(idx) and all(np.isfinite(x).all() for x in end.values()), "endpoint completeness")
    dest.mkdir(exist_ok=True)
    result = dict(
        archive=ARCHIVE,
        index=HISTORY,
        source=oracle.PINS["annual-evidence.csv.gz"],
        endpoints=BRIDGE,
        tree=TREE,
        old_sites=len(end),
        annual_pairs=len(end) * 50,
        paper_endpoint_values=len(seen),
        roles={},
        training=False,
        eligible_as_current=False,
    )
    for role in ("train", "dev"):
        ids = sorted(s for s in idx if pop[s]["isolation"] == role)
        for s in ids:
            verify(oracle.original_score(annual[s], refs[s][1])["passed"] == refs[s][3], "historical pass")
        values = io.BytesIO()
        np.savez_compressed(
            values,
            site=ids,
            ends=np.stack([end[s] for s in ids]),
            means=np.stack([annual[s] for s in ids]),
            platform=[idx[s]["platform"] for s in ids],
            receipt=[idx[s]["receipt_sha256"] for s in ids],
        )
        result["roles"][role] = dict(pin=evidence.write_once(dest / (role + ".npz"), values.getvalue()), count=len(ids))
    print(evidence.write_once(dest / "index.json", ledger.dump(result)), result["roles"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    extract(a.root, a.batch, a.dest)
