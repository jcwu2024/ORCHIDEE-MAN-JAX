"""Reconcile the original annual driver identity gate for all 28-day full pairs.

Only physical run metadata of authorized training/development references is read.
First-day digests do not certify every interpolated interval in a year.
"""

import argparse
import io
import json
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, compare, evidence, ledger, references
from . import inventory as inv

PIN = "02cab2e733563ac004bfde617e91734e50c4d1a6e8b904eea59b0483021baa60"
INPUTS = Path("outputs/research/monthly_coarse_graining/atlas_f5e254c1/sites")


def prior(root, row, location):
    s = row["site"]
    verify(row["isolation"] == "train" and row["reuse"], "previous role")
    parent = (root / location["folder"].replace("\\", "/")).parent
    if parent == root / inv.ROOT / "20261227-atlas-recovery":
        parent = root / INPUTS / s
    verify(
        parent.name == s and parent.is_relative_to(root / "outputs/research/monthly_coarse_graining"), "prior source"
    )
    d = parent / "input-01"
    r = inv.checked(d, row["reuse"]["input"])
    verify(r["physics"] == references.ENGINE and r["njsc"] == row["njsc"] and r["site"] == s, "prior input")
    return r, d.relative_to(root).as_posix()


def members(batch, rows, select, records, links):
    """Replay inputs from the same station archive that supplied the observations."""
    groups = defaultdict(set)
    for s in select:
        verify(rows[s]["isolation"] in ("train", "dev") and not rows[s]["reuse"], "new source role")
        groups[links[s]].add(s)
    for name, sites in sorted(groups.items()):
        path = batch / "seals" / (name + ".tar")
        job, role, _ = archive.META.fullmatch(path.name).groups()
        verify(job in (evidence.INITIAL, evidence.RECOVERY) and role in ("train", "dev"), "role")
        with tarfile.open(path, "r:") as f:
            chunks = archive.contents(f, role)
            for s in sorted(sites):
                record = records[s]
                verify(record["job"] == job and record["role"] == role == rows[s]["isolation"], "run")
                raw = f.extractfile(chunks[s]["evidence.zip"]).read()
                verify(sha(raw) == record["pin"], "member")
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    r = json.loads(z.read("run.json"))
                    verify(
                        r["site"] == s and r["status"] == record["status"] and r["candidate"] == inv.RC, "run identity"
                    )
                    yield s, r, z


def clock(data):
    verify(data["date0"] == 715765 and len(data["years"]) == 50, "weather summary")
    for i, y in enumerate(data["years"]):
        verify(
            (y["year"], y["first"], y["last"], y["days"]) == (1961 + i, 17520 * i + 1, 17520 * (i + 1), 365)
            and len(y["first_forcing"]) == 14
            and all(len(v) == 64 for v in y["first_forcing"].values()),
            "first day window",
        )


def one(batch, row, record, r, location):
    meta, _ = baseline.native(batch, row)
    clock(r)
    state = compare.driver_match(row, meta, r)
    if not row["reuse"]:
        reported = record["match" if record["status"] == "completed" else "event_match"]["drivers"]
        verify(state == reported, "changed weather decision")
    diffs = state["years"]
    years = " ".join(sorted(diffs))
    changed = sorted({field for v in diffs.values() for field in v})
    verify(state["same_source"] and state["first_day"] == (not changed), "driver identity")
    return dict(
        site=row["site"],
        complete=record["status"] == "completed",
        prior=bool(row["reuse"]),
        input_source=location,
        compact_pin=row["reuse"]["input"] if row["reuse"] else record["pin"],
        native_pin=meta["pin"],
        compact_host=record["host"],
        full_host=meta["platform"],
        years=50,
        raw_equal=True,
        co2_equal=True,
        first_equal=not changed,
        failed_years=len(diffs),
        changed_fields=" ".join(changed),
        changed_years=years,
        by_year=diffs,
    )


def verified(batch):
    d = batch / "review/driver-match-01"
    data = json.loads(inv.pinned(d / "identity.json", PIN))
    inv.pinned(d / "january.tsv", data["receipt"])
    verify(
        data["native"] == baseline.INDEX and data["plan"] == inv.PLAN and len(data["sites"]) == 63, "identity record"
    )
    return data["sites"]


def apply(row, driver):
    checked = row["full_fields"] == 10
    verify(checked == (driver is not None), "missing identity")
    numerical = row["full_strict"]
    verify((numerical is not None) == (checked and row["integrated"]), "incomplete pair")
    ok = driver["first_equal"] if checked else None
    if checked:
        verify(
            driver["complete"] == row["integrated"]
            and driver["site"] == row["site"]
            and row["same_jan_forcing"] in (None, ok)
            and driver["raw_equal"]
            and driver["co2_equal"]
            and driver["years"] == 50
            and ok == (driver["failed_years"] == 0),
            "driver gate",
        )
    row.update(
        same_jan_forcing=ok,
        first_day_changed_fields=driver["changed_fields"] if checked else None,
        first_day_failed_years=driver["failed_years"] if checked else None,
        identity_scope="annual_day_1_14x48" if checked else None,
        needs_driver_resolution=ok is False,
        same_input_pair=bool(numerical is not None and ok),
        simultaneous_strict=(ok and numerical) if numerical is not None else None,
        simultaneous_d7=(ok and row["d7_biomass"] and row["d7_processes"]) if numerical is not None else None,
    )


def run(root, batch, dest):
    plan, origins, _ = references.read(root, batch)
    rows = plan["sites"]
    records, links = evidence.read_all(batch)
    result = {}
    new = []
    for s in sorted(origins):
        row = rows[s]
        if row["reuse"]:
            r, d = prior(root, row, origins[s])
            result[s] = one(batch, row, records[s], r, d)
        else:
            new.append(s)
    for s, r, _ in members(batch, rows, new, records, links):
        verify(archive.validate_case(plan, r) == records[s]["forcing_digest"], "candidate inputs")
        result[s] = one(batch, rows[s], records[s], r, links[s])
    verify(
        len(result) == 63 and set(result) == set(origins) and sum(v["prior"] for v in result.values()) == 21,
        "28d coverage",
    )
    tab = ledger.table([{k: t for k, t in result[s].items() if k != "by_year"} for s in sorted(result)])
    dest.mkdir(exist_ok=True)
    proof = dict(
        plan=inv.PLAN,
        sites=result,
        native=baseline.INDEX,
        train=False,
        receipt=evidence.write_once(dest / "january.tsv", tab),
    )
    print(evidence.write_once(dest / "identity.json", ledger.dump(proof)))
    print(Counter((r["prior"], r["complete"], r["first_equal"]) for r in result.values()))
    for s, r in result.items():
        if not r["first_equal"]:
            print(s, r["changed_fields"], r["failed_years"], r["complete"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.root, a.batch, a.dest)
