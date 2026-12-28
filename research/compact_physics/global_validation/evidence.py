"""Read-only analysis of site seals. No model integration, fitting, holdout targets, or network imports needed."""

import argparse
import gzip
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import psutil

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import resume
from . import archive, baseline, compare, references
from . import inventory as inv

RECOVERY = "17769158"
GATE = "f733eb22076c1bf5b23d07bf02df93a01b6830f89a3e3568a2ac8bf2ba1f0c5a"
INITIAL = "17767748"
OP_PIN = "3f1abc80b9c572d9c9571645f8fb88023d92c498244fb5d54265e21652fb131b"


def write_once(path, buf):
    if path.exists():
        verify(sha(path.read_bytes()) == sha(buf), "different prior evidence " + str(path))
    else:
        with path.open("xb") as f:
            f.write(buf)
    return sha(buf)


def first(name, root, batch, plan, oracles):
    reports = {}
    for site, r, data, pair in baseline.history(root, plan):
        row = plan["sites"][site]
        candidate, x = baseline.summary(r, data, row, oracles[site])
        meta, native = baseline.native(batch, row)
        result = compare.summarize(native, candidate, pair)
        verify(result["strict"] == row["reuse"]["passed"], "historical gate")
        x.update(
            status="completed",
            scope=row["reuse"]["campaign"],
            host=row["reuse"]["host"],
            reference=meta["schema"],
            match=result,
            pin=row["reuse"]["pin"],
            job=row["reuse"].get("job"),
            role=row["isolation"],
            year_counts=dict(plain=50, labels=50),
        )
        reports[site] = x
        print(site, "historic", result["strict"], x["paper"]["passed"], flush=True)
    verify(
        name == "baseline" and len(reports) == 21 and sum(r["match"]["strict"] for r in reports.values()) == 11,
        "prior census",
    )
    return reports, dict(source=inv.PLAN)


def compact_event(year, day, x):
    index = (year - 1961) * 365 + day - 1
    verify(0 <= index < 18250, "event clock")
    return dict(
        day=index + 1,
        reference=x[index, :6].tolist(),
        following_year_end=x[(year - 1960) * 365 - 1, 2:4].tolist(),
        zero_gpp_remaining_days=int((x[index:, 0] == 0).sum()),
        positive_gpp_remaining_days=int((x[index:, 0] > 0).sum()),
    )


def provenance(batch):
    path = batch / "seals" / (INITIAL + "-records.tar")
    verify(sha(path.read_bytes()) == OP_PIN, "column input evidence")
    with tarfile.open(path) as t:
        raw = t.extractfile("raw-01/receipt.json").read()
    b = archive.fixed(batch, INITIAL, None)["binding"]
    verify(sha(raw) == b["columns"], "year matrix evidence")
    inputs = json.loads(raw)
    return inputs


def new_case(root, batch, plan, origins, oracles, columns, policy, job, t, site, parts):
    row = plan["sites"][site]
    with archive.read(t, parts, job, policy, row) as (rec, r, z):
        entry = dict(
            site=site,
            scope="census",
            status=r["status"],
            stage=r["stage"],
            role=row["isolation"],
            host="Linux",
            job=job,
            pin=rec["pin"],
            bytes=rec["size"],
            time=archive.timing(r, rec),
            stop=r.get("stop"),
            error=rec.get("error"),
            year_counts={k: len(v["years"]) for k, v in r.get("runs", {}).items()},
            evidence=None,
        )
        if job == INITIAL:
            link = archive.fixed(batch, RECOVERY, GATE)["prior"][site]
            verify(link["status"] == entry["status"] and link["pin"] == entry["pin"], "wrong recovery skip")
        if r["status"] != "task_error":
            entry["forcing_digest"] = archive.validate_case(plan, r)
            entry["initial"] = r["initial"]
            entry["tide"] = r["tide"]
            entry["salinity"] = r["salinity"]
            j = columns["order"].index(site)
            verify(columns["indices"][j] == r["forcing_indices"][0], "source address")
            for y in r["years"]:
                m = columns["years"][str(y["year"])]
                verify(m["source"] == y["forcing_sha256"] and len(m["columns"][j]) == 64, "source year")
        if r["status"] != "completed":
            entry["evidence"] = {mode: rr.get("evidence") for mode, rr in r.get("runs", {}).items()}
            evt = entry["stop"] or {}
            if row["reference"] and "year" in evt and "day" in evt:
                meta, native = baseline.native(batch, row)
                entry["event_match"] = compact_event(evt["year"], evt["day"], native)
                entry["event_match"]["drivers"] = compare.driver_match(row, meta, r)
                entry["reference"] = meta["schema"]
            return entry, None
        daily = baseline.array(z.read("plain/daily.npz"))
        v, data = baseline.summary(r, daily, row, oracles[site])
        entry.update(**data)
        derived = baseline.array(z.read("derived.npz"))
        verify(
            len(derived) == 11 and all(a.shape == (18250,) and np.isfinite(a).all() for a in derived.values()),
            "subdaily statistics",
        )
        verify(
            derived["leaf"].min() == r["metrics"]["min_leaf"] and derived["root"].min() == r["metrics"]["min_root"],
            "leaf/root",
        )
        entry["additional"].update(
            negative_intervals=int(derived["negative_intervals"].sum()),
            no_assimilation_days=int((derived["assimilating"] == 0).sum()),
            min_veget=float(derived["veget"].min()),
            supply_transitions=int(np.count_nonzero(np.diff(derived["no_supply"] == 48))),
            min_surface=float(derived["minimum_surface_K"].min()),
        )
        if row["reference"]:
            entry["reference"] = row["reference"]["full_source"]
            entry["match"], detail = compare.read(root, batch, origins, row, r, daily, v, z)
            return entry, detail
        return entry, None


def read_slice(name, root, batch, plan, origins, oracles, dest):
    path = batch / "seals" / (name + ".tar")
    log = archive.transported(batch, path)
    job, role, _ = archive.META.fullmatch(path.name).groups()
    verify(job in (INITIAL, RECOVERY), "unknown allocation")
    proof = archive.fixed(batch, job, GATE)
    inputs = provenance(batch)
    rows = {}
    with tarfile.open(path, "r:") as t:
        files = archive.contents(t, role)
        verify(all(plan["sites"][s]["isolation"] == role for s in files), "isolation")
        for site, parts in sorted(files.items()):
            item, detail = new_case(root, batch, plan, origins, oracles, inputs, proof, job, t, site, parts)
            rows[site] = item
            if detail:
                buf = gzip.compress(resume.dump(detail), compresslevel=3, mtime=0)
                item["detail"] = write_once(dest / (site + ".json.gz"), buf)
            print(
                site,
                item["status"],
                item.get("match", {}).get("strict"),
                item.get("paper", {}).get("passed"),
                flush=True,
            )
    return rows, log


def process(root, batch, names):
    p, origins, _ = references.read(root, batch)
    oracles = baseline.oracles(batch)
    dest = batch / "review/checked"
    dest.mkdir(exist_ok=True)
    for name in names:
        verify(name == "baseline" or archive.META.fullmatch(name + ".tar"), "input name")
        target = dest / (name + ".json.gz")
        marker = dest / (name + ".json")
        if marker.exists():
            saved = json.loads(marker.read_bytes())
            inv.pinned(target, saved["pin"])
            print("reused", name, saved["count"], flush=True)
            continue
        t = time.monotonic()
        cpu = time.process_time()
        items, source = (
            first(name, root, batch, p, oracles)
            if name == "baseline"
            else read_slice(name, root, batch, p, origins, oracles, dest)
        )
        payload = resume.dump(dict(plan=inv.PLAN, source=source, records=items, training=False, release=False))
        pin = write_once(target, gzip.compress(payload, compresslevel=3, mtime=0))
        m = psutil.Process().memory_info()
        stats = dict(
            pin=pin,
            count=len(items),
            time=time.monotonic() - t,
            cpu=time.process_time() - cpu,
            peak_or_rss_mib=getattr(m, "peak_wset", m.rss) / 2**20,
        )
        write_once(marker, resume.dump(stats))
        print(name, stats, flush=True)


def read_all(batch):
    found = {}
    source = {}
    dest = batch / "review/checked"
    for marker in sorted(dest.glob("*.json")):
        stamp = json.loads(marker.read_bytes())
        data = json.loads(gzip.decompress(inv.pinned(marker.with_suffix(".json.gz"), stamp["pin"])))
        verify(
            not (data["training"] or data["release"])
            and data["plan"] == inv.PLAN
            and len(data["records"]) == stamp["count"],
            "stamp",
        )
        for site, row in data["records"].items():
            verify(site == row["site"] and site not in found, "duplicate coverage")
            if row.get("detail"):
                inv.pinned(dest / (site + ".json.gz"), row["detail"])
            found[site] = row
            source[site] = marker.stem
    return found, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("slices", nargs="+")
    a = parser.parse_args()
    process(a.root, a.batch, a.slices)
