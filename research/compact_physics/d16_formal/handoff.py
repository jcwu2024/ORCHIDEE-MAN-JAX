"""Verify nonsealed D16 public receipts offline. Never enumerate or load protected targets."""

import csv
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

from . import archive as ar
from . import recovery
from .plan import FIRST, HOLDS, PUBLIC, require, sha

ALERT_SHA = {
    "train": "4d588a82ffa463d871b871eb128375508f4b52031910ce798f88a889f714e5fc",
    "dev": "c8fd2199bef0d52acb1e240c63eabd6d876fe3507f72ae1360b775012eaf4da5",
}


def pin(text):
    return isinstance(text, str) and bool(re.fullmatch(r"[0-9a-f]{64}", text))


def public_rows(master):
    rows = {s: r for s, r in ar.plan(master).items() if r["role"] in PUBLIC}
    require(Counter(r["role"] for r in rows.values()) == PUBLIC, "incomplete public roster")
    return rows


def verify_record(key, record, row, identity, alerts):
    require(row["role"] in PUBLIC and record["role"] == row["role"], "nonsealed roster only")
    require(
        all(record[k] == identity[k] for k in ("kind", "code", "job", "physical", "source_id")), "station execution"
    )
    require(
        record["key"] == key
        and record["status"] == "complete"
        and record["panel"] == row["panel"]
        and record["strict_water"] is row["strict_water"]
        and record["prior_363"] is row["previous"]
        and record["njsc"] == row["njsc"]
        and record["technical"] is True
        and not record["fit_authorized"]
        and not record["independent_certified"],
        "station scope",
    )
    require(
        pin(record["sha256"])
        and pin(record["receipt"])
        and record["path"] == identity["label"] + "/shards/" + key + ".zip"
        and 0 < record["bytes"] <= 224 * 2**20,
        "shard",
    )
    require(len(record["windows"]) == 10 and bool(alerts) == (not row["strict_water"]), "coverage")
    params = record["windows"][0]["params"]
    end = None
    for first, w in zip(FIRST, record["windows"], strict=True):
        require(
            (w["first"], w["last"], w["before"], w["after"], w["prefix"])
            == (first, first + 4, (first - 1961) * 17520, (first - 1956) * 17520, f"{first}/"),
            "clock",
        )
        require(
            w["technical"] is True
            and not w["fit_authorized"]
            and w["role"] == row["role"]
            and w["njsc"] == row["njsc"]
            and len(params) == 4
            and w["params"] == params,
            "window schema",
        )
        require(all(pin(w[k]) for k in ("start", "end", "receipt")) and (end is None or w["start"] == end), "carry")
        end = w["end"]
        flags = w["flags"]
        require(
            all(type(v) is bool for v in flags.values())
            and flags["water_warning"] == (first in alerts)
            and w["strict_water"] is (not flags["water_warning"])
            and flags["independent_restriction"] == (key in HOLDS)
            and flags["dry_review"] == (key == "331.0-067.0" and first == 1976),
            "original restrictions",
        )
        extra = set(w["reasons"]) - set(ar.CHANNELS)
        require(
            extra <= {"rain_only_ledger", "supply_sum"}
            and ar.reasons(row["role"], flags, extra) == w["reasons"]
            and w["eligible"] is (not w["reasons"]),
            "technical vote",
        )


def audit_members(folder, rows, identity, job, alerts):
    """Bind every index record to the post-exit reader, its report and sealed bytes."""
    root = identity["label"]
    require(
        identity["kind"] == "production"
        and identity["job"] == job
        and ar.bound(identity)
        and identity["root"] == ar.OUTPUT.as_posix()
        and not identity["fit_authorized"],
        "public production root",
    )
    require(
        set(identity["sites"]) <= rows.keys()
        and set(identity["missing"]) <= rows.keys()
        and set(identity["errors"]) <= rows.keys(),
        "outside public scope",
    )
    allowed = {f"seals/{k}.json" for k in rows}
    for i in range(24):
        allowed.update((f"rank-{i}/pin", f"read-{i}.json", f"rank-{i}/report.json"))
    members = {}
    with tarfile.open(folder / "receipts.tar", "r:") as tar:
        for m in tar:
            require(m.isfile() and m.name in allowed and m.name not in members and 0 < m.size < 2**20, "receipt scope")
            members[m.name] = tar.extractfile(m).read()
    seen = set()
    ranks = set()
    errors = set()
    bad_ranks = set()
    parity_bytes = 0
    for entry in identity["receipts"]:
        n = entry["rank"]
        require(n not in ranks and n in range(24), "duplicate rank")
        ranks.add(n)
        raw = members[f"read-{n}.json"]
        read = json.loads(raw)
        report = members[f"rank-{n}/report.json"]
        require(
            sha(raw) == entry["sha256"]
            and sha(report) == read["report"] == entry["report"] == members[f"rank-{n}/pin"].decode().strip(),
            "rank proof",
        )
        journal = json.loads(report)
        require(
            read["keys"] == [k["key"] for k in journal["results"]]
            and read["errors"] == len(journal["errors"])
            and read["ok"] is (not journal["errors"])
            and not errors.intersection(journal["errors"])
            and set(journal["errors"]) <= set(identity["errors"]),
            "reader",
        )
        errors.update(journal["errors"])
        if journal["errors"]:
            bad_ranks.add(n)
        for item in (read, journal):
            require(
                ar.bound(item)
                and item["rank"] == n
                and item["kind"] == "production"
                and item["job"] == job
                and item["label"] == root
                and item["code"] == identity["code"],
                "run binding",
            )
        require(
            journal["runtime"]["runtime"]["backend"] == "cpu"
            and journal["runtime"]["runtime"]["x64"]
            and journal["runtime"]["module"] == (ar.BASE / "jax_orchidee/__init__.py").as_posix(),
            "runtime",
        )
        backup = []
        for item in journal["results"]:
            key = item["key"]
            require(key in rows and key not in seen, "duplicate or private station")
            seen.add(key)
            record = identity["sites"][key]
            seal = members[f"seals/{key}.json"]
            require(sha(seal) == item["seal"] and seal == ar.encode(record) and record["rank"] == n, "seal")
            verify_record(key, record, rows[key], identity, alerts.get(key, set()))
            backup.append({k: record[k] for k in ("key", "bytes", "sha256")})
        recovery = read["recovery"]
        if not backup:
            require(recovery is None, "empty backup")
            continue
        require(
            recovery["members"] == backup
            and recovery["name"] == f"recovery-{n}.xor"
            and pin(recovery["sha256"])
            and recovery["restored"] == backup[0]["key"]
            and recovery["bytes"] == max(x["bytes"] for x in backup),
            "recovery proof",
        )
        parity_bytes += recovery["bytes"]
    require(seen == identity["sites"].keys(), "unsigned station")
    require(
        errors == set(identity["errors"]) <= set(identity["missing"])
        and len(errors) == len(identity["errors"])
        and bad_ranks == (ranks & set(identity["failed_ranks"])),
        "unresolved error record",
    )
    expected = {f"seals/{s}.json" for s in seen}
    for rank in ranks:
        expected.update((f"rank-{rank}/pin", f"read-{rank}.json", f"rank-{rank}/report.json"))
    require(set(members) == expected, "unclaimed reports or station files")
    return dict(readers=len(ranks), parity_bytes=parity_bytes, tar=ar.digest(folder / "receipts.tar"))


def group_counts(group):
    windows = [w for r in group for w in r["windows"]]
    by_station = Counter(sum(w["eligible"] for w in r["windows"]) for r in group)
    return dict(
        stations=len(group),
        windows=len(windows),
        technical=sum(w["technical"] for w in windows),
        eligible=sum(w["eligible"] for w in windows),
        restricted=sum(not w["eligible"] for w in windows),
        all_windows=by_station[10],
        no_windows=by_station[0],
        partial=len(group) - by_station[10] - by_station[0],
        reason_counts=dict(Counter(k for w in windows for k in w["reasons"])),
        eligible_windows_per_station=dict(by_station),
        bytes=sum(r["bytes"] for r in group),
        cpu_s=sum(r["cpu_s"] for r in group),
        max_rss_kib=max((r["rss_kib"] for r in group), default=0),
    )


def table(records):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return f.getvalue().encode("utf-8")


def checked_batch(folder, deploy, rows, alerts, *, follow=None):
    raw = (folder / "index.json").read_bytes()
    index = json.loads(raw)
    require(sha(raw) == (folder / "index.sha256").read_text().strip() and ar.encode(index) == raw, "index signature")
    label = index["label"]
    require(label == folder.name and re.fullmatch(r"batch-[0-9]{2}", label), "batch")
    permit = (deploy / f"{label}.json").read_bytes()
    auth = json.loads(permit)
    job = index["job"]
    require(
        re.fullmatch("[0-9]+", job)
        and ar.bound(auth)
        and auth["code"] == index["code"]
        and auth["label"] == label
        and auth["used"] + auth["ranks"] * auth["seconds"] <= 288 * 3600,
        "authorization",
    )
    if label == recovery.INITIAL:
        require(
            sha(permit) == "882b1227ebbc759fce702fe4e9e53eeb932296ca493abd45a83ac281c1c636ef"
            and job == recovery.FIRST_JOB
            and index["code"] == recovery.FIRST_CODE
            and auth["ranks"] == 24
            and index["expected"] == len(rows)
            and sorted(set(rows) - index["sites"].keys()) == index["missing"],
            "initial allocation",
        )
    else:
        require(
            label == recovery.FOLLOW
            and follow == (job, sha(permit))
            and auth["first_job"] == recovery.FIRST_JOB
            and auth["prior"] == [recovery.INITIAL]
            and auth["ranks"] == 12
            and auth["per_node"] == 4
            and auth["seconds"] == 10800
            and 0 < auth["used"] <= 24 * 37800,
            "supplement allocation",
        )
    require(
        {e["rank"] for e in index["receipts"]} | set(index["failed_ranks"]) == set(range(auth["ranks"])),
        "missing rank acknowledgement",
    )
    proof = audit_members(folder, rows, index, job, alerts)
    require(proof["readers"] == auth["ranks"], "incomplete reader coverage")
    return index, auth, sha(raw), proof


def water_evidence(rows, prior):
    alerts = {}
    counts = Counter()
    for role in PUBLIC:
        source = prior / role / "alerts.tsv"
        require(ar.digest(source) == ALERT_SHA[role], "changed water evidence")
        with source.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                key = r["site"]
                require(rows[key]["role"] == role, "alert role")
                counts[key] += 1
                alerts.setdefault(key, set()).add(1961 + 5 * ((int(r["year"]) - 1961) // 5))
    require(all(counts[s] == row["warnings"] for s, row in rows.items()), "water totals")
    return alerts


def audit(folder, deploy, prior, dest):
    rows = public_rows(deploy / "master.json")
    alerts = water_evidence(rows, prior)
    index, _, digest, proof = checked_batch(folder, deploy, rows, alerts)
    sites = index["sites"]
    summary = dict(
        **ar.BIND,
        job=index["job"],
        kind=index["kind"],
        code=index["code"],
        root=index["root"],
        index_sha256=digest,
        fit_authorized=False,
        independent_certified=False,
        **proof,
        complete=not (index["missing"] or index["errors"] or index["failed_ranks"]) and len(sites) == len(rows),
        expected=len(rows),
        missing=sorted(set(rows) - sites.keys()),
        errors=index["errors"],
        failed_ranks=index["failed_ranks"],
    )
    summarize(dest, rows, sites, summary)


def summarize(dest, rows, sites, summary):
    summary["public"] = group_counts(list(sites.values()))
    for role in PUBLIC:
        summary[role] = group_counts([r for r in sites.values() if r["role"] == role])
    station_rows, window_rows = [], []
    for key, row in rows.items():
        common = dict(
            site=key,
            historical_role=row["role"],
            usda=row["njsc"],
            prior_363=row["previous"],
            fit_authorized=False,
            independent_certified=False,
            strict_water=row["strict_water"],
        )
        r = sites.get(key)
        windows = r["windows"] if r else []
        n = sum(w["eligible"] for w in windows)
        reasons = sorted({k for w in windows for k in w["reasons"]})
        if not r:
            reasons = ["worker_error" if key in summary["errors"] else "missing_receipt"]
        station_rows.append(
            dict(
                **common,
                status="complete" if r else "unverified",
                technical=bool(r and r["technical"]),
                collector=r["code"] if r else "",
                job=r["job"] if r else "",
                windows=len(windows),
                eligible=n,
                restricted=len(windows) - n,
                reasons="|".join(reasons),
                path=r["path"] if r else "",
                sha256=r["sha256"] if r else "",
                bytes=r["bytes"] if r else 0,
            )
        )
        for w in windows:
            window_rows.append(
                dict(
                    site=key,
                    historical_role=row["role"],
                    first=w["first"],
                    last=w["last"],
                    before=w["before"],
                    after=w["after"],
                    technical=w["technical"],
                    eligible=w["eligible"],
                    fit_authorized=False,
                    strict_water=w["strict_water"],
                    **w["flags"],
                    reasons="|".join(w["reasons"]),
                    receipt=w["receipt"],
                )
            )
    dest.mkdir()
    ar.write(dest / "sites.tsv", table(station_rows))
    if window_rows:
        ar.write(dest / "windows.tsv", table(window_rows))
    ar.write(dest / "audit.json", ar.encode(summary))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    audit(*(Path(s).resolve() for s in sys.argv[1:]))
