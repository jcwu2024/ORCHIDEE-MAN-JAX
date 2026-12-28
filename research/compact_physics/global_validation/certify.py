"""Cross-check the final regional tables, transport, rank claims and paid allocation.

The analysis is read-only except for new append-only tables in the requested
directory. It cannot run the model, register a teacher, submit or cancel jobs.
"""

import argparse
import csv
import gzip
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import quota
from . import archive, budget, evidence, ledger, oracle, synthesis
from . import inventory as inv

A, B = evidence.INITIAL, evidence.RECOVERY
MATCHED = "b183f176ac1b61d6d75a0dfb7d6b0d0103e217cda1b14fef87313efacaa7c1f8"
MEASURE = "e0086a0675e01a90615dc0e7e650bdc316953b80a9823fc796c4c9908e54cda3"
TYPES = ("completed", "physical_exit", "forcing_excluded", "task_error", "audit_failed")


def table(raw):
    return list(csv.DictReader(raw.decode("utf-8-sig").splitlines(), delimiter="\t"))


def keyed(rows):
    out = {r["site"]: r for r in rows}
    verify(len(out) == len(rows), "duplicate site")
    return out


def validate_years(r, x):
    """Check all four temporal projections using the deliverable columns, including missingness."""
    s = r["site"]
    verify(
        len(x) == 50
        and all(
            t["site"] == s
            and t["role"] == r["role"]
            and int(t["year"]) == i + 1961
            and int(t["clock"]) == (i + 1) * 17520
            for i, t in enumerate(x)
        ),
        "incorrect station-year sequence",
    )
    live = r["integrated"] == "True"
    tags = dict(compact=live, paper=True, full=bool(r["full_source"]), C108=r["role"] != "test")

    def cols(tag, key, names, series=x):
        return np.array([[float(t[f"{tag}_{key}_{k}"]) for k in names] for t in series])

    paper = cols("paper", "mean", oracle.FIELDS)
    verify(np.isfinite(paper).all(), "paper means")
    for start, name in ((48, "end"), (49, "growth")):
        for i, t in enumerate(x):
            verify(
                all(bool(t[f"paper_{name}_{k}"]) == (i >= start) for k in synthesis.STOCK), "unsupported paper year-end"
            )
    paper_last = cols("paper", "end", synthesis.STOCK, x[-2:])
    np.testing.assert_array_equal(np.diff(paper_last, axis=0), cols("paper", "growth", synthesis.STOCK, x[-1:]))
    for tag, gate in (("compact", "paper_annual"), ("full", "paper_full_annual"), ("C108", "paper_C108")):
        exists = tags[tag]
        verify(exists == bool(r[gate]), "comparison boundary")
        if not exists:
            verify(not any(v for t in x for k, v in t.items() if k.startswith(tag + "_")), "fabricated year")
            continue
        means = cols(tag, "mean", oracle.FIELDS)
        stocks = cols(tag, "end", synthesis.STOCK)
        annual = cols(tag, "growth", synthesis.STOCK)
        verify(np.isfinite(stocks).all() and np.isfinite(means).all(), "missing value")
        prefix = np.vstack((np.zeros(2), stocks))
        np.testing.assert_array_equal(annual, np.diff(prefix, axis=0))
        np.testing.assert_array_equal(cols(tag, "rolling5", synthesis.STOCK, x[4:]), prefix[5:] - prefix[:-5])
        verify(not any(t[tag + "_rolling5_" + k] for t in x[:4] for k in synthesis.STOCK), "short five-year window")
        score = oracle.original_score(means, paper)
        verify(str(score["passed"]) == r[gate], "annual decision")
        if tag in ("full", "compact"):
            # Calendar sums and four history means can have different reduction order.
            totals = cols(tag, "total", synthesis.FLUX)
            np.testing.assert_allclose(totals / 365.0, means[:, 2:4], rtol=1.0e-12, atol=1.0e-13)
        if tag == "compact":
            verify(score["annual"] == int(r["paper_points"]) and score["series"] == int(r["paper_series"]), "counts")
            for i, k in enumerate(synthesis.STOCK):
                for a, value in (
                    ("end", stocks[-1, i]),
                    ("growth_2010", annual[-1, i]),
                    ("net_1996_2010", stocks[-1, i] - stocks[34, i]),
                    ("net49", stocks[-1, i] - stocks[0, i]),
                    ("paper_end_delta", stocks[-1, i] - paper_last[-1, i]),
                ):
                    verify(float(r[a + "_" + k]) == value, "station projection " + s + " " + a)
    return tuple(tag for tag, present in tags.items() if present)


def physical_rows(rows, plan, screen, items, final):
    verify(len(rows) == 669 and rows.keys() == plan["sites"].keys() == screen.keys(), "population")
    verify(Counter(r["role"] for r in rows.values()) == dict(train=451, dev=68, test=150), "roles")
    verify(Counter(r["route"] for r in rows.values()) == dict(new=602, reuse=21, forcing_excluded=46), "routing")
    counts = Counter()
    for s, r in rows.items():
        ref = plan["sites"][s]
        verify(
            r["role"] == ref["isolation"]
            and int(r["usda"]) == ref["njsc"]
            and int(r["latitude"]) == ref["latitude"]
            and int(r["longitude"]) == ref["longitude"],
            "station identity",
        )
        verify(
            all(r[k] == "False" for k in ("certified_50y_supervision", "training_authorized", "gradient_authorized")),
            "authorization",
        )
        if r["role"] == "test":
            verify(
                not any(
                    r[k]
                    for k in (
                        "reference_digest",
                        "reader_evidence",
                        "paper_C108",
                        "C108_host",
                        "full_source",
                        "old_train",
                    )
                ),
                "unexpected non-physical comparison",
            )
        if r["status"] == "forcing_excluded":
            verify(s not in items and "first_snow" in screen[s] and r["route"] == "forcing_excluded", "entry")
            verify(
                int(r["from_k"]) == min(screen[s].get(k, 876001) for k in ("first_air", "first_snow")), "first forcing"
            )
        elif s in items:
            v = items[s]
            verify(v["role"] == r["role"] and v["pin"] == r["compact_digest"] and v["status"] == r["status"], "receipt")
            if r["status"] == "completed":
                verify(
                    r["clock"] == "876000"
                    and r["plain_years"] == r["label_years"] == "50"
                    and r["switch_bitwise_values"] == "3275529"
                    and not r["first_reason"],
                    "instrumentation",
                )
                verify((r["full_fields"] == "10") == bool(r["full_strict"]), "strict eligibility")
                if r["full_strict"]:
                    ok = r["daily_ok"] == "True" and int(r["bad_full_boundary"]) == 0
                    verify(str(ok) == r["full_strict"], "strict recomputation")
                    aligned = r["same_jan_forcing"] == "True"
                    verify(
                        r["same_jan_forcing"] in ("False", "True")
                        and aligned == (int(r["first_day_failed_years"]) == 0)
                        and str(aligned) == r["same_input_pair"]
                        and str(ok and aligned) == r["simultaneous_strict"]
                        and str(aligned and r["d7_biomass"] == r["d7_processes"] == "True") == r["simultaneous_d7"],
                        "driver identity and output decision",
                    )
            elif r["status"] == "physical_exit":
                k = r["first_reason"]
                verify(k and int(r["from_k"]) <= int(r["to_k"]), "missing event")
                if k == "soil_at_or_below_zero":
                    verify(
                        not r["first_step"]
                        and int(r["to_k"]) - int(r["from_k"]) == 47
                        and float(r["stop_value"]) <= 273.15,
                        "profile interval",
                    )
                if k == "leaf_floor":
                    verify(
                        float(r["leaf_before"]) > 1e-8 >= float(r["leaf_after"]) > 0 and r["first_step"] == "48",
                        "leaf crossing",
                    )
            else:
                verify(r["status"] in ("task_error", "audit_failed") and r["error"], "unknown status")
        else:
            verify(not final, "station not read back")
        verify(
            (r["status"] == "completed") == bool(r["paper_annual"]) == (r["integrated"] == "True"),
            "incorrect completion",
        )
        counts[r["status"]] += 1
    if final:
        verify(set(counts) <= set(TYPES) and len(items) == 623, "unfinished")
    return counts


def summary_tables(batch, source, items, final):
    header = json.loads((source / "summary.json").read_bytes())
    verify(
        header["plan"] == inv.PLAN
        and header["candidate"] == inv.RC
        and header["final"] == final
        and not (header["train"] or header["release"] or header["assimilation"]),
        "header",
    )
    for name, pin in header["files"].items():
        inv.pinned(source / name, pin)
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    screen = json.loads(inv.pinned(batch / "review/screen-01.json", inv.SCREEN))
    rows = keyed(table((source / "stations-669.tsv").read_bytes()))
    counts = physical_rows(rows, plan, screen, items, final)
    verify(counts == header["decisions"]["status"], "tally")
    verify(
        keyed(table((source / "current-65.tsv").read_bytes())).keys()
        == {s for s, r in rows.items() if r["full_source"]},
        "current",
    )
    gaps = keyed(table((source / "reference-gaps.tsv").read_bytes()))
    verify(len(gaps) == 606 and gaps.keys() == {s for s, r in rows.items() if r["full_fields"] != "10"}, "gaps")
    stops = keyed(table((source / "boundaries.tsv").read_bytes()))
    verify(
        stops.keys()
        == {s for s, r in rows.items() if r["first_reason"] or r["status"] in ("task_error", "audit_failed")},
        "stops",
    )
    hits = Counter()
    for role in ledger.ROLES:
        series = table(gzip.decompress((source / (role + "-years.tsv.gz")).read_bytes()))
        years = defaultdict(list)
        for z in series:
            years[z["site"]].append(z)
        verify(years.keys() == {s for s, r in rows.items() if r["role"] == role}, "panel isolation")
        for s, x in years.items():
            hits.update(validate_years(rows[s], x))
    verify(hits == dict(paper=669, compact=counts["completed"], full=65, C108=519), "annual coverage")
    paired = batch / "review/pairs-02"
    description = json.loads(inv.pinned(paired / "events.json", MATCHED))
    for name, pin in description["files"].items():
        inv.pinned(paired / name, pin)
    pair = keyed(table((paired / "paired.tsv").read_bytes()))
    verify(pair.keys() == {s for s, t in rows.items() if t["has_current_pair"] == "True"}, "paired sites")
    for s, t in pair.items():
        v = rows[s]
        verify(
            t["trial"] == v["compact_digest"]
            and t["paired"] == v["pairs"]
            and t["zero"] == v["zero_flips"]
            and t["beyond"] == v["bad_full_boundary"]
            and t["n"] == v["full_fields"],
            "joint decision",
        )
    q = json.loads((source / "budget.json").read_bytes())
    verify(
        q["measurement"] == MEASURE
        and q["summary"] == sha((source / "summary.json").read_bytes())
        and not q["authorization"]
        and q["scopes"] == budget.budgets(json.loads(inv.pinned(batch / "review/scenarios.json", MEASURE)), source),
        "estimate replay",
    )
    inv.pinned(batch / "site" / header["source"], header["source_pin"])
    return (
        rows,
        header,
        dict(station_counts=dict(counts), station_years={k: 50 * v for k, v in hits.items()}, matches=len(pair)),
    )


def seconds(token):
    """Slurm TotalCPU: [days-][hours:]minutes:seconds[.fraction]."""
    verify(re.fullmatch(r"(?:\d+-)?(?:\d+:)?\d+:\d+(?:\.\d+)?", token), "Slurm time")
    d, _, tail = token.rpartition("-")
    parts = list(map(float, tail.split(":")))
    verify(parts[-1] < 60 and parts[-2] < 60, "unexpected elapsed format")
    return int(d or 0) * 86400 + sum(x * m for x, m in zip(reversed(parts), (1, 60, 3600)))


def accounting(raw, job):
    lines = [x.strip().split("|") for x in raw.splitlines()]

    def select(target):
        matches = [a for a in lines if a[0] == target and len(a) >= 8]
        verify(len(matches) == 1, "missing or repeated allocation " + target)
        # The original paired close records the same allocation in a second
        # seven-column sacct -X query with an unpopulated CPU total.
        for a in lines:
            if a[0] == target and len(a) < 8:
                verify(
                    target == A
                    and len(a) == 7
                    and a[:4] == matches[0][:4]
                    and a[5:] == matches[0][5:7]
                    and seconds(a[4]) == 0,
                    "inconsistent secondary accounting",
                )
        return matches[0]

    p = select(job)
    step = select(job + ".0")
    elapsed = int(p[2])
    n = int(p[3])
    if job == A:
        verify(p[1].startswith("CANCELLED") and elapsed == 3063 and n == 20, "first job")
    else:
        verify(
            job == B
            and n == 24
            and 0 < elapsed <= 23400
            and p[1] == step[1] == "COMPLETED"
            and p[6] == step[6] == "0:0",
            "recovery",
        )
    cost = elapsed * n / 3600
    return dict(
        job=job,
        seconds=elapsed,
        allocated_cpus=n,
        allocated_hours=cost,
        estimated_cny=cost * budget.PRICE,
        state=p[1],
        node=p[5],
        sacct_cpu=p[4],
        cpu_hours=seconds(p[4]) / 3600,
        max_rss_step=step[7],
        step_elapsed=int(step[2]),
        step_cpu=step[4],
    )


def read_cap(t, info):
    token = info["token"]
    data = t.extractfile("capacity-" + token + ".json").read()
    verify(sha(data) == token, "quota pin")
    record = json.loads(data)
    raw = t.extractfile("quota-" + record["raw_sha256"] + ".txt").read()
    # Replay the Linux receipt on Windows using the exact recorded POSIX path.
    # Never rewrite the raw bytes, the stored JSON or any observed field.
    remote = PurePosixPath(quota.RT.as_posix())
    command = (*quota.COMMAND[:-1], str(remote))
    verify(
        str(remote) == "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime" and list(command) == record["command"],
        "unexpected quota command",
    )
    with patch.multiple(quota, RT=remote, COMMAND=command):
        quota.authenticate(record, raw)
    for k, n in info["budget"].items():
        x = info["resources"][k]
        y = record[k]
        verify(
            all(x[key] == y[key] for key in ("soft", "hard", "used", "expires_epoch"))
            and n <= x["physical_available"]
            and (not y["hard"] or y["used"] + n <= y["hard"]),
            "capacity " + k,
        )
        if y["soft"] and y["used"] >= y["soft"]:
            verify((y["expires_epoch"] or 0) > record["observed_epoch"] + info["horizon"], "grace closed " + k)
    return record["observed_epoch"]


def starts(t, job, gate):
    n = 20 if job == A else 24
    proof = archive.PRIOR if job == A else evidence.GATE
    ranks = []
    for rank in range(n):
        r = json.loads(t.extractfile(f"operations/{job}-{rank:02d}.start").read())
        x = r["head"]
        verify(
            r["proof"] == proof
            and r["binding"] == gate["binding"]
            and x["job"] == job
            and x["rank"] == rank
            and x["command"][1] == "worker"
            and x["command"].count(proof) == 1,
            "rank identity",
        )
        cap = read_cap(t, x["quota"])
        ranks.append(
            dict(
                job=job,
                rank=rank,
                host=x["host"],
                cpu=x["cpu"],
                started=x["started"],
                quota_at=cap,
                quota=x["quota"]["token"],
            )
        )
    verify(len({(z["host"], z["cpu"]) for z in ranks}) == n, "duplicate CPU")
    if job == B:
        verify(sorted(Counter(z["host"] for z in ranks).values()) == [6] * 4, "worker shape")
    return ranks


def proof_of_work(batch, items, watch, path):
    proof = archive.fixed(batch, B, evidence.GATE)
    previous = archive.fixed(batch, A, archive.PRIOR)
    lines = inv.pinned(batch / "site" / watch["source"], watch["source_pin"]).decode("utf-8-sig")
    begin, ends, finished = ledger.watch(lines, proof["queue"])
    initial = batch / "seals" / (A + "-records.tar")
    inv.pinned(initial, evidence.OP_PIN)
    with tarfile.open(initial, "r:") as t:
        first = starts(t, A, previous)
    files = {}
    for job, stem in ((A, "records"), (B, "bindings"), (B, "records")):
        name = job + "-" + stem
        f = batch / "seals" / (name + ".tar")
        stamp = json.loads((batch / "site" / ("get-" + name + ".log")).read_bytes())
        verify(f.stat().st_size == stamp["Bytes"] and sha(f.read_bytes()) == stamp["SHA256"], "archive " + name)
        files[name] = stamp["SHA256"]
    with tarfile.open(batch / "seals" / (B + "-records.tar"), "r:") as t:
        recorded = t.extractfile("census-" + B + ".out").read().decode()
        public = [x.strip() for x in recorded.splitlines() if x.startswith(("BEGIN ", "END ", "FINISH "))]
        verify(
            public == [x.strip() for x in lines.splitlines() if x.startswith(("BEGIN ", "END ", "FINISH "))],
            "stale scheduler snapshot",
        )
        verify(sha(t.extractfile("ready.json").read()) == evidence.GATE, "work declaration")
        ranks = starts(t, B, proof)
        visited = set()
        for rank, r in enumerate(ranks):
            tail = json.loads(t.extractfile(f"operations/{B}-{rank:02d}.end").read())
            calls = tail["taken"]
            order = [[s, ends[s]] for s, v in begin.items() if v["rank"] == rank]
            verify(
                calls == order
                and tail["reason"] == finished[rank]
                and all(
                    items[s]["job"] == B
                    and items[s]["time"]["launch"] == r["host"]
                    and items[s]["time"]["rank"] == rank
                    and items[s]["status"] == st
                    for s, st in calls
                ),
                "rank transactions",
            )
            visited.update(s for s, _ in calls)
            r.update(through=tail["when"], peak_mib=tail["peak_mib"], n=len(calls), reason=tail["reason"])
        verify(
            visited == set(proof["queue"]) and visited.isdisjoint(proof["sealed"]) and len(visited) == 581,
            "resume partition",
        )
    verify(
        all(items[s]["job"] == A and items[s]["pin"] == proof["prior"][s]["pin"] for s in proof["sealed"]),
        "original seals",
    )
    verify(all(s in visited and items[s]["job"] == B for s in proof["recover"]), "missing recovery")
    charges = []
    for job, p in ((A, batch / "site/close-01.log"), (B, path)):
        stamp = accounting(p.read_text(encoding="utf-8-sig"), job)
        charges.append(dict(**stamp, pin=sha(p.read_bytes())))
    total = sum(row["estimated_cny"] for row in charges)
    verify(total <= proof["allocation"]["cny_ceiling"] <= 9, "over budget")
    return first + ranks, dict(
        operations=files,
        jobs=charges,
        estimated_total=total,
        price=budget.PRICE,
        bill=None,
        hours=sum(j["allocated_hours"] for j in charges),
        cpu_hours=sum(j["cpu_hours"] for j in charges),
        skips=len(proof["sealed"]),
        interrupted=len(proof["recover"]),
        new_recovery=len(visited) - len(proof["recover"]),
        recovered=dict(Counter(items[s]["status"] for s in proof["recover"])),
        reasons=dict(Counter(finished.values())),
    )


def archive_index(batch, items, links):
    """Rehash each tar once, never unpack the 600+ station directories to disk."""
    groups = defaultdict(set)
    for s, r in items.items():
        if r["scope"] == "census":
            groups[links[s]].add(s)
    obtained = []
    tmp = {}
    for stem, sites in sorted(groups.items()):
        path = batch / "seals" / (stem + ".tar")
        stamp = archive.transported(batch, path)
        role = archive.META.fullmatch(path.name).group(2)
        check = batch / "review/checked" / (stem + ".json")
        pin = json.loads(check.read_bytes())
        packet = json.loads(gzip.decompress(inv.pinned(check.with_suffix(".json.gz"), pin["pin"])))
        verify(packet["source"] == stamp and sites == packet["records"].keys(), "transport receipt")
        with tarfile.open(path, "r:") as f:
            parts = archive.contents(f, role)
            verify(parts.keys() == sites, "tar completeness")
            for site, files in parts.items():
                record = items[site]
                verify(set(files) == archive.REQUIRED and role == record["role"], "archive content")
                end = json.loads(f.extractfile(files["terminal.json"]).read())
                verify(
                    record["pin"] == end["pin"]
                    and record["bytes"] == files["evidence.zip"].size
                    and end["site"] == site
                    and record["status"] == end["status"],
                    "sealed metadata",
                )
                tmp[site] = dict(role=role, tar=path.name, member=files["evidence.zip"].name, pin=record["pin"])
        obtained.append(
            dict(
                file=path.name,
                role=role,
                sha256=stamp["SHA256"],
                n=len(sites),
                bytes=stamp["Bytes"],
                transport_s=stamp["Seconds"],
                checked=pin["pin"],
                readback_s=pin["time"],
                readback_cpu_s=pin["cpu"],
                peak_mib=pin["peak_or_rss_mib"],
            )
        )
    return obtained, tmp


def timing(s, r, m):
    t = r["time"]
    row = dict(
        site=s,
        job=r["job"],
        status=r["status"],
        host=t["launch"],
        rank=t["rank"],
        bytes=r["bytes"],
        rank_peak_to_date_MiB=t["peak"],
        **m,
    )
    for k in ("cpu_s", "wall_s"):
        prep = row["prep_" + k] = (t["prepare"] or {}).get(k, 0)
        total = row["total_" + k] = t["time"][k]
        stages = []
        for mode in ("plain", "labels"):
            for name in ("compile", "execute"):
                x = t[name].get(mode, {}).get(k, 0)
                stages.append(x)
                row[f"{mode}_{name}_{k}"] = x
        other = total - prep - sum(stages)
        verify(other >= -1.0e-4, "overlapping stage timers")
        row["remaining_" + k] = other
    return row


def summarize_times(records):
    result = {}
    for group, chosen in (
        ("first", lambda r: r["job"] == A),
        ("recovery", lambda r: r["job"] == B),
        ("new_50y", lambda r: r["status"] == "completed"),
        (
            "hot_recovery",
            lambda r: (
                r["job"] == B
                and r["status"] == "completed"
                and not (r["plain_compile_wall_s"] or r["labels_compile_wall_s"])
            ),
        ),
        ("physical_exit", lambda r: r["status"] == "physical_exit"),
    ):
        rows = [r for r in records if chosen(r)]
        if not rows:
            continue
        metrics = {}
        for key in rows[0]:
            if key.endswith(("_s", "_MiB", "bytes")):
                series = [r[key] for r in rows]
                metrics[key] = dict(**synthesis.quantiles(series), total=sum(series))
        result[group] = metrics
    return result


def run(batch, source, closing):
    items, links = evidence.read_all(batch)
    _, report, counts = summary_tables(batch, source, items, True)
    ranks, cost = proof_of_work(batch, items, report, closing)
    transports, members = archive_index(batch, items, links)
    verify(len(members) == 602 and sum(z["n"] for z in transports) == 602, "transport count")
    times = [timing(s, items[s], m) for s, m in sorted(members.items())]
    files = {}
    for name, x in (("ranks", ranks), ("transport", transports), ("cost-per-site", times)):
        files[name + ".tsv"] = evidence.write_once(source / (name + ".tsv"), ledger.table(x))
    result = dict(
        coverage=counts,
        cost=cost,
        timing=summarize_times(times),
        input=sha((source / "summary.json").read_bytes()),
        files=files,
        events=MATCHED,
        budget=sha((source / "budget.json").read_bytes()),
        archive_bytes=sum(r["bytes"] for r in transports),
        zip_bytes=sum(r["bytes"] for r in times),
        training=False,
        delivery=False,
    )
    print(evidence.write_once(source / "verified.json", ledger.dump(result)), counts, cost)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "source", "closing"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.batch, a.source, a.closing)
