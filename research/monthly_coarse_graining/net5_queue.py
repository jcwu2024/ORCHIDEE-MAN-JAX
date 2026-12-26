"""Read-only expansion preflight. Print metadata and costs, never start jobs or edit admissions."""

import argparse
import csv
import io
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

from . import net5_inventory as inv
from .net5_inventory import need

LANES = ("legacy_review", "new_pair")
# Each pair is a cumulative count. Include the 14 D7 stations once, never reissue them as work.
CUTS = ((24, 24), (43, 43), (70, 61))
CLIMATE = ("air_C", "tmin_K", "rain_mm")
GIB = 2**30


def priority(stations):
    """Balance soil/source quotas in each queue, then cover blocks and climate within soil."""
    selected = [x for x in stations if x["role"].startswith("ready_")]
    rest = {k: [x for x in stations if x["role"] == k] for k in LANES}
    need(tuple(map(len, rest.values())) == CUTS[-1] and len(selected) == 14, "queue membership")
    need(len(set(x["site"] for x in stations)) == len(stations), "duplicate candidate")
    eligible = selected + rest[LANES[0]] + rest[LANES[1]]
    need(
        all(
            x["usda"] in (2, 3, 5, 7)
            and not x["alert35"]
            and not x["alert15"]
            and x["site"] not in inv.HOLDOUT_DIAGNOSTIC
            for x in eligible
        ),
        "unresolved candidate",
    )

    def feature(x):
        return x["air_C"], x["tmin_K"], math.log1p(x["rain_mm"])

    values = {x["site"]: feature(x) for x in eligible}
    width = [max(v) - min(v) for v in zip(*values.values(), strict=True)]
    need(all(math.isfinite(w) and w > 0 for w in width), "climate coverage")

    def distance(x, y):
        a, b = values[x["site"]], values[y["site"]]
        return sum(((u - v) / w) ** 2 for u, v, w in zip(a, b, width, strict=True))

    def strata(x):
        return x["usda"], x["default"]

    total = {k: Counter(map(strata, v)) for k, v in rest.items()}
    chosen = {k: Counter() for k in LANES}
    source_count = Counter()
    tasks = []
    while any(rest.values()):
        for k, lane in enumerate(LANES):
            pool = rest[lane]
            if not pool:
                continue
            n = source_count[lane] + 1
            order = next(i for i, pair in enumerate(CUTS, 1) if pair[k] >= n)

            def rank(x):
                st = strata(x)
                gap = total[lane][st] * n - chosen[lane][st] * total[lane].total()
                same = [y for y in selected if y["usda"] == x["usda"]]
                fresh = all(y["block"] != x["block"] for y in selected)
                fresh_soil = all(y["block"] != x["block"] for y in same)
                nearest = min(distance(x, y) for y in same)
                return -gap, not fresh, not fresh_soil, -nearest, x["site"]

            x = min(pool, key=rank)
            facts = rank(x)
            pool.remove(x)
            selected.append(x)
            chosen[lane][strata(x)] += 1
            source_count[lane] += 1
            tasks.append(
                dict(
                    batch=f"B{order:02}",
                    rank=len(tasks) + 1,
                    lane_rank=n,
                    task=lane,
                    site=x["site"],
                    usda=x["usda"],
                    default=x["default"],
                    block=x["block"],
                    air_C=x["air_C"],
                    rain_mm=x["rain_mm"],
                    tmin_K=x["tmin_K"],
                    new_block=int(not facts[1]),
                    new_soil_block=int(not facts[2]),
                    scenario="space50",
                    start=1961,
                    last=2010,
                    arm="base",
                    arjv="fixed_at_base",
                    approval="pending",
                    run_enabled=0,
                )
            )
    return tasks


def coverage(stations, tasks):
    def selected(rows):
        return [x for x in rows if x["role"].startswith("ready_")]

    groups = {"pure": stations, "D7": selected(stations)}
    groups.update({lane: [x for x in stations if x["role"] == lane] for lane in LANES})
    for i, cut in enumerate(CUTS, 1):
        batch = f"B{i:02}"
        current = {x["site"] for x in tasks if x["batch"] == batch}
        all_sites = {x["site"] for x in tasks if x["batch"] <= batch}
        groups[batch] = [x for x in stations if x["site"] in current]
        groups["through_" + batch] = selected(stations) + [x for x in stations if x["site"] in all_sites]
        need(len(groups["through_" + batch]) == 14 + sum(cut), "cumulative batch")
    for role in sorted({x["role"] for x in stations} - set(groups)):
        groups[role] = [x for x in stations if x["role"] == role]
    rows = []
    for name, items in groups.items():
        rain = [x["rain_mm"] for x in items]
        row = dict(
            group=name,
            stations=len(items),
            blocks=len({x["block"] for x in items}),
            soil_blocks=len({(x["usda"], x["block"]) for x in items}),
            defaults=sum(x["default"] for x in items),
            north=sum(x["lat"] > 0 for x in items),
            west180_120=sum(x["lon"] < -120 for x in items),
            cold_snow=sum(x["alert35"] or x["alert15"] for x in items),
            dry_lt1000=sum(y < 1000 for y in rain),
            wet_ge3000=sum(y >= 3000 for y in rain),
        )
        for soil in (1, 2, 3, 4, 5, 7):
            row[f"usda{soil}"] = sum(x["usda"] == soil for x in items)
        for k in CLIMATE:
            for label, fn in (("min", min), ("max", max)):
                row[k + "_" + label] = fn(x[k] for x in items)
        rows.append(row)
    return rows


def samples():
    """D7 raw nominal costs, one site at a time, excluding fits and other sites' nominal checks."""
    runs = inv.d7table("RUNS")
    bundles = inv.d7table("STORAGE")
    sites = sorted(set(x["site"] for x in bundles))
    need(len(sites) == 8, "D7 production denominator")
    data = []
    for site in sites:
        r = [x for x in runs if x["site"] == site]
        b = [x for x in bundles if x["site"] == site]
        need(
            Counter(x["stage"] for x in r)
            == Counter("input physical labels control cache native pairs nominal archive archive".split())
            and sorted(x["part"] for x in b) == ["data", "reference"],
            "cost stages",
        )
        (native,) = [x for x in r if x["stage"] == "native"]
        (core,) = [x for x in b if x["part"] == "data"]
        need(
            sum(int(x["bytes"]) for x in r if x["stage"] not in ("nominal", "archive"))
            == sum(int(x["payload"]) for x in b),
            "N archive scope",
        )
        data.append(
            dict(
                site=site,
                cpu_h=sum(float(x["cpu_s"]) for x in r) / 3600,
                native_h=float(native["cpu_s"]) / 3600,
                remaining_h=sum(
                    float(x["cpu_s"]) for x in r if x["stage"] not in ("input", "physical", "labels", "control")
                )
                / 3600,
                wall_h=sum(float(x["wall_s"]) for x in r) / 3600,
                wait_h=float(native["wait_s"]) / 3600,
                peak_mib=max(float(x["peak_mib"]) for x in r),
                E_bytes=sum(int(x["bytes"]) for x in r),
                E_files=sum(int(x["files"]) for x in r),
                N_bytes=sum(int(x["disk_bytes"]) for x in b),
                N_files=sum(int(x["disk_files"]) for x in b),
                members=sum(int(x["files"]) for x in b),
                cache_bytes=int(core["bytes_2010"]),
                cache_files=int(core["files_2010"]),
            )
        )
    return data


def costs(data):
    def avg(field):
        return mean(x[field] for x in data)

    # 100 fresh pairs is a unit budget, not a request for 100 new training sites.
    scenarios = (
        ("one_fresh", 0, 1),
        ("B01_new", 0, 24),
        ("B01_cache", 24, 0),
        ("B01_total", 24, 24),
        ("target100", 43, 43),
        ("all_queued", 70, 61),
        ("100_fresh_equivalent", 0, 100),
    )
    rows = []
    for name, cached, new in scenarios:
        n = cached + new
        row = dict(
            scope=name,
            legacy=cached,
            new=new,
            sites=n,
            paired_years=50 * n,
            cpu_h=n * avg("cpu_h"),
            native_h=n * avg("native_h"),
            if_reusable_h=new * avg("cpu_h") + cached * avg("remaining_h"),
            serial_h=n * avg("wall_h"),
            serial_no_native_wait_h=n * (avg("wall_h") - avg("wait_h")),
            two_lane_ideal_h=n * avg("wall_h") / 2,
            peak_single_mib=max(x["peak_mib"] for x in data),
        )
        for k in ("E_bytes", "E_files", "N_bytes", "N_files", "members", "cache_bytes", "cache_files"):
            row[k] = math.ceil(n * avg(k))
            if k.endswith("bytes"):
                row[k + "_at_observed_max"] = n * max(x[k] for x in data)
        rows.append(row)
    return rows


def tables(root):
    stations, caches = inv.inspect(root)
    queue = priority(stations)
    hits = {x["site"]: x for x in caches if x["primary"]}
    for x in queue:
        hit = hits.get(x["site"])
        need(bool(hit) == (x["task"] == "legacy_review"), "misassigned reuse")
        x["expected_source"] = hit["seal"] if hit else ""
        x["current_tree"] = inv.TREE
        x["required"] = (
            "legacy_identity_and_reader" if hit else "new_cold_input"
        ) + "|native50|labels15|budget|archive"
    sample = samples()
    return dict(
        ROSTER=stations,
        CACHE=caches,
        QUEUE=queue,
        COVERAGE=coverage(stations, queue),
        SAMPLE=sample,
        COST=costs(sample),
    )


def encode(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def headroom(e_free, n_free, sample, count):
    """Conservative byte check for one batch. No quota, reader or physical admission implied."""
    e_high = count * max(row["E_bytes"] for row in sample)
    n_high = count * max(row["N_bytes"] for row in sample)
    return dict(
        sites=count,
        E_stage_bytes=e_high,
        N_stage_bytes=n_high,
        E_after_bytes=e_free - e_high,
        E_above_runtime_gate=e_free - e_high > 88 * GIB,
        N_fits=None if n_free is None else n_free > n_high,
        native_prelaunch_free_GiB=dict(physical=16, commit=18),
        quota_entries_checked=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--batch", choices=("B01", "B02", "B03"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="match tracked tables byte for byte")
    action.add_argument("--publish", type=int, choices=range(1, 10), help="only create a new named local report")
    args = parser.parse_args()
    root = args.root.resolve()
    data = tables(root)
    files = {f"NET5_{k}.tsv": encode(v) for k, v in data.items()}
    if args.check:
        for name, raw in files.items():
            inv.checked(inv.HERE / name, inv.sha(raw))
    free = shutil.disk_usage(root).free
    report = dict(
        action="metadata_only",
        production=False,
        timestamp=datetime.now().astimezone().isoformat(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=inv.HERE).strip(),
        command=sys.argv,
        sources={s: inv.sha((inv.HERE / s).read_bytes()) for s in ("net5_queue.py", "net5_inventory.py")},
        dependencies=dict(
            geography=inv.ROSTER,
            history=inv.STATIC,
            core=inv.CORE,
            teacher_release=inv.D3_RELEASE,
            joint=inv.D7_MANIFEST,
        ),
        E_free=free,
        N_free=None,
        roles=Counter(x["role"] for x in data["ROSTER"]),
        tables={k: inv.sha(v) for k, v in files.items()},
    )
    if args.archive_root:
        report["N_free"] = shutil.disk_usage(args.archive_root).free
    report["space"] = {
        name: headroom(free, report["N_free"], data["SAMPLE"], n)
        for name, n in Counter(x["batch"] for x in data["QUEUE"]).items()
    }
    if args.batch:
        batch = [x for x in data["QUEUE"] if x["batch"] == args.batch]
        report["batch"] = dict(name=args.batch, station_count=len(batch), rows=batch)
    if args.publish:
        path = root / inv.CAMPAIGN / f"supply-{args.publish:02}"
        need(path.resolve().parent == root / inv.CAMPAIGN and free > 88 * GIB, "output root or reserve")
        path.mkdir(parents=True, exist_ok=False)
        for name, raw in files.items():
            with (path / name).open("xb") as f:
                f.write(raw)
        with (path / "snapshot.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
