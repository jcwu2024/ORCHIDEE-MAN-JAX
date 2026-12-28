"""Disjoint full-physics reference inventory. No launchers, paths to targets or model evaluation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import budget, certify, evidence, ledger
from . import inventory as inv

REVIEW = ("review_january", "review_control")
RETAINED = ("ten_available", *REVIEW)
STOPS = {
    "soil_at_or_below_zero": "soil_cold",
    "leaf_floor": "leaf",
    "soil_balance": "water",
}


def group(r):
    """Classification for costing only. Keep the independent population intact."""
    n = int(r["full_fields"])
    verify(n in (0, 6, 10) and (n != 10) == (r["needs_daily_state_10"] == "True"), "protocol")
    verify(r["needs_independent_half_hour"] == "True" and r["training_authorized"] == "False", "research only")
    review = r["cross_platform_review"] == "True"
    mismatch = r["needs_driver_resolution"] == "True"
    verify(not (review or mismatch) or (n == 10 and review), "input review is not an absent record")
    if r["role"] == "test":
        verify(n == 0 and not r["full_source"], "independent physics only")
        return "independent_physics"
    verify(r["role"] in ("train", "dev"), "unknown role")
    if n == 10:
        if mismatch:
            return "review_january"
        return "review_control" if review else "ten_available"
    if n == 6:
        return "six_only"
    if r["status"] == "forcing_excluded":
        return "snow"
    if r["status"] == "physical_exit":
        verify(r["first_reason"] in STOPS, "unexpected physical exit")
        return STOPS[r["first_reason"]]
    verify(r["status"] == "completed" and r["paper_annual"] in ("True", "False"), "unfinished")
    return "annual_conflict" if r["paper_annual"] == "False" else "annual_only"


def estimate(tag, rows, gauges):
    n = len(rows)
    n_gap = sum(r["need_daily"] for r in rows)
    daily = gauges["daily"]
    slots = 24
    costs = {}
    for k in ("p50", "p90"):
        q = budget.quote(n_gap, daily["sample"]["wall"][k] / 3600, slots)
        for name in ("allocated_core_hours", "cny", "ideal_hours"):
            costs[f"{k}_{name}"] = q[name]
    return dict(
        cohort=tag,
        n=n,
        train=sum(r["role"] == "train" for r in rows),
        dev=sum(r["role"] == "dev" for r in rows),
        independent=sum(r["role"] == "test" for r in rows),
        new_daily=n_gap,
        separate_input_reviews=sum(r["category"] in REVIEW for r in rows),
        **costs,
        daily_gib_p50=budget.size(n_gap, daily["counted_bytes"]["p50"]),
        daily_entries_unpacked=n_gap * daily["entries_per_site"],
        hh15_raw_gib=budget.size(n, gauges["windows"]["core"]),
        hh25_raw_gib=budget.size(n, gauges["windows"]["union"]),
    )


def run(batch, source):
    verified = json.loads((source / "verified.json").read_bytes())
    summary = json.loads(inv.pinned(source / "summary.json", verified["input"]))
    quote = json.loads(inv.pinned(source / "budget.json", verified["budget"]))
    verify(
        summary["plan"] == inv.PLAN
        and summary["final"]
        and not quote["authorization"]
        and quote["measurement"] == certify.MEASURE
        and quote["summary"] == verified["input"],
        "final estimates only",
    )
    gauges = json.loads(inv.pinned(batch / "review/scenarios.json", certify.MEASURE))
    data = inv.pinned(source / "stations-669.tsv", summary["files"]["stations-669.tsv"])
    stations = certify.keyed(certify.table(data))
    rows = []
    cohorts = defaultdict(list)
    for s, r in sorted(stations.items()):
        tag = group(r)
        x = dict(
            site=s,
            role=r["role"],
            category=tag,
            current_columns=int(r["full_fields"]),
            need_daily=tag not in RETAINED,
            need_independent_half_hour=True,
            authorized_to_run=False,
        )
        cohorts[tag].append(x)
        rows.append(x)
    gaps = {r["site"] for r in rows if r["need_daily"]}
    missing = inv.pinned(source / "reference-gaps.tsv", summary["files"]["reference-gaps.tsv"])
    verify(gaps == set(certify.keyed(certify.table(missing))) and len(gaps) == 606, "disjoint gaps")
    verify(Counter(x["role"] for x in rows if x["need_daily"]) == dict(train=406, dev=50, test=150), "roles")
    verify(
        len(rows) == 669
        and [len(cohorts[k]) for k in (*RETAINED, "six_only", "independent_physics")] == [56, 5, 2, 2, 150],
        "hold inventory",
    )
    groups = [estimate(k, v, gauges) for k, v in sorted(cohorts.items())]
    totals = estimate("total", rows, gauges)
    verify(sum(r["new_daily"] for r in groups) == totals["new_daily"] == len(gaps), "new daily")
    gap = quote["scopes"]["missing_ten"]["daily_scenarios"]["p50"]
    all_sites = quote["scopes"]["all"]
    verify(gap["cny"] == totals["p50_cny"], "reconcile cost")
    files = {}
    for filename, values in (("reference-scope.tsv", rows), ("reference-options.tsv", groups + [totals])):
        files[filename] = evidence.write_once(source / filename, ledger.table(values))
    result = dict(
        files=files,
        station_digest=sha(data),
        budget=verified["budget"],
        inputs=certify.MEASURE,
        mixed_cny_if_daily_reusable={
            k: gap["cny"] + all_sites[k]["cny"] for k in ("full_capture_if_cached", "full_capture_if_rebuilding")
        },
        potential_input_review_cny=quote["scopes"]["recheck_with_control"]["daily_scenarios"]["p50"]["cny"],
        price=budget.PRICE,
        ideal_parallelism=24,
        submission=False,
        teacher=False,
    )
    print(evidence.write_once(source / "reference-plan.json", ledger.dump(result)), totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.batch, a.source)
