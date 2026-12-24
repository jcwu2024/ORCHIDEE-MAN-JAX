"""D5 cost scenarios for a proposed (unapproved) population. Reads only published static or pilot summaries."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path

from . import multisoil_common as common
from . import multisoil_roster as roster
from .delivery_capture import sha, verify

GIB = 2**30
MARGIN = 1.20
BATCH_LIMIT = 16
RESERVE = 60 * GIB
WORK = 20 * GIB
N_RESERVE = 100 * GIB
REFERENCE_AVAILABLE = 262_000_000_000
STAGES = ("input", "physical", "labels", "control", "cache")


def bounds(raw, cache, available, remote):
    """Two producing/caching batches and one extra raw restore. No deletion action."""
    verify(raw > 0 and cache > 0 and available >= 0 and remote >= 0, "invalid capacity")
    hot = ceil(MARGIN * (3 * raw + 2 * cache))
    local = max(0, available - RESERVE - WORK) // hot
    cold = ceil(MARGIN * (raw + cache))
    archive = max(0, remote - N_RESERVE) // cold
    count = min(BATCH_LIMIT, local, archive)
    return dict(
        free_E_B=available,
        free_N_B=remote,
        local_reserve_B=RESERVE,
        scratch_B=WORK,
        n_reserve_B=N_RESERVE,
        raw_peak_B=raw,
        cache_peak_B=cache,
        multiplier=MARGIN,
        per_concurrent_slot_B=hot,
        per_archive_slot_B=cold,
        e_capacity_sites_per_batch=local,
        n_capacity_one_batch=archive,
        rolling_limit=count,
        max_planned_hot_B=count * hot,
        min_remaining_E_B=available - count * hot - WORK,
    )


def weighted(rows, proposal):
    lookup = {int(r["usda"]): r for r in rows}
    verify(len(lookup) == len(rows) == 6 and {r["site"]: int(r["usda"]) for r in rows} == common.SITES, "six pilots")
    candidates = [r for r in proposal if r["candidate_split"] == "train"]
    by_class = Counter(int(r["njsc"]) for r in candidates)
    verify(sum(by_class.values()) == 451 and by_class.keys() == lookup.keys(), "proposed training denominator")
    return [(r, lookup[int(r["njsc"])]) for r in candidates]


def stages(rows):
    lookup = {}
    for r in rows:
        key = r["stage"].rsplit("-", 1)[0]
        if key in STAGES:
            verify((r["site"], key) not in lookup, "one launch per station and stage")
            lookup[r["site"], key] = r
    verify(set(lookup) == {(site, k) for site in common.SITES for k in STAGES}, "stage coverage")
    return lookup


def scenarios(pilots, runs, proposal, free_e, free_n):
    sample = weighted(pilots, proposal)
    jobs = stages(runs)
    cpu = {k: sum(float(jobs[r["site"], k]["cpu_s"]) for _, r in sample) / 3600 for k in STAGES}

    def total(key, cast=int):
        return sum(cast(row[key]) for _, row in sample)

    raw, cache = total("raw_bytes"), total("cache_bytes")
    capacity = bounds(
        max(int(r["raw_bytes"]) for r in pilots), max(int(r["cache_bytes"]) for r in pilots), free_e, free_n
    )
    verify(abs(sum(cpu.values()) - total("core_cpu_s", float) / 3600) < 1e-6, "time accounting")
    n = len(sample)
    b = capacity["rolling_limit"]
    plan = {
        "status": "scenario_only_no_submission_or_permission",
        "sites": n,
        "core_arms": n * 5,
        "texture_counts": dict(sorted(Counter(r["njsc"] for r, _ in sample).items())),
        "reserve_rule": capacity,
        "batches": ceil(n / b) if b else None,
        "estimated_raw_B": raw,
        "estimated_cache_B": cache,
        "estimated_cache_35_payload_B": total("cache35_payload"),
        "estimated_cache_shared_payload_B": total("cache_shared"),
        "estimated_source_files": total("source_files"),
        "estimated_source_dirs": total("source_dirs"),
        "estimated_cache_files": total("cache_files"),
        "n_fits_all_including_cache_and_margin": free_n >= N_RESERVE + ceil(MARGIN * (raw + cache)),
        "e_fits_all_caches_and_margin_without_roll": free_e >= RESERVE + WORK + ceil(MARGIN * cache),
        "local_core_h": cpu,
        "local_total_core_h": sum(cpu.values()),
        "local_elapsed_sum_h": total("core_wall_s", float) / 3600,
        "local_lower_bound_h_by_workers": {str(k): sum(cpu.values()) / k for k in (1, 4, 8, 16)},
        "pack_verify_restore_sum_h": {k: total(k, float) / 3600 for k in ("pack_s", "verify_s", "restore_s")},
    }
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=roster.HERE)
    p.add_argument("--free-e", type=int, default=REFERENCE_AVAILABLE, help="available bytes")
    p.add_argument("--free-n", type=int, required=True, help="available bytes")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files = [a.tables / f"MULTISOIL_{k}.tsv" for k in ("PILOT", "RUNS")]
    plan = scenarios(*(roster.read_table(f) for f in files), roster.load_roster(), a.free_e, a.free_n)
    plan["sources"] = {p.name: sha(p.read_bytes()) for p in [*files, roster.ROSTER]}
    with a.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(plan, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
