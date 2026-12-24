"""Static v2 parameter plans: independent signs and held-out joint patterns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path

from .multisoil_params import AXES, read_roster, write_compact_roster, write_plan

HELDOUT_PATTERNS = {"+-+-", "-+-+", "+--+", "-++-"}
ALL_PATTERNS = tuple("".join(p) for p in itertools.product("+-", repeat=4))
TRAIN_PATTERNS = tuple(p for p in ALL_PATTERNS if p not in HELDOUT_PATTERNS)


def candidates(rows):
    return [r for r in rows if r["candidate_split"] == "train" and r["static"] in {"pass", "texture_only"}]


def stratum(row):
    lon = float(row["longitude"])
    sector = min(5, int((lon + 180.0) // 60.0))
    band = "south" if float(row["latitude"]) < 0 else "north"
    return row["njsc"], sector, band


def sign_map(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[stratum(row)].append(row)
    result = {}
    for axis, _, _ in AXES:
        global_imbalance = 0
        keys = sorted(
            buckets,
            key=lambda key: hashlib.sha256(f"multisoil-params-v2|axis-order|{axis}|{key}".encode("ascii")).hexdigest(),
        )
        for key in keys:
            members = buckets[key]
            tag = f"multisoil-params-v2|{key[0]}|{key[1]}|{key[2]}|{axis}|"
            ordered = sorted(members, key=lambda r: hashlib.sha256((tag + r["site"]).encode("ascii")).hexdigest())
            tie_sign = 1 if int(hashlib.sha256((tag + "start").encode("ascii")).hexdigest()[:8], 16) % 2 == 0 else -1
            if len(ordered) % 2:
                plus_imbalance = global_imbalance + tie_sign
                minus_imbalance = global_imbalance - tie_sign
                start_sign = tie_sign if abs(plus_imbalance) <= abs(minus_imbalance) else -tie_sign
                global_imbalance += start_sign
            else:
                start_sign = tie_sign
            for rank, row in enumerate(ordered):
                result.setdefault(row["site"], {})[axis] = start_sign if rank % 2 == 0 else -start_sign
    return result


def _common(row, role, arjv="fixed_at_base"):
    key = stratum(row)
    return {
        "site": row["site"],
        "candidate_split": "train",
        "njsc": row["njsc"],
        "longitude_sector": str(key[1]),
        "latitude_band": key[2],
        "sample_role": role,
        "arjv_mode": arjv,
        "years": "1961-2010",
        "reuse_status": "identity_check_required",
        "notes": "planned_only; own_1961_cold_start; physical_admission_pending",
    }


def _base_multipliers():
    return {field: "1" for _, field, _ in AXES}


def _factor(axis_index, sign):
    magnitude = AXES[axis_index][2]
    return f"{(magnitude if sign > 0 else 2.0 - magnitude):.2f}"


def build_core(rows):
    pool = candidates(rows)
    signs = sign_map(pool)
    result = []
    for row in pool:
        common = _common(row, "core_training")
        result.append(dict(common, arm="base", **_base_multipliers()))
        for i, (axis, field, _) in enumerate(AXES):
            mult = _base_multipliers()
            sign = signs[row["site"]][axis]
            mult[field] = _factor(i, sign)
            result.append(
                dict(
                    common,
                    arm=f"{axis}_{'plus' if sign > 0 else 'minus'}",
                    **mult,
                    notes=f"single_axis; axis={axis}; sign={sign:+d}",
                )
            )
    return result


def representative_sites(rows):
    buckets = defaultdict(list)
    for row in candidates(rows):
        buckets[stratum(row)].append(row)
    picked = []
    for key, members in sorted(buckets.items()):
        if len(members) >= 5:
            picked.append(
                min(
                    members,
                    key=lambda r: hashlib.sha256(f"multisoil-param-rep-v1|{r['site']}".encode("ascii")).hexdigest(),
                )
            )
    return picked


def build_supplemental(rows):
    result = {"opposite_single": [], "joint_train": [], "joint_holdout": [], "arjv_linked": []}
    core_signs = sign_map(candidates(rows))
    for row in representative_sites(rows):
        for i, (axis, field, _) in enumerate(AXES):
            sign = -core_signs[row["site"]][axis]
            suffix = "plus" if sign > 0 else "minus"
            mult = _base_multipliers()
            mult[field] = _factor(i, sign)
            result["opposite_single"].append(
                dict(
                    _common(row, "opposite_single"),
                    arm=f"{axis}_{suffix}",
                    **mult,
                    notes="missing_sign_complementing_core_axis",
                )
            )
        for pattern in ALL_PATTERNS:
            mult = {
                field: _factor(i, 1 if sign == "+" else -1)
                for i, (_, field, _) in enumerate(AXES)
                for sign in (pattern[i],)
            }
            role = "joint_training" if pattern in TRAIN_PATTERNS else "unseen_combo_validation"
            result["joint_train" if role == "joint_training" else "joint_holdout"].append(
                dict(
                    _common(row, role),
                    arm=f"joint_{pattern}",
                    **mult,
                    notes=(
                        "4d_joint_train_pattern"
                        if role == "joint_training"
                        else "held_out_from_training_and_normalization"
                    ),
                )
            )
        for sign, suffix in ((-1, "minus"), (1, "plus")):
            result["arjv_linked"].append(
                dict(
                    _common(row, "arjv_linked", "linked_to_preserve_jmax25_ref"),
                    arm=f"vcmax25_{suffix}_linked_arjv",
                    vcmax25_mult=_factor(0, sign),
                    maint_resp_slope_c_mult="1",
                    alloc_min_mult="1",
                    residence_time_mult="1",
                    notes="VCMAX_and_ARJV_linked_to_hold_Jmax25_ref",
                )
            )
    return result


def balance_rows(rows):
    pool = candidates(rows)
    signs = sign_map(pool)
    grouped = defaultdict(list)
    grouped[("ALL", "ALL", "ALL")].extend(pool)
    for row in pool:
        grouped[stratum(row)].append(row)
    out = []
    for key, members in sorted(grouped.items()):
        for axis, _, _ in AXES:
            vals = [signs[r["site"]][axis] for r in members]
            plus, minus = vals.count(1), vals.count(-1)
            out.append(
                {
                    "row_type": "axis",
                    "stratum": "/".join(map(str, key)),
                    "axis": axis,
                    "n_sites": str(len(members)),
                    "plus": str(plus),
                    "minus": str(minus),
                    "imbalance": str(plus - minus),
                    "note": "singleton" if len(members) == 1 else "",
                }
            )
        for i in range(4):
            for j in range(i + 1, 4):
                a, b = AXES[i][0], AXES[j][0]
                products = [signs[r["site"]][a] * signs[r["site"]][b] for r in members]
                corr = sum(products) / len(products)
                out.append(
                    {
                        "row_type": "pair_correlation",
                        "stratum": "/".join(map(str, key)),
                        "axis": f"{a}:{b}",
                        "n_sites": str(len(members)),
                        "plus": "",
                        "minus": "",
                        "imbalance": f"{corr:.6f}",
                        "note": "sign_product_mean; small_groups_are_noisy",
                    }
                )
    return out


def write_balance(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("row_type", "stratum", "axis", "n_sites", "plus", "minus", "imbalance", "note")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def legacy_overlap(rows, core, supplements, design_path):
    """Count exact parameter-vector overlaps with the public historical arms."""
    with design_path.open("r", encoding="utf-8-sig", newline="") as stream:
        design = list(csv.DictReader(stream, delimiter="\t"))
    extra_sites = {r["site"] for r in design if r["extra"] == "1"}
    old_sites = {r["site"] for r in rows if r["full50"] == "pass"}
    if len(old_sites) != 78 or len(extra_sites) != 20 or not extra_sites <= old_sites:
        raise ValueError(f"historical roster mismatch: full50={len(old_sites)} extra={len(extra_sites)}")
    old = defaultdict(list)

    def arm(vc, resp, alloc, residence):
        return tuple(round(float(x), 8) for x in (vc, resp, alloc, residence))

    base = arm(1, 1, 1, 1)
    for site in old_sites:
        old[site].extend(
            (base, arm(0.90, 1, 1, 1), arm(1.10, 1, 1, 1), arm(1, 0.85, 0.90, 0.90), arm(1, 1.15, 1.10, 1.10))
        )
    for site in extra_sites:
        old[site].extend((arm(1, 0.85, 1, 1), arm(1, 1.15, 1, 1), arm(1, 1, 0.90, 1), arm(1, 1, 1.10, 1)))

    def overlap_details(plans):
        new = defaultdict(set)
        for row in plans:
            vec = tuple(
                round(float(row[f]), 8)
                for f in ("vcmax25_mult", "maint_resp_slope_c_mult", "alloc_min_mult", "residence_time_mult")
            )
            new[row["site"]].add((vec, row["arjv_mode"]))
        hits = {
            site: sum((vec, "fixed_at_base") in new.get(site, set()) for vec in vectors)
            for site, vectors in old.items()
        }
        return sum(hits.values()), sum(count > 0 for count in hits.values())

    core_count, matched_sites = overlap_details(core)
    supplement_counts = {name: overlap_details(plans)[0] for name, plans in supplements.items()}
    all_plans = [*core, *(row for plans in supplements.values() for row in plans)]
    matched, matched_sites = overlap_details(all_plans)
    old_count = sum(map(len, old.values()))
    return [
        {"metric": "old_rows", "value": str(old_count), "interpretation": "78x5 plus 20x4"},
        {
            "metric": "core_parameter_vector_overlaps",
            "value": str(core_count),
            "interpretation": "base, one VCMAX sign per site, and 20-site independent C/ALLOC arms",
        },
        {
            "metric": "opposite_single_overlaps",
            "value": str(supplement_counts["opposite_single"]),
            "interpretation": "only additional exact old vectors from missing signs",
        },
        {
            "metric": "joint_train_overlaps",
            "value": str(supplement_counts["joint_train"]),
            "interpretation": "all four axes nonbase; no matching legacy vector expected",
        },
        {
            "metric": "joint_holdout_overlaps",
            "value": str(supplement_counts["joint_holdout"]),
            "interpretation": "held-out four-axis vectors; no matching legacy vector expected",
        },
        {
            "metric": "arjv_linked_overlaps",
            "value": str(supplement_counts["arjv_linked"]),
            "interpretation": "linked ARJV semantics are distinct",
        },
        {
            "metric": "candidate_site_arm_vector_overlaps",
            "value": str(matched),
            "interpretation": "exact parameter vectors among planned rows; upper bound only",
        },
        {
            "metric": "unmatched_old_rows",
            "value": str(old_count - matched),
            "interpretation": "includes legacy coupled slow arms",
        },
        {
            "metric": "sites_with_any_overlap",
            "value": str(matched_sites),
            "interpretation": "site count; requires full artifact identity audit",
        },
    ]


def unique_plan_key(row):
    return (row["site"], *(round(float(row[field]), 8) for _, field, _ in AXES), row["arjv_mode"])


def validate_plan_uniqueness(core, supplements):
    rows = [*core, *(row for plans in supplements.values() for row in plans)]
    keys = [unique_plan_key(row) for row in rows]
    seen = set()
    for key in keys:
        if key in seen:
            raise ValueError(f"duplicate site/parameter/ARJV plan key: {key}")
        seen.add(key)
    return len(keys)


def joint_history_rows():
    legacy_vectors = {
        (1.0, 1.0, 1.0, 1.0),
        (0.90, 1.0, 1.0, 1.0),
        (1.10, 1.0, 1.0, 1.0),
        (1.0, 0.85, 0.90, 0.90),
        (1.0, 1.15, 1.10, 1.10),
        (1.0, 0.85, 1.0, 1.0),
        (1.0, 1.15, 1.0, 1.0),
        (1.0, 1.0, 0.90, 1.0),
        (1.0, 1.0, 1.10, 1.0),
    }
    rows = []
    for pattern in ALL_PATTERNS:
        role = "joint_training" if pattern in TRAIN_PATTERNS else "unseen_combo_validation"
        multipliers = tuple(_factor(i, 1 if sign == "+" else -1) for i, sign in enumerate(pattern))
        vector = tuple(round(float(value), 8) for value in multipliers)
        exposed = vector in legacy_vectors
        rows.append(
            {
                "pattern": pattern,
                "role": role,
                "vcmax25_mult": multipliers[0],
                "maint_resp_slope_c_mult": multipliers[1],
                "alloc_min_mult": multipliers[2],
                "residence_time_mult": multipliers[3],
                "exact_historical_470_exposure": "yes" if exposed else "no",
                "reason": (
                    "matches a legacy 470 parameter vector"
                    if exposed
                    else "no exact legacy vector; slow_minus/plus keep VCMAX25 at base"
                ),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = read_roster(args.roster)
    out = args.out_dir
    core = build_core(rows)
    extras = build_supplemental(rows)
    total = validate_plan_uniqueness(core, extras)
    if len(core) != 2255 or total != 2871:
        raise ValueError("unexpected D5 candidate counts")
    out.mkdir(parents=True, exist_ok=False)
    write_compact_roster(out / "roster.tsv", rows)
    write_plan(out / "core_plan.tsv", core)
    for name, values in extras.items():
        write_plan(out / f"{name}.tsv", values)
    write_balance(out / "balance.tsv", balance_rows(rows))
    overlap = legacy_overlap(rows, core, extras, Path(__file__).parent / "TEACHER_BULK_DESIGN.tsv")
    with (out / "legacy_overlap.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("metric", "value", "interpretation"), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(overlap)
    history = joint_history_rows()
    with (out / "joint_history.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(history[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    print(f"unique_plan_keys={total}")
    for name, values in [("core", core), *extras.items()]:
        digest = hashlib.sha256(
            (out / f"{name}_plan.tsv" if name == "core" else out / f"{name}.tsv").read_bytes()
        ).hexdigest()
        print(f"{name}_rows={len(values)} sha256={digest}")
    print(
        f"representatives={len(representative_sites(rows))} train_patterns={len(TRAIN_PATTERNS)} "
        f"holdout_patterns={len(HELDOUT_PATTERNS)}"
    )


if __name__ == "__main__":
    main()
