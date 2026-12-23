"""Summarize only the 84 Teacher50 training-side paper parameter configurations.

The published roster determines scope. The aggregate calibration table supplies
the selected deck IDs; only those stations' run.def files are opened. This is
static input metadata, not a model or a parameter-response calculation.
"""

import argparse
import csv
import io
import math
import os
from pathlib import Path
from statistics import median

from .parameter_inventory import PARAMETERS, arm_rank, numeric, original_deck, read_deck
from .teacher50_inventory import PRIORITIES, candidate_sites, load_inventory

HERE = Path(__file__).parent
TABLE = HERE / "TEACHER50_PARAMETER_COVERAGE.tsv"
PAPER_DECKS = Path("reference/OUT/orc_calibrate_250919_sen/arg2_1.0")
PAPER_TABLE = Path("fortran_run_scripts/paper_250919/tab_res_cali.csv")
# Published precision from PARAMETER_MAP.md section 1. These are empirical
# calibration bounds, not the physical admission limits. Unchanged coordinates
# of stations in the original calibration set are necessarily inside.
BOUNDS = (
    (20.0181, 70.0),
    (0.0000011, 0.3),
    (0.1000685, 0.4),
    (5.00234, 100.0),
    (2.30357, 5.87049),
)
LOWER_ROUNDING = (0.00005, 0.00000005, 0.00000005, 0.000005, 0.000005)
FIELDS = (
    "group",
    "axis",
    "n_sites",
    "n_distinct_base",
    "calibration_min",
    "calibration_max",
    "base_min",
    "base_median",
    "base_max",
    "base_span_fraction",
    "old_arm_min",
    "old_arm_max",
    "old_arm_below_calibration",
    "old_arm_above_calibration",
    "sites_with_any_outside_arm",
    "max_arjv_link_abs_error",
    "site_arm_count_outside",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_selected_parameters(root, sites):
    """Read the requested sites from the common table and their exact decks."""
    sites = set(sites)
    rows = {}
    with (root / PAPER_TABLE).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            site = row["Igrid"]
            if site not in sites:
                continue
            require(site not in rows, f"duplicate calibration row: {site}")
            require(row["Iite"].isdigit() and row["Isim"].isdigit(), f"invalid run designation: {site}")
            deck = read_deck(original_deck(root / PAPER_DECKS, row))
            actual = tuple(numeric(deck, key) for key in PARAMETERS)
            expected = tuple(float(row[f"p{k}"]) for k in range(2, 6))
            require(all(x is not None and math.isfinite(x) and x > 0 for x in actual), f"invalid parameters: {site}")
            require(
                all(math.isclose(a, b, abs_tol=1e-10, rel_tol=0) for a, b in zip(actual[:4], expected, strict=True)),
                f"paper calibration and deck mismatch: {site}",
            )
            require(abs(actual[4] - (100 / actual[0] + 0.875)) <= 1e-10, f"ARJV mismatch: {site}")
            rows[site] = actual
    require(set(rows) == sites, "missing calibration rows")
    return rows


def old_multipliers():
    """Read the frozen fit-arm literals from the existing parameter inventory."""
    design = arm_rank(HERE)["train"]
    require(design["arms"] == ["base", "vc90", "vc110", "slow_minus", "slow_plus"], "training arm design changed")
    return tuple(tuple(1 + x for x in row) + (1.0,) for row in design["matrix"])


def fmt(value):
    return format(value, ".15g")


def summary(group, sites, values, multipliers):
    base = [values[site] for site in sites]
    trials = [[tuple(x * m for x, m in zip(row, arm, strict=True)) for arm in multipliers] for row in base]
    result = []
    for i, (axis, (lower, upper)) in enumerate(zip(PARAMETERS, BOUNDS, strict=True)):
        original = [row[i] for row in base]
        arm_values = [arm[i] for row in trials for arm in row]
        changed = [[arm[i] for arm in row if arm[i] != original[j]] for j, row in enumerate(trials)]
        require(
            all(abs(x - lower) > LOWER_ROUNDING[i] for row in changed for x in row),
            f"ambiguous perturbed lower bound at published precision: {group}, {axis}",
        )
        out_site = sum(any(not lower <= x <= upper for x in row) for row in changed)
        below = sum(x < lower for row in changed for x in row)
        above = sum(x > upper for row in changed for x in row)
        result.append(
            dict(
                group=group,
                axis=axis,
                n_sites=len(sites),
                n_distinct_base=len(set(original)),
                calibration_min=fmt(lower),
                calibration_max=fmt(upper),
                base_min=fmt(min(original)),
                base_median=fmt(median(original)),
                base_max=fmt(max(original)),
                base_span_fraction=fmt((max(original) - min(original)) / (upper - lower)),
                old_arm_min=fmt(min(arm_values)),
                old_arm_max=fmt(max(arm_values)),
                old_arm_below_calibration=below,
                old_arm_above_calibration=above,
                sites_with_any_outside_arm=out_site,
                site_arm_count_outside=below + above,
                max_arjv_link_abs_error=(
                    fmt(max(abs(row[4] - (100 / row[0] + 0.875)) for row in base)) if i == 4 else ""
                ),
            )
        )

    def outside(arm, original):
        return any(x != b and not lo <= x <= hi for x, b, (lo, hi) in zip(arm, original, BOUNDS, strict=True))

    result.append(
        dict(
            group=group,
            axis="ANY_AXIS",
            n_sites=len(sites),
            sites_with_any_outside_arm=sum(
                any(outside(arm, original) for arm in row) for row, original in zip(trials, base, strict=True)
            ),
            site_arm_count_outside=sum(
                outside(arm, original) for row, original in zip(trials, base, strict=True) for arm in row
            ),
        )
    )
    return result


def generate(root):
    inventory = load_inventory()
    all_sites = candidate_sites(inventory)
    admitted = candidate_sites(inventory, priority=PRIORITIES[0]) + candidate_sites(inventory, priority=PRIORITIES[1])
    additional = candidate_sites(inventory, priority=PRIORITIES[2])
    require(
        len(admitted) == 58
        and len(additional) == 26
        and len(all_sites) == 84
        and set(admitted).isdisjoint(additional)
        and set(all_sites) == set(admitted) | set(additional),
        "unexpected training-side station scope",
    )
    values = read_selected_parameters(root, all_sites)
    multipliers = old_multipliers()
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for name, sites in (("admitted58", admitted), ("additional26", additional), ("candidate84", all_sites)):
        writer.writerows(summary(name, sites, values, multipliers))
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ORCHIDEE_REPO_ROOT", "E:/ORCHIDEE-MAN-JAX")))
    parser.add_argument("--write", action="store_true", help="create the new coverage TSV")
    args = parser.parse_args()
    rendered = generate(args.root)
    if args.write:
        with TABLE.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(rendered)
    else:
        require(TABLE.read_text(encoding="utf8") == rendered, "published coverage table mismatch")
    print("checked parameter coverage for 58 admitted and 26 additional training-side candidates")


if __name__ == "__main__":
    main()
