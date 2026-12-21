"""Reproduce planning scenarios from published training-only receipts; no simulations."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

# See BATCH_TEACHER_BUDGET.md for provenance, scope and uncertainty.
FRESH_BASE_CPU = ((1914.55 + 2.50 + 109.33 + 0.23 + 716.62 + 5.23) / 6, 691 + 36 + 229)
LABEL24_CPU = ((2156.44 + 1.28) / 6, 646.31)
FRESH24_BYTES = (375_198_847, 404_513_164)
LABEL24_BYTES = (280_685_716, 325_808_809)
FRESH_FILES = (36, 42)


def row(name, fresh, old, years):
    """Full restart per arm; old sites reuse only admitted weather/case/control."""
    if fresh < 0 or old < 0 or years not in (24, 48):
        raise ValueError("invalid duration or size")
    label_factor = (1, 1) if years == 24 else (1, 2)
    cpu_low = fresh * FRESH_BASE_CPU[0] + (fresh + old) * LABEL24_CPU[0] * label_factor[0]
    cpu_high = fresh * FRESH_BASE_CPU[1] + (fresh + old) * LABEL24_CPU[1] * label_factor[1]
    if years == 24:
        byte_low = fresh * FRESH24_BYTES[0] + old * LABEL24_BYTES[0]
        byte_high = fresh * FRESH24_BYTES[1] + old * LABEL24_BYTES[1]
    else:
        # Fresh totals already contain one 24-year label set. Add another;
        # existing sites need complete new 48-year labels, not a delta.
        byte_low = fresh * (FRESH24_BYTES[0] + LABEL24_BYTES[0]) + old * 2 * LABEL24_BYTES[0]
        byte_high = fresh * (FRESH24_BYTES[1] + LABEL24_BYTES[1]) + old * 2 * LABEL24_BYTES[1]
    return dict(
        scenario=name,
        fresh_sites=fresh,
        existing_control_sites=old,
        label_years=years,
        attempted_arms=5 * (fresh + old),
        new_controls=fresh,
        cpu_hours_low=round(cpu_low / 3600, 3),
        cpu_hours_high=round(cpu_high / 3600, 3),
        source_days=(48 * fresh + years * 5 * (fresh + old)) * 365,
        cny_ideal_low=round(cpu_low / 3600 * 0.05, 3),
        cny_ideal_high=round(cpu_high / 3600 * 0.05, 3),
        bytes_low=byte_low,
        bytes_high=byte_high,
        files_low=fresh * FRESH_FILES[0] + old * 5,
        files_high=fresh * FRESH_FILES[1] + old * 6,
    )


def scenarios():
    return [
        row("pilot_4_new_24", 4, 0, 24),
        row("next_12_new_24", 12, 0, 24),
        row("remaining_32_new_24", 32, 0, 24),
        row("all_48_new_24", 48, 0, 24),
        row("existing_8_to_48", 0, 8, 48),
        row("all_56_to_48_direct", 48, 8, 48),
        row("all_56_to_48_after_24", 0, 56, 48),
    ]


def inventory(catalog):
    """Only the previously approved training catalog is in scope."""
    training = catalog / "catalog/training.tsv"
    history = catalog / "long_ext/long-ext.json"
    for path, digest in (
        (training, "081dce59bb6f30b717c110ca8d818020347678afb816a6575751a1eb0582d238"),
        (history, "007281550060e3abff9e7f4eee7131dc6d864710b0955b425e0af30a8d7b5008"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("changed training record")
    with training.open(encoding="utf8") as fp:
        records = list(csv.DictReader(fp, delimiter="\t"))
    keys = {(r["site"], r["arm"], int(r["years"])) for r in records}
    short = {s for s, _, y in keys if y == 6}
    long = {s for s, _, y in keys if y == 24}
    excluded = {"249.0-111.0", "083.0-113.0"}
    arms = {"base", "vc90", "vc110", "slow_minus", "slow_plus"}
    expected = {(s, a, y) for y, stations in [(6, short), (24, long)] for s in stations for a in arms}
    if not (
        len(keys) == len(records) == 330
        and keys == expected
        and len(short) == 58
        and len(long) == 8
        and long | excluded <= short
        and not long & excluded
    ):
        raise ValueError("training windows or treatment roster")
    return len(short - long - excluded)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalog", type=Path)
    args = cli.parse_args()
    rows = scenarios()
    if args.catalog is not None and inventory(args.catalog) != rows[3]["fresh_sites"]:
        raise ValueError("candidate count")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
