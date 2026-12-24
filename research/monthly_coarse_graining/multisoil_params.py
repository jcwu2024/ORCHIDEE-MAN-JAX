"""D5 common file formats. Use multisoil_params_v2 for the current plan.

This module only reads roster metadata and writes a compact TSV plan. It never
opens station decks, forcing, physical outputs, or model checkpoints.
"""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = (
    "site",
    "longitude",
    "latitude",
    "block_lon_index",
    "block_lat_index",
    "block_roles",
    "historical_role",
    "reference_njsc",
    "njsc",
    "candidate_split",
    "static",
    "base",
    "perturb",
    "full50",
)
PLAN_FIELDS = (
    "site",
    "candidate_split",
    "njsc",
    "longitude_sector",
    "latitude_band",
    "sample_role",
    "arm",
    "vcmax25_mult",
    "maint_resp_slope_c_mult",
    "alloc_min_mult",
    "residence_time_mult",
    "arjv_mode",
    "years",
    "reuse_status",
    "notes",
)
AXES = (
    ("vcmax25", "vcmax25_mult", 1.10),
    ("maint_resp_slope_c", "maint_resp_slope_c_mult", 1.15),
    ("alloc_min", "alloc_min_mult", 1.10),
    ("residence_time", "residence_time_mult", 1.10),
)


def read_roster(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"roster columns differ: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 669 or len({r["site"] for r in rows}) != len(rows):
        raise ValueError("roster must contain 669 unique sites")
    return rows


def write_plan(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_compact_roster(path: Path, rows: list[dict[str, str]]) -> None:
    """Write only the 14 approved site/split/status columns to the result area."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS} for row in rows)
