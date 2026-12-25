"""Audit published static proposal metadata only; never approve or select sites."""

import argparse
import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE / "MULTISOIL_ROSTER.tsv"
SHA256 = "efe8709e5af39cbaf26173df7b58233a4236b16bd3577cc6ebed566f5f42e8c3"
FIELDS = (
    "site",
    "longitude",
    "latitude",
    "block_lon_index",
    "block_lat_index",
    "block_roles",
    "historical_role",
    "c108_history",
    "static_status",
    "candidate_split",
    "basis",
    "njsc",
    "default_soil",
    "rain_mm_yr_1961",
    "tmean_C_1961",
    "cold_or_snow_1961",
)


def load():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("published roster changed")
    with io.StringIO(raw.decode("utf-8")) as f:
        return [{k: r[k] for k in FIELDS} for r in csv.DictReader(f, delimiter="\t")]


def block(r):
    return int(r["longitude"]) // 10, int(r["latitude"]) // 10


def neighbors(lon, lat):
    return {
        ((lon + dx + 180) % 360 - 180, lat + dy)
        for dx in (-2, 0, 2)
        for dy in (-2, 0, 2)
        if (dx or dy) and -90 < lat + dy < 90
    }


def summarize(rows):
    points = {(int(r["longitude"]), int(r["latitude"])): r for r in rows}
    if len(points) != 669:
        raise ValueError("duplicate coordinates or incomplete roster")
    groups = defaultdict(list)
    for r in rows:
        key = block(r)
        if key != (int(r["block_lon_index"]), int(r["block_lat_index"])):
            raise ValueError("block index mismatch")
        groups[key].append(r)
    result = []
    for (x, y), group in sorted(groups.items()):
        identities = {(r["candidate_split"], r["basis"], r["block_roles"]) for r in group}
        if len(identities) != 1:
            raise ValueError("mixed block")
        split, basis, roles = identities.pop()
        adjacent = same = 0
        for r in group:
            p = int(r["longitude"]), int(r["latitude"])
            near = [
                points[q]
                for q in neighbors(*p)
                if q in points and points[q]["candidate_split"] == "train" and block(points[q]) != (x, y)
            ]
            adjacent += bool(near)
            same += any(n["njsc"] == r["njsc"] for n in near)
        soil = Counter(r["njsc"] for r in group)
        result.append(
            dict(
                block_lon=x,
                block_lat=y,
                split=split,
                basis=basis,
                old_roles=roles,
                sites=len(group),
                old_pure_train=int(roles == "train"),
                western_gap=sum(int(r["longitude"]) < -120 for r in group),
                early_pilot=sum(r["c108_history"] == "early_pilot_not_rolling" for r in group),
                static_only_texture=sum(r["static_status"] == "not_screened" for r in group),
                **{f"soil_{n}": soil[str(n)] for n in (1, 2, 3, 4, 5, 7)},
                default_soil=sum(int(r["default_soil"]) for r in group),
                low_rain_35=sum(float(r["rain_mm_yr_1961"]) < 500 for r in group),
                high_rain_35=sum(float(r["rain_mm_yr_1961"]) > 3000 for r in group),
                cold_snow_35=sum(int(r["cold_or_snow_1961"]) for r in group),
                adjacent_train=adjacent,
                adjacent_same_soil_train=same,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="unused file or omit to verify the published table")
    args = parser.parse_args()
    blocks = summarize(load())
    with io.StringIO(newline="") as f:
        w = csv.DictWriter(f, fieldnames=blocks[0], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(blocks)
        raw = f.getvalue().encode("utf-8")
    if args.out is not None:
        with args.out.open("xb") as stream:
            stream.write(raw)
    elif (HERE / "EXPAND_BLOCKS.tsv").read_bytes() != raw:
        raise ValueError("published block audit changed")
    for split in ("train", "dev", "test"):
        group = [r for r in blocks if r["split"] == split]
        print(
            split,
            "blocks",
            len(group),
            "sites",
            sum(r["sites"] for r in group),
            "pure",
            sum(r["sites"] for r in group if r["old_pure_train"]),
            "adjacent",
            sum(r["adjacent_train"] for r in group),
            "same-soil",
            sum(r["adjacent_same_soil_train"] for r in group),
        )
    for basis in sorted({r["basis"] for r in blocks if r["split"] == "train"}):
        group = [r for r in blocks if r["split"] == "train" and r["basis"] == basis]
        print("train basis", basis, len(group), sum(r["sites"] for r in group))


if __name__ == "__main__":
    main()
