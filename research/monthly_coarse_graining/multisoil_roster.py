"""Build a proposal from public input maps and published metadata. Never authorize production."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from .teacher50_inventory import load_inventory, require

HERE = Path(__file__).parent
ROSTER = HERE / "MULTISOIL_ROSTER.tsv"
ROSTER_HASH = "efe8709e5af39cbaf26173df7b58233a4236b16bd3577cc6ebed566f5f42e8c3"
PERIODS = ((1961, 1995), (1996, 2010))
TEXTURES = {1, 2, 3, 4, 5, 7}


def read_table(path):
    with path.open("r", encoding="utf8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def soil_map(data, rows):
    from jax_orchidee.driver.static import (
        aggregate_2d_overlap,
        paper_single_point_grid_geometry,
        slowproc_soilt_from_explicit_overlap,
    )

    points = np.array([(int(r["latitude"]), int(r["longitude"])) for r in rows])
    resolution = np.vstack([paper_single_point_grid_geometry(p[None, :])[0] for p in points])
    with Dataset(data / "INPUTDIR_ZZ/test.nc") as src:
        lon, lat, texture, density, ph, poor = [
            np.ma.filled(src[name][:], np.nan).astype(float).T
            for name in ("nav_lon", "nav_lat", "soiltext", "soilbd", "soil_ph", "poor_soils")
        ]
    indices, area = aggregate_2d_overlap(points, resolution, lon, lat, texture > 1e-8)
    fields = slowproc_soilt_from_explicit_overlap(texture, density, ph, poor, indices, area, soil_classif="usda")
    result = []
    for i, row in enumerate(rows):
        njsc = int(fields["njsc"][i])
        require(njsc in TEXTURES, f"unrepresented texture {row['site']}")
        require(not row["reference_njsc"] or njsc == int(row["reference_njsc"]), f"map mismatch {row['site']}")
        result.append(dict(site=row["site"], njsc=njsc, default_soil=int(fields["used_default"][i])))
    return result


def climate(data, rows, first, last):
    """Source six-hour samples only, no local-time or half-hour interpolation."""
    lon = np.array([int(row["longitude"]) for row in rows])
    lat = np.array([int(row["latitude"]) for row in rows])
    jj, ii = (89 - lat) // 2, (lon + 179) // 2
    size = len(rows)
    tsum = np.zeros(size)
    rain = np.zeros(size)
    tmin = np.full(size, np.inf)
    snow = np.zeros(size, dtype=bool)
    for year in range(first, last + 1):
        with Dataset(data / "forcing" / f"cruncep_twodeg_{year}.nc") as src:
            require(np.array_equal(src["nav_lon"][:][jj, ii], lon), "forcing longitude")
            require(np.array_equal(src["nav_lat"][:][jj, ii], lat), "forcing latitude")

            def sample(name):
                var = src[name]
                values = np.ma.filled(var[:][:, jj, ii], np.nan).astype(float)
                require(values.shape == (1460, size) and np.isfinite(values).all(), name)
                require(np.max(np.abs(values)) < 1e5, f"missing {name}")
                return values

            air = sample("Tair")
            tsum += air.mean(axis=0)
            tmin = np.minimum(tmin, air.min(axis=0))
            rain += sample("Rainf").sum(axis=0) * 21600
            snow |= sample("Snowf").any(axis=0)
    n = last - first + 1
    return [
        {
            "site": row["site"],
            f"tmean_C_{first}": round(tsum[i] / n - 273.15, 4),
            f"rain_mm_yr_{first}": round(rain[i] / n, 3),
            f"tmin_K_{first}": round(tmin[i], 6),
            f"snow_{first}": int(snow[i]),
            f"cold_or_snow_{first}": int(snow[i] or tmin[i] <= 273.15),
        }
        for i, row in enumerate(rows)
    ]


def inputs(data, out):
    rows = load_inventory()
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "map.tsv", soil_map(data, rows))
    for first, last in PERIODS:
        write_table(out / f"climate_{first}.tsv", climate(data, rows, first, last))


# Retain the historical 20 blocks containing USDA2, except two carrying
# early pilots. Add southern American and African blocks and the northern
# extreme. Other reserved blocks can change role only after explicit review.
ADDITIONS = {(-8, -1), (-5, -3), (-4, -1), (2, -4), (3, -4), (13, 3)}
DEV_FAILURES = {"163.0-101.0": "plant_1986", "229.0-117.0": "forcing"}
GROWTH_SHORT = {"253.0-105.0", "305.0-083.0", "287.0-109.0", "285.0-083.0"}


def block(row):
    return int(row["block_lon_index"]), int(row["block_lat_index"])


def proposal(rows):
    blocks = defaultdict(list)
    for row in rows:
        blocks[block(row)].append(row)
    splits = {}
    for key, group in blocks.items():
        roles = group[0]["block_roles"]
        require(all(r["block_roles"] == roles for r in group), "ambiguous block")
        if roles == "reserved":
            old = any(r["static_status"] == "static_pass" for r in group)
            pilot = any(r["c108_history"] == "early_pilot_not_rolling" for r in group)
            if pilot:
                splits[key] = ("train", "pilot_overlap")
            elif old:
                splits[key] = ("test", "original_reserve")
            elif key in ADDITIONS:
                splits[key] = ("test", "supplement")
            else:
                splits[key] = ("train", "other_reserve")
        elif roles.startswith("validation") or roles == "early_exclusion":
            splits[key] = ("dev", roles)
        else:
            require(roles.split("|")[0] in {"train", "confirm", "test"}, roles)
            splits[key] = ("train", roles)
    return splits


def admission(row, receipts):
    """Prior 1961 cold trajectories only. No outcomes feed the proposed split."""
    site = row["site"]
    base = perturb = full = "untested"
    source = detail = ""
    if site in receipts:
        receipt = receipts[site]
        source = "TEACHER_BULK_SITES.tsv"
        if receipt["base"] == "5":
            base = perturb = full = "pass"
        else:
            require(receipt["base"] == "0" and receipt["failed"] in {"input", "physical"}, site)
            base = full = "failed"
            detail = f"{receipt['failed']}_{receipt['year']}"
    elif row["historical_role"] == "development":
        source = "GROWTH_DEV_RESULTS.md"
        detail = DEV_FAILURES.get(site, "")
        base = "failed" if detail else "pass"
        if detail:
            full = "failed"
    return dict(base=base, perturb=perturb, full50=full, reason=detail, source=source)


def join(rows, other):
    require([r["site"] for r in other] == [r["site"] for r in rows], "input order")
    for row, item in zip(rows, other, strict=True):
        require(row.keys() & item.keys() == {"site"}, "duplicate columns")
        row.update(item)


def build(out):
    inventory = load_inventory()
    splits = proposal(inventory)
    receipts = {r["site"]: r for r in read_table(HERE / "TEACHER_BULK_SITES.tsv")}
    require(len(receipts) == 84 and set(receipts) == {r["site"] for r in inventory if r["priority"]}, "D3 scope")
    require(
        {r["site"] for r in inventory if r["historical_role"] == "development"}
        == {
            "003.0-077.0",
            "163.0-101.0",
            "229.0-117.0",
            "237.0-069.0",
            "259.0-097.0",
            "261.0-095.0",
            "321.0-075.0",
            "339.0-097.0",
        },
        "growth dev scope",
    )
    rows = []
    for old in inventory:
        split, basis = splits[block(old)]
        site = old["site"]
        row = {
            name: old[name]
            for name in (
                "site",
                "longitude",
                "latitude",
                "block_lon_index",
                "block_lat_index",
                "block_roles",
                "historical_role",
                "c108_history",
                "static_status",
                "reference_njsc",
                "static_reason",
            )
        }
        row.update(
            static="texture_only" if old["static_status"] == "not_screened" else "pass",
            candidate_split=split,
            basis=basis,
            historical_short=str(int(site in GROWTH_SHORT)),
            **admission(old, receipts),
        )
        rows.append(row)
    join(rows, read_table(out / "map.tsv"))
    for first, _ in PERIODS:
        join(rows, read_table(out / f"climate_{first}.tsv"))
    return validate(rows)


def validate(rows):
    inventory = load_inventory()
    require(len(rows) == len(inventory), "roster size")
    splits = proposal(inventory)
    for row, old in zip(rows, inventory, strict=True):
        require(row["site"] == old["site"] and block(row) == block(old), "identity")
        require(row["candidate_split"] == splits[block(row)][0], "candidate split")
        if row["candidate_split"] == "test":
            require(row["block_roles"] == "reserved" and row["base"] == "untested", "test exposure")
        require(int(row["njsc"]) in TEXTURES, "texture")
        if old["reference_njsc"]:
            require(int(row["njsc"]) == int(old["reference_njsc"]), "historical soil mismatch")
        require(not int(row["default_soil"]) or row["njsc"] == "2", "soil default")
    require(Counter(r["candidate_split"] for r in rows) == {"train": 451, "dev": 68, "test": 150}, "split counts")
    return rows


def load_roster(path=ROSTER):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ROSTER_HASH, "changed proposal")
    return validate(read_table(path))


def describe(group):
    """Published weather coverage is descriptive and never a normalization table."""
    counts = {
        name: dict(sorted(Counter(r[name] for r in group).items()))
        for name in ("njsc", "default_soil", "static", "base", "perturb", "full50", "basis", "block_roles")
    }
    periods = {}
    for first, last in PERIODS:
        rain = np.asarray([float(r[f"rain_mm_yr_{first}"]) for r in group])
        temp = np.asarray([float(r[f"tmean_C_{first}"]) for r in group])
        periods[f"{first}-{last}"] = dict(
            rain_mm_yr_range=[float(rain.min()), float(rain.max())],
            tmean_C_range=[float(temp.min()), float(temp.max())],
            rain_under_500=int(sum(rain < 500)),
            rain_over_3000=int(sum(rain > 3000)),
            cold_or_snow=sum(int(r[f"cold_or_snow_{first}"]) for r in group),
        )
    return dict(
        sites=len(group),
        blocks=len({block(r) for r in group}),
        western_gap=sum(int(r["longitude"]) < -120 for r in group),
        northern=sum(int(r["latitude"]) > 0 for r in group),
        absolute_lat_over20=sum(abs(int(r["latitude"])) > 20 for r in group),
        warning_any=sum(any(int(r[f"cold_or_snow_{first}"]) for first, _ in PERIODS) for r in group),
        climate=periods,
        **counts,
    )


def summary(rows):
    groups = {"all": rows}
    for field in ("candidate_split", "static_status", "basis"):
        for value in sorted({r[field] for r in rows}):
            groups[f"{field}/{value}"] = [r for r in rows if r[field] == value]
    original = {block(r) for r in rows if r["block_roles"] == "reserved" and r["static_status"] == "static_pass"}
    groups["old_reserve20"] = [r for r in rows if block(r) in original]
    groups["outside_screen_16"] = [r for r in rows if r["c108_history"] == "early_pilot_not_rolling"]
    return {key: describe(group) for key, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="public data root; omit to reuse input summaries")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.data is not None:
        inputs(args.data, args.out)
    rows = build(args.out)
    require(rows == load_roster(), "published roster differs")
    write_table(args.out / ROSTER.name, rows)
    with (args.out / "summary.json").open("x", encoding="utf8") as stream:
        json.dump(summary(rows), stream, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
