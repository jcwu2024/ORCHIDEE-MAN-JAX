"""Read-only geographic diagnostics for the 10-degree proposal, with antimeridian wrap."""

from collections import defaultdict

from . import multisoil_roster as roster
from .delivery_capture import verify
from .multisoil_params_v2 import stratum


def neighbors(lon, lat):
    """Eight-neighbour stencil on the source 2-degree grid. Longitude is periodic."""
    return {
        ((lon + dx + 180) % 360 - 180, lat + dy)
        for dx in (-2, 0, 2)
        for dy in (-2, 0, 2)
        if (dx or dy) and -90 < lat + dy < 90
    }


def coords(row):
    x, y = int(row["longitude"]), int(row["latitude"])
    verify(-180 < x < 180 and -90 < y < 90 and x % 2 and y % 2, "2-degree station grid")
    return x, y


def geography(rows):
    train = {coords(r): r for r in rows if r["candidate_split"] == "train"}
    strata = {stratum(r) for r in train.values()}
    verify(len({coords(r) for r in rows}) == len(rows), "duplicate grid point")
    groups = defaultdict(list)
    details = {}
    for r in rows:
        key = roster.block(r)
        groups[key].append(r)
        candidates = neighbors(*coords(r)) & set(train)
        adjacent = [train[p] for p in candidates if roster.block(train[p]) != key]
        details[r["site"]] = dict(
            other_train_neighbors=len(adjacent),
            same_usda_neighbors=sum(o["njsc"] == r["njsc"] for o in adjacent),
            unseen_stratum=int(stratum(r) not in strata),
        )
    blocks = []
    for (x, y), g in sorted(groups.items()):
        roles = {(r["candidate_split"], r["basis"], r["block_roles"]) for r in g}
        verify(len(roles) == 1, "mixed block")
        split, basis, old_role = roles.pop()
        summary = roster.describe(g)
        rain = summary["climate"]["1961-1995"]
        original = old_role == "reserved" and any(r["static_status"] == "static_pass" for r in g)
        blocks.append(
            dict(
                block_lon_index=x,
                block_lat_index=y,
                candidate_split=split,
                basis=basis,
                block_roles=old_role,
                old_reserve20=int(original),
                sites=len(g),
                western_gap=summary["western_gap"],
                historical_short=sum(int(r["historical_short"]) for r in g),
                static_evidence=sum(r["static"] == "pass" for r in g),
                soil_default=summary["default_soil"].get("1", 0),
                **{f"USDA{k}": summary["njsc"].get(str(k), 0) for k in sorted(roster.TEXTURES)},
                low_rain=rain["rain_under_500"],
                high_rain=rain["rain_over_3000"],
                cold_or_snow=summary["warning_any"],
                adjacent_other_train=sum(details[r["site"]]["other_train_neighbors"] > 0 for r in g),
                adjacent_same_usda=sum(details[r["site"]]["same_usda_neighbors"] > 0 for r in g),
                unseen_stratum=sum(details[r["site"]]["unseen_stratum"] for r in g),
            )
        )
    return blocks, details
