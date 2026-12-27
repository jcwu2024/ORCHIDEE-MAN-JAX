"""D9 whole-block split. Build solely from published static metadata and membership columns."""

import argparse
import csv
import io
from collections import Counter, defaultdict
from functools import lru_cache

from . import expand_blocks as geo
from . import net5_inventory as meta
from .net5_inventory import CORE, HERE, ROSTER, STATIC, need

NAME = "atlas_f5e254c1"
PROTOCOL = "17bee0108068922a633d9348016f9b93cdccac4f3a9474a59f73e85c52229761"
SPLIT = HERE / "ATLAS_SPLIT.tsv"
SPLIT_SHA = "ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed"
EXPOSURE = {
    "BRIDGE_ENRICH_TEACHER_EXPOSURE": "057585b96db50c0609021e847329aabe5ea623f61c30e8e4a51ad4b4de47adc3",
    "BRIDGE_SCALE_TEACHER": "309d1217cfc544df34cf8825b79112f52c7269ceca3c5aaa595b447fd91f11cf",
    "TEACHER_BULK_DESIGN": "442bed3b8df0c36cebbc60dc016a161703934593b0b495dd834f038d407891e4",
    "GROWTH_DEV_ENV": "4969a6c819ca0b89890fc8154062bdecf600c933fc8a13ef135f3a0976513b17",
    "EXPAND_SITES": "3970150d6cd830bbf07b73381923efa5a8113e395228a5b95df85cd17b4cf0e9",
    "JOINT_USE": "d415d5496391079c7f08468ba40c016aafae4401c993ce1b308db2ce85bcba66",
    "NET5_QUEUE": "92229dc1eac215ccfbd8a5c43040e96040f5feeaca5b841c1462a9475fe0a662",
}


def published(key):
    return meta.table(HERE / (key + ".tsv"), EXPOSURE[key])


def all_rows():
    data = geo.load()
    blocks = geo.summarize(data)
    need(Counter(x["split"] for x in blocks) == dict(train=73, dev=10, test=24), "block count")
    old = meta.index(meta.table(HERE / "TEACHER50_STATIONS.tsv", STATIC), 669)
    full = meta.index(meta.table(HERE / "MULTISOIL_ROSTER.tsv", ROSTER), 669)
    meta.pure_blocks(full, old)
    seen = defaultdict(list)
    for key in EXPOSURE:
        for site in sorted({x["site"] for x in published(key)}):
            need(site in old and full[site]["candidate_split"] != "test", "conflicting exposure " + site)
            seen[site].append(key)
    need(
        all(
            full[x["site"]]["candidate_split"] == "train"
            for key in ("TEACHER_BULK_DESIGN", "JOINT_USE", "NET5_QUEUE", "BRIDGE_ENRICH_TEACHER_EXPOSURE")
            for x in published(key)
        ),
        "training outside train",
    )
    need(all(full[x["site"]]["candidate_split"] == "dev" for x in published("GROWTH_DEV_ENV")), "D4 development")
    pts = {(int(r["longitude"]), int(r["latitude"])): r for r in data}
    out = {}
    for r in data:
        site = r["site"]
        a = full[site]
        role = r["candidate_split"]
        if role == "test":
            need(
                r["block_roles"] == "reserved"
                and r["historical_role"] == "reserved_unassigned_block"
                and r["c108_history"] == "rolling_653_listed"
                and not seen[site],
                "final guard",
            )
        xy = int(r["longitude"]), int(r["latitude"])
        near = [
            pts[t]
            for t in geo.neighbors(*xy)
            if t in pts and pts[t]["candidate_split"] == "train" and geo.block(pts[t]) != geo.block(r)
        ]
        out[site] = dict(
            **r,
            role=role,
            short_before=a["historical_short"],
            d7_diag=int(site in meta.HOLDOUT_DIAGNOSTIC),
            membership="|".join(seen[site]),
            near=len(near),
            near_soil=sum(t["njsc"] == r["njsc"] for t in near),
            west_gap=int(xy[0] < -120),
            warn15=a["cold_or_snow_1996"],
        )
    need(Counter(r["role"] for r in out.values()) == dict(train=451, dev=68, test=150), "station count")
    return out


def tsv(data):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=next(iter(data.values())).keys(), delimiter="\t", lineterminator="\n")
    wr.writeheader()
    wr.writerows(data.values())
    return buf.getvalue().encode()


ROWS = all_rows()
SITES = {s: int(x["njsc"]) for s, x in ROWS.items() if x["role"] in ("train", "dev")}
TRAIN = tuple(s for s in SITES if ROWS[s]["role"] == "train")
DEV = tuple(s for s in SITES if ROWS[s]["role"] == "dev")


def registered():
    need(meta.sha((HERE / "ATLAS_PROTOCOL.md").read_bytes()) == PROTOCOL, "protocol")
    need(meta.checked(SPLIT, SPLIT_SHA) == tsv(ROWS), "frozen split")


def check(site, historical):
    registered()
    need(site in SITES, "sealed or absent station")
    old = meta.index(historical, 669)[site]
    r = ROWS[site]
    need(all(old[k] == r[k] for k in ("historical_role", "block_roles", "longitude", "latitude")), "history")
    return SITES[site]


def fit_only(sites):
    need(sites and len(sites) == len(set(sites)) and set(sites) <= set(TRAIN), "require unique training members")


@lru_cache(maxsize=4)
def nominal(root):
    rows = meta.table(root / meta.BASE / "multisoil_631620da/params-final/core_plan.tsv", CORE)
    base = meta.index([r for r in rows if r["arm"] == "base"], 451)
    need(set(base) == set(TRAIN), "parameter roster")
    return base


def arms(root, site):
    need(site in SITES, "D9 scope")
    if site in TRAIN:
        r = nominal(root)[site]
        need(
            r["years"] == "1961-2010"
            and r["arjv_mode"] == "fixed_at_base"
            and int(r["njsc"]) == SITES[site]
            and all(float(r[k + "_mult"]) == 1 for k in meta.AXES),
            "nominal only",
        )
    return ("base",)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    if p.parse_args().freeze:
        with SPLIT.open("xb") as f:
            f.write(tsv(ROWS))
    registered()
    print(meta.sha(tsv(ROWS)), len(TRAIN), len(DEV), len(ROWS) - len(SITES))
