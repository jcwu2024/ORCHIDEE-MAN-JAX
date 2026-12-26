"""D7. Fixed production and learning roles within previously allowed training blocks."""

from .delivery_capture import sha, verify
from .expand_plan import CORE, HERE, ROSTER, _rows

NAME = "joint_ac0e292d"
PROTOCOL = "3a5264a8d856126ee7c53444241ab7f5e8e87da8b9ef081d96f8abeb7b56b800"
SITES = {
    "167.0-097.0": 3,
    "103.0-095.0": 5,
    "259.0-101.0": 3,
    "283.0-103.0": 5,
    "307.0-087.0": 3,
    "329.0-085.0": 5,
    "219.0-087.0": 3,
    "143.0-079.0": 5,
}
PILOT = ("021.0-111.0", "221.0-089.0", "101.0-091.0", "285.0-089.0")
PREVIOUS = ("141.0-075.0", "101.0-117.0", "297.0-089.0", "281.0-087.0", "319.0-073.0", "177.0-095.0")
OLD = PILOT + PREVIOUS
EXTRA = tuple(SITES)[:4]
HARD = "323.0-083.0"
UNSEEN = (HARD, *tuple(SITES)[4:])


def registered():
    verify(sha((HERE / "JOINT_PROTOCOL.md").read_bytes()) == PROTOCOL, "D7 registration")


def check(site, historical):
    registered()
    verify(site in SITES, "outside D7 production")
    old = {r["site"]: r for r in historical}
    rows = _rows(HERE / "MULTISOIL_ROSTER.tsv", ROSTER)
    new = {r["site"]: r for r in rows}
    verify(len(old) == len(new) == len(rows) == len(historical) == 669, "incomplete roster")
    blocks = set()
    for key, texture in SITES.items():
        a, b = old[key], new[key]
        block = a["block_lon_index"], a["block_lat_index"]
        verify(
            a["block_roles"] == b["block_roles"] == b["candidate_split"] == "train"
            and a["historical_role"] == b["historical_role"] == "unselected_training_block"
            and b["static"] == "pass"
            and b["cold_or_snow_1961"] == "0"
            and a["reference_njsc"] == b["njsc"] == str(texture)
            and block == (b["block_lon_index"], b["block_lat_index"]),
            "origin and static evidence " + key,
        )
        blocks.add(block)
    verify(len(blocks) == len(SITES) == 8, "distinct expansion blocks")
    verify(all(r["block_roles"] == "train" for r in historical
               if (r["block_lon_index"], r["block_lat_index"]) in blocks), "mixed origin block")
    return SITES[site]


def arms(root, site):
    from . import multisoil_common as common
    from .multisoil_labels import AXES

    verify(common.PLAN == PROTOCOL and common.scope(site) == SITES[site], "wrong experiment")
    path = root / common.roster.BASE / "multisoil_631620da/params-final/core_plan.tsv"
    base, = (r for r in _rows(path, CORE) if r["site"] == site and r["arm"] == "base")
    verify(
        base["candidate_split"] == "train" and base["sample_role"] == "core_training"
        and base["years"] == "1961-2010" and int(base["njsc"]) == SITES[site]
        and base["arjv_mode"] == "fixed_at_base" and all(float(base[k + "_mult"]) == 1 for k in AXES),
        "original parameter plan",
    )
    return ("base",)
