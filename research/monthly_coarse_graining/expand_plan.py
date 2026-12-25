"""D6: an opt-in campaign, with no privileges inherited from candidate split names."""

import csv
import hashlib
from pathlib import Path

from .delivery_capture import verify

NAME = "expand_837c9fb5"
HERE = Path(__file__).resolve().parent
PROTOCOL = "2f72e40e09733100cbcf9a51c95edb84576cb8d219f98d31bd55b1d448f83e25"
ROSTER = "efe8709e5af39cbaf26173df7b58233a4236b16bd3577cc6ebed566f5f42e8c3"
CORE = "dcd8a09a2fa302ac67428b32df48fe173a6c913cae90911a2d69ac9f68bfb979"
SITES = {
    "297.0-089.0": 7,
    "177.0-095.0": 3,
    "141.0-075.0": 5,
    "319.0-073.0": 2,
    "281.0-087.0": 3,
    "323.0-083.0": 5,
    "101.0-117.0": 2,
    "249.0-113.0": 3,
}


def _rows(path, pin):
    raw = path.read_bytes()
    verify(hashlib.sha256(raw).hexdigest() == pin, "campaign source " + path.name)
    return list(csv.DictReader(raw.decode("utf-8").splitlines(), delimiter="\t"))


def check(site, historical):
    verify(site in SITES, "outside D6 pilot")
    verify(hashlib.sha256((HERE / "EXPAND_PROTOCOL.md").read_bytes()).hexdigest() == PROTOCOL, "D6 registration")
    candidates = _rows(HERE / "MULTISOIL_ROSTER.tsv", ROSTER)
    old = {r["site"]: r for r in historical}
    rows = {r["site"]: r for r in candidates}
    verify(len(old) == len(rows) == len(candidates) == 669, "duplicate or missing landpoint")
    blocks = set()
    for s, texture in SITES.items():
        a, b = old[s], rows[s]
        kind = "unused_training_candidate" if texture == 2 else "unselected_training_block"
        key = (a["block_lon_index"], a["block_lat_index"])
        blocks.add(key)
        verify(
            a["block_roles"] == b["block_roles"] == b["candidate_split"] == "train"
            and a["historical_role"] == b["historical_role"] == kind
            and b["static"] == "pass"
            and b["cold_or_snow_1961"] == "0"
            and a["reference_njsc"] == b["njsc"] == str(texture)
            and key == (b["block_lon_index"], b["block_lat_index"]),
            "origin and static evidence " + s,
        )
    verify(len(blocks) == len(SITES) == 8, "independent source blocks")
    verify(all(r["block_roles"] == "train" for r in historical
               if (r["block_lon_index"], r["block_lat_index"]) in blocks), "non-training neighbor")
    return SITES[site]


def arms(root, site):
    from . import multisoil_common as common
    from .multisoil_labels import ARMS, AXES

    verify(common.PLAN == PROTOCOL and common.scope(site) == SITES[site], "wrong experiment")
    path = root / common.roster.BASE / "multisoil_631620da/params-final/core_plan.tsv"
    rows = [r for r in _rows(path, CORE) if r["site"] == site]
    verify(len(rows) == 5 and rows[0]["arm"] == "base", "five independent runs")
    for r, axis in zip(rows, ("base", *AXES), strict=True):
        name = r["arm"]
        verify(
            r["candidate_split"] == "train" and r["sample_role"] == "core_training"
            and int(r["njsc"]) == SITES[site] and r["years"] == "1961-2010"
            and r["arjv_mode"] == "fixed_at_base" and name in ARMS
            and (name == axis or name in (axis + "_plus", axis + "_minus"))
            and tuple(float(r[k + "_mult"]) for k in AXES) == ARMS[name], "D5 single-axis plan"
        )
    return tuple(r["arm"] for r in rows)
