"""Bind the static roster. Include physical audit pointers only for the non-sealed groups."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

SOURCE = "compact_df0319fd_d16_v1"
PRODUCTION = "ae77446289848694b960aa9a84760dd8f1148e14009e6750c48431c5088b5fdf"
PHYSICAL = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
COMPACT = "dbba1e469003ce0d08787ce693238e7cfa7aef0b"
JAX = "6219279e75803ed1d36847771e56e18689a55001"
PARENT = "fa2231ed1c584db0edca6d62fd53370de46f311b"
PUBLIC = {"train": 451, "dev": 68}
ROLES = dict(PUBLIC, test=150)
HOLDS = {"221.0-107.0", "329.0-053.0"}
FIRST = tuple(range(1961, 2011, 5))
SAMPLE = {"005.0-069.0": 1961, "305.0-097.0": 1966}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rows(raw):
    return list(csv.DictReader(raw.decode("utf-8-sig").splitlines(), delimiter="\t"))


def prepare(hybrid, joint, original):
    base = (joint / "baseline.json").read_bytes()
    spec = json.loads(base)
    require(
        (
            spec["source_id"],
            spec["physical_commit"],
            spec["compact_tree"],
            spec["jax_orchidee_tree"],
            spec["hybrid_parent_commit"],
        )
        == (SOURCE, PHYSICAL, COMPACT, JAX, PARENT),
        "coordinator binding",
    )
    obj = PARENT + ":research/monthly_coarse_graining/ATLAS_SPLIT.tsv"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(hybrid), *args])

    require(
        git("rev-parse", obj).decode().strip() == spec["split_blob"] == "20af71c667c7513d55ef8e083cbd5130f3b1a98a",
        "split blob",
    )
    blob = git("show", obj)
    split = {v["site"]: v for v in rows(blob)}
    signed_production = (joint / "production.json").read_bytes()
    declaration = json.loads(signed_production)
    static = (joint / "production-sites.tsv").read_bytes()
    require(
        sha(signed_production) == PRODUCTION
        and sha(static) == declaration["roster_sha256"]
        and sha(base) == declaration["parent_sha256"]
        and declaration["fit_split"] is None
        and declaration["complete_halfhour_labels_for_all_roles"],
        "production contract",
    )
    require(
        len(rows(static)) == 669
        and {r["site"]: r["historical_role"] for r in rows(static)} == {s: r["role"] for s, r in split.items()}
        and all(
            (r["handling"], r["first_year"], r["last_year"], r["n_windows"])
            == ("isolated_blind" if r["historical_role"] == "test" else "nonsealed", "1961", "2010", "10")
            for r in rows(static)
        ),
        "station handling",
    )
    require(
        len(split) == len(rows(blob)) == 669 and Counter(v["role"] for v in split.values()) == dict(ROLES, test=150),
        "split",
    )

    def signed(file):
        body = (joint / file).read_bytes()
        require(sha(body) == spec["roster_sha256"][file], file)
        return rows(body)

    result = {}
    for role, count in PUBLIC.items():
        name = f"check-01/{role}/sites.tsv"
        body = (original / name).read_bytes()
        require(
            sha(body) == spec["references_sha256"]["outputs/research/compact-physics/" + original.name + "/" + name],
            name,
        )
        audit = {r["site"]: r for r in rows(body)}
        keys = {s for s, r in split.items() if r["role"] == role}
        current = signed(role + ".tsv")
        require(set(audit) == keys == {r["site"] for r in current} and len(current) == count, role)
        for r in current:
            s = r["site"]
            a = audit[s]
            require(
                a["role"] == r["role"] == role and a["complete"] == a["read"] == "True" and a["through"] == "2010", s
            )
            require(a["usda"] == r["usda"] == split[s]["njsc"] and a["strict_water"] == r["strict_water"], s)
            require(a["seal"] == r["reference_seal"] and a["days_digest"] == r["reference_days_digest"], s)
            require((r.get("prior_halfhour_hold") == "1") == (s in HOLDS), s)
            result[s] = dict(
                role=role,
                njsc=int(r["usda"]),
                panel=a["seal"],
                days_digest=a["days_digest"],
                strict_water=a["strict_water"] == "True",
                warnings=int(a["warnings"]),
                hold=s in HOLDS,
                previous=r.get("prior_363") == "1",
                pair=a["pair"],
                reference=a["reference_available"] == "True",
            )
    windows = signed("train-windows.tsv")
    require(
        len(windows) == 4510
        and {(r["site"], int(r["first_year"]), int(r["last_year"]), int(r["before"]), int(r["after"])) for r in windows}
        == {
            (s, f, f + 4, (f - 1961) * 17520, (f - 1956) * 17520)
            for s, x in result.items()
            if x["role"] == "train"
            for f in FIRST
        },
        "window list",
    )
    require(sum(r["previous"] for r in result.values()) == 363 and set(SAMPLE) <= result.keys(), "enrolment")
    # Static membership only. Protected column digests are resolved privately on the compute node.
    for s, v in split.items():
        if v["role"] == "test":
            result[s] = dict(role="test", njsc=int(v["njsc"]), previous=False)
    require(Counter(r["role"] for r in result.values()) == ROLES, "whole physical roster")
    return dict(
        source_id=SOURCE,
        physical=PHYSICAL,
        compact_tree=COMPACT,
        jax_tree=JAX,
        split_sha256=sha(blob),
        hybrid_parent=PARENT,
        baseline=sha(base),
        roster=spec["roster_sha256"],
        sites=result,
    )


if __name__ == "__main__":
    hybrid, joint, original, dest = map(Path, sys.argv[1:])
    plan = prepare(hybrid, joint, original)
    raw = (json.dumps(plan, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with dest.open("xb") as stream:
        stream.write(raw)
    print(sha(raw), plan["split_sha256"], len(plan["sites"]))
