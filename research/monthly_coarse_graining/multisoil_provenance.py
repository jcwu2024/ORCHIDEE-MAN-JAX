"""Resolve every numerical code digest in the D5 receipts to committed source bytes."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from . import multisoil_common as common
from . import multisoil_dossier as ds
from . import multisoil_roster as roster
from .delivery_capture import sha, verify

FINAL = "467126a60f4457e2abe711e57d78284424a09c74"
EARLY = "ecd47e8e25ce9d4d64f7bcdc3328217631f6eb15"
PACKAGE = "6219279e75803ed1d36847771e56e18689a55001"


def identify(blob, digest):
    if sha(blob) == digest:
        return "as_committed"
    if b"\r" not in blob and sha(blob.replace(b"\n", b"\r\n")) == digest:
        return "lf_to_crlf"
    return None


@lru_cache(maxsize=None)
def committed(module, digest):
    verify(re.fullmatch(r"[A-Za-z0-9_]+", module), "module name")
    source = "research/monthly_coarse_graining/" + module + ".py"
    for revision in (FINAL, EARLY):
        blob = subprocess.check_output(["git", "show", revision + ":" + source], cwd=common.HERE)
        mode = identify(blob, digest)
        if mode is not None:
            return dict(source=source, revision=revision, checkout=mode, observed_sha256=digest)
    raise ValueError(f"Unresolved source {source} {digest}")


def match(records):
    refs = defaultdict(set)
    for name, data in records.items():
        for k, digest in data["source"].items():
            refs[k, digest].add(name)
        if "supervisor" in data:
            refs["multisoil_restart", data["supervisor"]].add(name)
    return [dict(**committed(*key), runs="|".join(sorted(users))) for key, users in sorted(refs.items())]


def catalogue(root, rows):
    for rev in (FINAL, EARLY, "055207b5"):
        found = subprocess.check_output(["git", "rev-parse", rev + ":jax_orchidee"], cwd=common.HERE, text=True).strip()
        verify(found == PACKAGE, "accepted physics")
    required = {(s, tag) for s in ds.SITES for tag in ds.stages(s).values()}
    verify(len(rows) == len(required) and {(r["site"], r["stage"]) for r in rows} == required, "stage coverage")
    records = {}
    for r in rows:
        site, tag = r["site"], r["stage"]
        data, _ = common.verified(root / "sites" / site / tag, site, tag.rsplit("-", 1)[0], r["receipt"])
        verify(sha(json.dumps(data["source"], sort_keys=True).encode()) == r["script_manifest"], "source receipt")
        records[site + "/" + tag] = data
    return match(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    rows = catalogue(a.root, roster.read_table(a.runs))
    roster.write_table(a.out, rows)
    print(len(rows), sha(a.out.read_bytes()))


if __name__ == "__main__":
    main()
