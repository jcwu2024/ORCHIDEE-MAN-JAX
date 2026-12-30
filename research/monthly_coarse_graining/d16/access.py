"""D16 public data boundary. Historical roles, physical availability and authorized use are separate."""

import csv
import json
from hashlib import sha256
from pathlib import Path, PurePosixPath

from .. import forge_pool
from ..delivery_capture import verify
from . import epoch, windows

SPLIT = "ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed"
PUBLIC = {
    "train": "ceca6da96bd2ab6b7ff7ef172f9d49029c0e6a631ccf30066a5f48fd3a582818",
    "dev": "9c4d450c22ae3959c3749b46b04b6bdcc2d7441a35d09f549ce361d3c39e401d",
}
TREE = forge_pool.PHYSICS
COMPACT_TREE = "dbba1e469003ce0d08787ce693238e7cfa7aef0b"
IDENTITY = dict(
    source_id=epoch.SOURCE_ID, physical=epoch.REF, jax_tree=TREE, compact_tree=COMPACT_TREE, split_sha256=SPLIT
)
REMOTE = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/compact-d16-formal-20261230")


def unique(entries):
    out = dict(entries)
    verify(len(out) == len(entries), "duplicate json key")
    return out


def signed(raw, pin):
    verify(sha256(raw).hexdigest() == pin, "digest mismatch")
    return json.loads(raw, object_pairs_hook=unique)


def roster(folder):
    """Read exactly the two public static tables. Never enumerate sibling directories."""
    rows = {}
    for role, pin in PUBLIC.items():
        path = folder / (role + ".tsv")
        verify(forge_pool.digest(path) == pin, "historical roster " + role)
        with path.open(encoding="utf-8", newline="") as f:
            table = list(csv.DictReader(f, delimiter="\t"))
        verify(len(table) == {"train": 451, "dev": 68}[role], "public candidate count")
        for row in table:
            verify(row["role"] == role and row["site"] not in rows, "identity collision")
            rows[row["site"]] = row
    return rows


def assignment(rows, doc, *, probe):
    """The fitting list is separately frozen, never derived from a provider eligibility flag."""
    verify(doc["source_id"] == epoch.SOURCE_ID and doc["public"] == PUBLIC, "assignment identity")
    training, evaluation = doc["train"], doc["evaluate"]
    for group in (training, evaluation):
        verify(group == sorted(set(group)) and set(group) <= rows.keys(), "public sites only and no duplicates")
    verify(training and not set(training).intersection(evaluation), "overlap or empty fit list")
    if probe:
        verify(
            doc["purpose"] == "sample-readback"
            and doc["training_authorized"] is False
            and training == sorted(s for s, _ in windows.SAMPLE)
            and not evaluation
            and all(rows[s]["role"] == "train" for s in training),
            "sample boundary",
        )
    else:
        verify(
            doc["purpose"] == "production" and doc["training_authorized"] is True and evaluation,
            "requires a separately approved fitting and evaluation list",
        )
        # Assignment is allowed to change later, never as a side effect of producing the teacher.
        verify(doc["approval"] and doc["index_sha256"] and doc["parameter_set"] == "original", "scope")
    return {s: "train" for s in training} | {s: "evaluate" for s in evaluation}


def signatures(path, expected):
    """Pin the publication itself; an unsealed directory cannot become a release."""
    verify(path.name == "index.json" and path.resolve(strict=True) == path, "canonical public index")
    pairs = {}
    for line in (path.parent / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*").removeprefix("./")
        verify(name not in pairs, "duplicate checksums")
        pairs[name] = digest
    verify(pairs.get(path.name) == expected, "publication seal")
    return signed(path.read_bytes(), expected)


def check_id(meta, kind):
    verify(all(meta[k] == v for k, v in IDENTITY.items()) and meta["kind"] == kind, "source, version, split or use")
    verify(meta.get("fit_authorized", False) is False, "teacher cannot assign training permission")


def clock(w):
    first = w["first"]
    verify(
        first in windows.YEARS
        and w["last"] == first + 4
        and w["before"] == (first - 1961) * 17520
        and w["after"] == w["before"] + 87600
        and w.get("prefix", f"{first}/") == f"{first}/",
        "calendar or path",
    )
    return first


def catalog(index, rows, *, probe):
    kind = "sample" if probe else "production"
    check_id(index, kind)
    identities = set(index["sites"])
    verify(identities <= rows.keys(), "private or unknown entries in public index")
    if probe:
        verify(index["root"] == "." and identities == {s for s, _ in windows.SAMPLE}, "sample membership")
    else:
        verify(index["root"] == REMOTE.as_posix() and identities, "wrong published data root")
    for s, record in index["sites"].items():
        hist = rows[s]
        verify(record["role"] == hist["role"] and record["njsc"] == int(hist["usda"]), "historical role or soil")
        starts = [clock(w) for w in record["windows"]]
        verify(starts == sorted(set(starts)), "duplicate or unordered window")
        if probe:
            verify(starts == [dict(windows.SAMPLE)[s]], "unexpected sample window")
        if starts:
            verify(
                record["key"] == s
                and record["code"] == index["code"]
                and record["panel"] == hist["reference_seal"]
                and record["source_id"] == epoch.SOURCE_ID
                and record["physical"] == epoch.REF
                and record["fit_authorized"] is False
                and record["kind"] == kind,
                "station source",
            )
            path = PurePosixPath(record["path"])
            verify(
                not path.is_absolute()
                and path.as_posix() == record["path"]
                and ".." not in path.parts
                and not any(part.lower() in {"sealed", "test", "private"} for part in path.parts)
                and "\\" not in str(record["path"])
                and path.name == s + ".zip",
                "unsafe shard path",
            )
        previous = None
        for w in record["windows"]:
            if previous is not None:
                verify(previous["end"] == w["start"] and previous["params"] == w["params"], "restart chain in index")
            previous = w
            verify(
                type(w["eligible"]) is bool
                and w["njsc"] == record["njsc"]
                and len(w["params"]) == 4
                and w.get("fit_authorized", False) is False,
                "window flags",
            )
    return kind


def technical(w):
    """Potentially usable on this numerical domain. Does not authorize opening a label."""
    flags = w["flags"]
    issues = list(w.get("reasons", []))
    for key in ("solid_input", "snow", "freeze", "cold", "water_warning", "independent_restriction"):
        verify(type(flags[key]) is bool, "flag " + key)
        if flags[key] and key not in issues:
            issues.append(key)
    if w.get("technical", True) is not True:
        issues.append("producer verification")
    if not w["eligible"]:
        issues.append("provider gate")
    return issues
