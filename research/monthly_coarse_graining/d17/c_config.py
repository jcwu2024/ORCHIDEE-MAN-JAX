"""Immutable D17-C loss definition. Deployment needs no historical run directories."""

import json
import math
from pathlib import Path
from types import MappingProxyType

from . import route, split
from .split import require, sha

PIN = "b9299630018039aae485fda9f9f574905c5e2577245a921e1545d0fe9bc37401"
RAW = route.encode(json.loads(Path(__file__).with_name("loss_c.json").read_bytes()))


def contract():
    require(sha(RAW) == PIN, "changed D17-C loss definition")
    return json.loads(RAW)


def binding():
    return dict(sha256=PIN, definition=contract())


def verify_training(index, release):
    """Rebuild the r14 ordered list of 5,350 receipt identifiers from signed train metadata."""
    cfg = contract()
    require(
        cfg["teacher"] == route.BIND
        and cfg["release"] == release
        and cfg["split"] == split.PIN
        and set(index) == set(split.groups()["train"]),
        "wrong D17-C training source",
    )
    keys, receipts = [], []
    for site in sorted(index):
        for first, window in zip(route.YEARS, index[site]["row"]["windows"], strict=True):
            require(window["first"] == first, "teacher chronology")
            keys.append((site, first))
            receipts.append(window["receipt"])
    require(
        sha(route.encode(keys)) == cfg["order"] and sha(route.encode(receipts)) == cfg["receipts"],
        "training windows differ from D17-C scales",
    )


def grouped(rows):
    """Window mean on committed members only. Retries and padded lanes contribute nothing."""
    values = []
    for row in rows:
        if not row["accepted"]:
            require(not row["updated"], "uncommitted windows")
            continue
        matrix = row["components"]
        require(len(matrix) == len(row["updated"]) == row["effective"] > 0, "effective loss denominator")
        require(all(len(v) == 5 and all(math.isfinite(x) and x >= 0 for x in v) for v in matrix), "loss terms")
        require(
            math.isclose(math.fsum(map(sum, matrix)) / (5 * len(matrix)), row["loss"], rel_tol=1e-11, abs_tol=1e-13),
            "training weights",
        )
        values.extend(matrix)
    means = [math.fsum(column) / len(values) for column in zip(*values, strict=True)] if values else [None] * 5
    return dict(
        windows=len(values),
        means=dict(zip(GROUPS, means, strict=True)),
        total=math.fsum(means) / 5 if values else None,
        scale_sha256=PIN,
    )


GROUPS = tuple(contract()["groups"])
WEIGHTS = tuple(contract()["weights"])
SCALE = MappingProxyType({k: x for k, _, _, x in contract()["items"]})
require(
    len(SCALE) == 25 and all(math.isfinite(x) and x > 0 for x in SCALE.values()) and WEIGHTS == (0.2,) * 5,
    "scale or group schema",
)
