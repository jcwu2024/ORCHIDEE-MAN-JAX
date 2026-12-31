"""Resumable streaming training statistics. Identical reduction order to the original D17 probe."""

import json
import os
from time import perf_counter

import numpy as np

from ..d16 import windows
from ..d16.epoch import atomic
from . import readers, route, source, split
from .split import require, sha


def write(path, record):
    atomic(path, route.encode(dict(digest=sha(route.encode(record)), record=record)))


def read(path):
    obj = json.loads(path.read_bytes())
    require(sha(route.encode(obj["record"])) == obj["digest"], "accumulator changed")
    return obj["record"]


def scan(db, keys, home=None, *, stride=100, stop=None):
    keys = tuple(sorted(map(tuple, keys)))
    require(
        db.group == db.use == "train" and set(keys) <= set(db.keys) and len(keys) == len(set(keys)) > 0,
        "training scales",
    )
    stream = source.Streaming({s for s, _ in keys})
    identity = sha(
        route.encode(dict(keys=keys, source=source.RELEASE, split=split.PIN, code=os.environ["ORCHIDEE_BENCH_GIT"]))
    )
    path = home / "moments.json" if home else None
    start = 0
    unsupported = []
    if path and path.exists():
        previous = read(path)
        start = previous["cursor"]
        require(previous["id"] == identity and 0 <= start <= len(keys), "calibration batch")
        unsupported = previous["unsupported"]
        excluded = {tuple(x[:2]) for x in unsupported}
        require(excluded <= set(keys[:start]) and len(excluded) == len(unsupported), "calibration eligibility")
        stream.seen = set(keys[:start]) - excluded
        parts = []
        for i, item in enumerate(previous["parts"]):
            if item is None:
                require(not stream.seen, "missing partial moments")
                parts.append(None)
                continue
            n, mean, ss = item
            a, b = np.asarray(mean, dtype=np.float64), np.asarray(ss, dtype=np.float64)
            require(
                a.shape == b.shape == ((13,), (), (11,))[i]
                and np.isfinite(a).all()
                and np.isfinite(b).all()
                and (b >= 0).all()
                and n == 87600 * len(stream.seen),
                "statistics",
            )
            parts.append((n, a, b))
        require(len(parts) == 3, "moment schema")
        stream.parts = parts
    finish = len(keys) if stop is None else stop
    require(start <= finish <= len(keys) and stride > 0, "cursor")
    t = perf_counter()
    ordered = readers.pending(keys[start:finish], lambda key: db.scale_inputs(*key), db.readers)
    for idx, (key, result) in enumerate(ordered, start=start):
        try:
            stream.consume(key, *result())
        except windows.OutsideDomain as err:
            unsupported.append([*key, str(err)])
        except Exception as err:
            raise ValueError(f"training scale source {key}: {err}") from err
        if path and ((idx + 1) % stride == 0 or idx + 1 == finish):
            parts = [
                None if item is None else [int(item[0]), item[1].tolist(), item[2].tolist()] for item in stream.parts
            ]
            write(path, dict(id=identity, cursor=idx + 1, unsupported=unsupported, parts=parts))
            print(
                "training scales",
                idx + 1,
                len(keys),
                "supported",
                len(stream.seen),
                "elapsed",
                perf_counter() - t,
                flush=True,
            )
    if finish < len(keys):
        return None
    good = sorted(stream.seen)
    require(len(good) + len(unsupported) == len(keys), "calibration coverage")
    return dict(
        norm=stream.freeze(good),
        requested=len(keys),
        keys=good,
        unsupported=unsupported,
        schema="D17-1: Tair K, Pa, Qair kg/kg, v,u m/s, SW,LW W/m2, log1p(rain,snow mm/step), sin/cos time/day; q difference kg/kg; soil K",
        source=source.RELEASE,
        split=split.PIN,
        clock="1961-2010 noleap",
    )
