"""Immutable scientific packet. A checksum authenticates a failure too, never a release."""

import hashlib
import json
import os
import re

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import sha, verify


def encode(obj):
    def item(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    return (json.dumps(obj, default=item, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def write(path, content):
    verify(path.resolve() == path and not path.is_symlink(), "aliased write")
    with path.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    verify(sha(path.read_bytes()) == sha(content), "failed readback")
    return sha(content)


def data(path, digest):
    verify(path.resolve() == path and path.is_file(), "expected regular resource")
    raw = path.read_bytes()
    verify(sha(raw) == digest, "digest " + str(path))
    return json.loads(raw)


def tree_signature(fields):
    h = hashlib.sha256()
    for name, x in sorted(fields.items()):
        a = np.asarray(x)
        verify(a.dtype.kind in "biuf" and np.isfinite(a).all(), name)
        h.update(repr((name, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(home, record, key, values):
    verify(re.fullmatch(r"[a-z][a-z0-9-]*", key) and key not in record["files"], "duplicate table")
    path = home / (key + ".npz")
    verify(path.resolve() == path and not path.is_symlink(), "aliased write")
    token = tree_signature(values)
    digest = pkg.save_npz(path, values)
    meta = dict(
        sha=digest,
        arrays=token,
        bytes=path.stat().st_size,
        raw=sum(np.asarray(x).nbytes for x in values.values()),
        fields=len(values),
    )
    record["files"][key] = meta
    return load(home, record, key)


def load(home, record, key):
    meta = record["files"][key]
    path = home / (key + ".npz")
    verify(path.resolve() == path and path.stat().st_size == meta["bytes"], "changed file")
    arrays = pkg.read_npz(path, meta["sha"])
    verify(len(arrays) == meta["fields"] and tree_signature(arrays) == meta["arrays"], "changed values")
    return arrays


def seal(home, record):
    verify(
        record["status"] in ("complete", "physical_exit", "error", "short", "probe") and record["release"] is False,
        "outcome",
    )
    token = write(home / "run.json", encode(record))
    write(home / "receipt", (token + "\n").encode())
    return token


def read(home, code, key, scope, *, tables=True):
    pin = home / "receipt"
    verify(pin.resolve() == pin, "aliased receipt")
    token = pin.read_text().strip()
    log = data(home / "run.json", token)
    verify(log["code"] == code and log["key"] == key and log["scope"] == scope and not log["release"], "wrong case")
    if tables:
        for name in log["files"]:
            load(home, log, name)
    if log["status"] == "complete":
        verify(
            log["through"] == 2010
            and log["closure"]["last_clock"] == 876000
            and log["validated_days"] == 18250
            and "exit" not in log,
            "not complete",
        )
    return log, token
