"""Training-only, window-ordered batches and atomic, data-bound optimizer recovery."""

import json
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import time_ns

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify
from . import restart, windows

TAIL = ("009.0-087.0", 2006)
SMOKE = (*windows.SAMPLE, TAIL)
TAIL_SHA = "35fec83910fce772e0a207d4d3532251f2efd8485a62a73dc9e4a3121b067981"
SOURCE_ID = "compact_df0319fd_d16_v1"
REF = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
CARBON = "e0429eaf4ab2cfd7309efcb8418a827b4584aadb9178e0db270eb71043c9af01"


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


@lru_cache(maxsize=6)
def plan(mode, admission=(), number=0, size=8, training=()):
    if mode == "epoch":
        verify(admission and tuple(sorted(set(admission))) == admission and size > 0, "frozen enrollment")
        pairs = admission
    elif mode == "smoke":
        pairs, size = SMOKE, 2
    elif mode == "unified":
        pairs, size = windows.SAMPLE, 2
    else:
        raise ValueError(mode)
    seed, order = windows.shuffle(pairs, number, size, authorized=set(training) if mode == "epoch" else None)
    verify(sorted(sum(order, [])) == sorted(pairs), "missing window")
    if mode == "epoch":
        verify(
            len(order) == (len(pairs) + size - 1) // size
            and len(order[-1]) == (len(pairs) % size or size)
            and len(pairs) <= len(training) * len(windows.YEARS),
            "epoch coverage",
        )
    if mode == "smoke":
        verify(order == [list(windows.SAMPLE[::-1]), [TAIL]], "old control followed by real tail")
    return dict(mode=mode, seed=seed, size=size, order=json.loads(encode(order)))


def schedule(mode, source):
    if mode != "epoch":
        return plan(mode)
    verify(
        source["provider"] == SOURCE_ID and source["physical"] == REF and source["tree"] == forge_pool.PHYSICS,
        "wrong teacher",
    )
    return plan(mode, tuple(map(tuple, source["windows"])), source["epoch"], source["batch"], tuple(source["train"]))


def summary(order, history):
    verify(len(history) <= len(order), "cursor overflow")
    result = {}
    for gate in ("planned", "visited", "read", "eligible", "valid", "updated"):
        keys = sum(order, []) if gate == "planned" else [x for h in history for x in h[gate]]
        count = {}
        for site, _ in keys:
            count[site] = count.get(site, 0) + 1
        result[gate] = dict(windows=len(keys), sites=len(count), per_site=count)
    result.update(opportunities=len(order), finished=len(history), updates=sum(h["accepted"] for h in history))
    return result


def atomic(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    work = path.with_name("." + path.name + str(time_ns()))
    with work.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(work, path)


def arrays(tree):
    import jax

    return {f"x{i:04d}": np.asarray(x) for i, x in enumerate(jax.device_get(jax.tree.leaves(tree)))}


def state_id(tree):
    return restart.fingerprint(arrays(tree))


def check(identity, history, adam):
    plan0 = schedule(identity["mode"], identity.get("input"))
    verify(
        identity["order_sha"] == sha256(encode(plan0)).hexdigest() and len(history) <= len(plan0["order"]), "sequence"
    )
    step = 0
    for i, row in enumerate(history):
        verify(row["visited"] == plan0["order"][i] and row["index"] == i, "cursor")
        previous = row["visited"]
        for k in ("read", "eligible", "valid", "updated"):
            current = row[k]
            verify(current == [v for v in previous if v in current], "denominator " + k)
            previous = current
        verify(
            row["read"] == row["visited"]
            and row["accepted"] == bool(row["updated"])
            and (not row["accepted"] or row["updated"] == row["valid"] == row["eligible"] == row["visited"]),
            "accepted set",
        )
        step += int(row["accepted"])
        verify(
            row["step"] == step and row["before"] == (history[i - 1]["after"] if i else identity["initial"]),
            "state chain",
        )
        verify((row["before"] != row["after"]) == row["accepted"], "advance")
    verify(step == int(adam[1][0].count), "optimizer count")
    return plan0["order"]


def save(home, identity, history, state):
    """Two rotating slots and a commit pointer. A partial write cannot advance the cursor."""
    values = arrays(state)
    cursor = len(history)
    check(identity, history, state[1])
    verify(restart.fingerprint(values) == history[-1]["after"], "state")
    head = home / "head.json"
    if head.exists():
        prior = json.loads(head.read_bytes())
        verify(prior["cursor"] + 1 == cursor and prior["state"] == history[-1]["before"], "out of order")
    else:
        verify(cursor == 1, "missing predecessor")
    slot = home / f"slot-{cursor % 2}.npz"
    work = slot.with_name(".pending-" + str(time_ns()))
    data = dict(identity=identity, history=history)
    with work.open("xb") as f:
        np.savez(f, record=np.frombuffer(encode(data), dtype=np.uint8), **values)
        f.flush()
        os.fsync(f.fileno())
    os.replace(work, slot)
    pin = forge_pool.digest(slot)
    atomic(head, encode(dict(cursor=cursor, state=history[-1]["after"], sha256=pin)))
    return pin


def restore(home, identity, template):
    import jax

    head = json.loads((home / "head.json").read_bytes())
    cursor = head["cursor"]
    path = home / f"slot-{cursor % 2}.npz"
    verify(forge_pool.digest(path) == head["sha256"], "checkpoint digest")
    with np.load(path, allow_pickle=False) as src:
        verify(len(src.files) == len(set(src.files)), "duplicate fields")
        record = json.loads(src["record"].tobytes())
        verify(identity == record["identity"] and len(record["history"]) == cursor and cursor > 0, "run identity")
        leaves, structure = jax.tree.flatten(template)
        verify(len(leaves) + 1 == len(src.files), "wrong optimizer tree")
        fields = []
        for i, x in enumerate(leaves):
            v = src[f"x{i:04d}"]
            verify(v.shape == x.shape and v.dtype == x.dtype and np.isfinite(v).all(), "state fields")
            fields.append(v)
    state = jax.tree.unflatten(structure, fields)
    history = record["history"]
    order = check(identity, history, state[1])
    verify(state_id(state) == head["state"] == history[-1]["after"], "parameter or Adam mismatch")
    return jax.device_put(state), history, order[cursor:]


def binding(mode, initial, source, device, code):
    here = Path(__file__).parent
    verify(forge_pool.digest(here / "decline.py") == CARBON, "different low-leaf kernel")
    return dict(
        mode=mode,
        order_sha=sha256(encode(schedule(mode, source))).hexdigest(),
        input=source,
        initial=state_id(initial),
        device=device,
        code=code,
        physics=forge_pool.PHYSICS,
        carbon=CARBON,
        normalization=source["norm_sha"] if mode == "epoch" else windows.MANIFEST,
        protocol=forge_pool.digest(here / "FIRST.md"),
    )
