"""Append-only weights and Adam state. A restart replays no uncommitted optimizer history."""

import json
from pathlib import Path

import numpy as np

from . import large_boundary, shared_fit
from . import large_schedule as plan
from . import teacher50_store as store
from .delivery_capture import sha, verify


def fingerprint(record):
    return sha(
        json.dumps(record, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")
    )


def name(step):
    verify(type(step) is int and step >= 0, "invalid checkpoint step")
    return f"step-{step:05d}"


def published(folder):
    """Partial directories are not checkpoints, even if the arrays were completely written."""
    return sorted(p for p in folder.glob("step-?????") if (p / "complete.json").is_file())


def save(folder, signature, step, p, norm, moments, history):
    import jax

    verify(len(history) == step and (not history or history[-1]["step"] == step), "history length")
    item = folder / name(step)
    item.mkdir(exist_ok=False)
    hashes = {}
    for label, value in (("network", (p, norm)), ("adam", moments)):
        path = item / (label + ".npz")
        hashes[label] = shared_fit.save_tree(path, value)
        restored = shared_fit.load_tree(path, hashes[label], value)
        jax.tree.map(np.testing.assert_array_equal, restored, value)
    stamp = dict(step=step, signature=signature, history=fingerprint(history), **hashes)
    digest = store.seal(item, stamp)
    return dict(digest=digest, **stamp)


def load(folder, digest, signature, step, model, norm):
    import jax

    directory = folder / name(step)
    stamp, _ = store.sealed(directory, digest)
    verify(stamp["signature"] == signature and stamp["step"] == step, "checkpoint identity")
    template = large_boundary.initialize(model, seed=plan.SEED)
    p, restored = shared_fit.load_tree(directory / "network.npz", stamp["network"], (template, norm))
    jax.tree.map(np.testing.assert_array_equal, restored, norm)
    return p, stamp


def resume(previous, digest, signature, model, norm, init, steps):
    """Read an interrupted attempt only with the independently supplied last seal."""
    previous = Path(previous)
    folders = published(previous)
    verify(folders and not (previous / "complete.json").exists(), "resume requires an incomplete attempt")
    last = folders[-1]
    step = int(last.name[5:])
    verify(0 <= step <= len(steps), "resume step")
    p, stamp = load(previous, digest, signature, step, model, norm)
    moments = shared_fit.load_tree(last / "adam.npz", stamp["adam"], init(p))
    rows = []
    if step:
        with (previous / "history.jsonl").open(encoding="utf8") as stream:
            for i in range(step):
                item = json.loads(next(stream))
                verify(item["step"] == i + 1 and tuple(item["key"]) == tuple(steps[i]), "resume sample order")
                rows.append(item)
    verify(fingerprint(rows) == stamp["history"], "changed optimizer history")
    return p, moments, rows


def append(stream, row):
    print(json.dumps(row, separators=(",", ":"), ensure_ascii=True, allow_nan=False), file=stream, flush=True)


def history(folder, step, digest):
    rows = [json.loads(x) for x in (folder / "history.jsonl").read_bytes().splitlines()]
    verify(len(rows) == step and fingerprint(rows) == digest, "training history digest")
    return rows
