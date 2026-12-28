"""Append-only D10 batch receipts. Resume only from a complete optimizer and coverage chain."""

from pathlib import Path
from time import time_ns

import numpy as np

from . import forge_pool as spec
from . import shared_fit, teacher50_store
from .delivery_capture import verify


def home(root, arm, stage):
    verify(arm in spec.ARMS and stage in spec.STAGES, "unknown endpoint")
    return root / spec.OUT / "fit" / arm / stage


def folder(base, i):
    verify(type(i) is int and i > 0, "batch number")
    return Path(base) / f"batch-{i:03}"


def signature(info, arm, stage, parent):
    seed, order = spec.groups(stage)
    return dict(
        protocol=spec.PROTOCOL,
        dataset=info["dataset"],
        source=info["source"],
        arm=arm,
        init=spec.INIT,
        stage=stage,
        epoch=0,
        seed=seed,
        order=order,
        schedule=list(spec.STAGES[stage]),
        parent=parent,
        device=info["device"],
        backend=info["backend"],
        x64=info["x64"],
        jax=info["jax"],
        optax=info["optax"],
    )


def audit(r, sites, stage, i, initial):
    years, length, count, batch, _ = spec.STAGES[stage]
    slots = years * 365 // (length * count)
    verify(0 < len(sites) <= batch and r["sites"] == sites and r["batch"] == i, "wrong group")
    verify(r["initial"] == initial and len(r["records"]) == slots, "missing opportunities")
    committed = 0
    for k, x in enumerate(r["records"]):
        verify(
            x["begin"] == 1 + length * count * k and x["end"] == length * count * (k + 1) and x["segments"] == count,
            "window gap",
        )
        if x["updated"]:
            verify(committed == k and len(x["loss"]) == len(sites), "unexpected update after trajectory failure")
            committed += 1
        else:
            verify(bool(x.get("failure")), "missing rejection reason")
    verify(r["step"] == initial + committed and r["updates"] == committed, "Adam clock")
    return r["step"]


def chain(base, config):
    order = config["order"]
    verify(order == spec.groups(config["stage"])[1], "sampling changed")
    steps, rows, link = 0, [], None
    for i, sites in enumerate(order, 1):
        d = folder(base, i)
        if not (d / "complete.json").exists():
            break
        r, pin = teacher50_store.sealed(d)
        verify(r["previous"] == link and r["config"] == config, "checkpoint branch")
        steps = audit(r, sites, config["stage"], i, steps)
        verify(spec.digest(d / "state.npz") == r["state"], "checkpoint digest")
        rows.append(r)
        link = pin
    seen = [p for p in base.glob("batch-*/complete.json")]
    verify(len(seen) == len(rows), "noncontiguous batch receipts")
    return rows, link


def adam_count(moments):
    # chain(clip, adam) nests Adam's two transforms under the second chain element.
    return int(moments[1][0].count)


def save(base, r, weights, moments):
    import jax

    i = r["batch"]
    d = folder(base, i)
    # An interrupted temporary directory is ignored but retained, never reused or overwritten.
    work = base / f"pending-{i}-{time_ns()}"
    work.mkdir()
    verify(not d.exists(), "immutable committed batch")
    state = weights, moments
    verify(adam_count(moments) == r["step"], "Adam step")
    r["state"] = shared_fit.save_tree(work / "state.npz", state)
    back = shared_fit.load_tree(work / "state.npz", r["state"], state)
    jax.tree.map(np.testing.assert_array_equal, state, back)
    pin = teacher50_store.seal(work, r)
    work.rename(d)
    return pin


def restore(base, row):
    from . import forge_method, forge_steps

    p = forge_method.initialize(row["config"]["arm"])
    opt = forge_steps.optimizer(row["config"]["stage"]).init(p)
    path = folder(base, row["batch"]) / "state.npz"
    result = shared_fit.load_tree(path, row["state"], (p, opt))
    verify(adam_count(result[1]) == row["step"], "restored Adam step")
    return result


def endpoint(root, arm, stage, data_pin):
    base = home(root, arm, stage)
    release, pin = teacher50_store.sealed(base)
    c = release["config"]
    verify(
        c["arm"] == arm
        and c["stage"] == stage
        and c["dataset"] == data_pin
        and c["protocol"] == spec.PROTOCOL
        and c["source"] == spec.source(*c["source"]),
        "endpoint binding",
    )
    rows, link = chain(base, c)
    verify(
        len(rows) == len(c["order"]) and release["last"] == link and release["step"] == rows[-1]["step"],
        "only a complete epoch is eligible",
    )
    return restore(base, rows[-1])[0], pin
