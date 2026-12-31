"""Small numeric, crash-consistent checkpoints. Single writer per training namespace."""

import json
import os
import time

import jax
import numpy as np

from ..d16.epoch import atomic
from ..d16.restart import fingerprint
from ..forge_pool import digest
from . import c_config, plan, route
from .engine import TrainState
from .split import require


def inspect_record(binding, schedule, rows, step):
    require(binding.get("loss") == c_config.binding(), "checkpoint does not use the registered C scales")
    epoch = schedule["epoch"]
    order = plan.order(binding["keys"], binding["batch"], epoch)
    if "policy" in binding:
        require(all(r.get("policy") == binding["policy"] for r in rows), "missing batch transaction evidence")
    audit = plan.progress(schedule, order, rows)
    require(c_config.grouped(rows)["windows"] == audit["counts"]["updated"]["windows"], "loss coverage")
    require(int(step) == schedule["accepted"] + audit["actual_updates"], "Adam step")
    return dict(
        binding=binding, schedule=schedule, rows=rows, plan=plan.describe(binding["keys"], binding["batch"], epoch)
    )


def save(home, binding, schedule, rows, state, *, final=False):
    """Rotate two slots for batches. Pin every epoch endpoint, including its Adam moments."""
    home.mkdir(parents=True, exist_ok=True)
    host = jax.device_get(state)._asdict()
    record = inspect_record(binding, schedule, rows, host["step"])
    if final:
        require(record["plan"]["batches"] == len(rows), "premature epoch")
    head = home / "head.json"
    prior = json.loads(head.read_bytes()) if head.exists() else {}
    serial = prior.get("serial", -1) + 1
    name = f"epoch-{schedule['epoch'] + 1:02}.npz" if final else f"slot-{serial % 2}.npz"
    target = home / name
    meta = dict(
        serial=serial,
        file=name,
        epoch=schedule["epoch"],
        cursor=len(rows),
        final=final,
        state=fingerprint(host),
        binding=route.sha(route.encode(binding)),
    )
    if prior:
        require(prior["binding"] == meta["binding"], "different training run")
        require(
            (not prior["final"] and meta["epoch"] == prior["epoch"] and len(rows) > prior["cursor"])
            or (prior["final"] and meta["epoch"] == prior["epoch"] + 1),
            "non-monotone checkpoint",
        )
    work = home / (".write-" + str(time.time_ns()))
    with work.open("xb") as f:
        np.savez(f, record=np.frombuffer(route.encode(record), dtype=np.uint8), **host)
        f.flush()
        os.fsync(f.fileno())
    if final and target.exists():
        # A power loss between endpoint write and pointer commit: only adopt the same scientific state.
        with np.load(target, allow_pickle=False) as z:
            saved = json.loads(z["record"].tobytes())
            require(
                saved["binding"] == binding
                and saved["schedule"] == schedule
                and fingerprint({k: z[k] for k in host}) == meta["state"],
                "existing different endpoint",
            )
        work.unlink()
    else:
        os.replace(work, target)
    meta["sha256"] = digest(target)
    if final:
        atomic(home / (target.stem + ".json"), route.encode(meta))
    atomic(head, route.encode(meta))
    return meta


def restore(home, binding, template, head="head.json"):
    meta = json.loads((home / head).read_bytes())
    expected = f"epoch-{meta['epoch'] + 1:02}.npz" if meta["final"] else f"slot-{meta['serial'] % 2}.npz"
    require(meta["file"] == expected and meta["binding"] == route.sha(route.encode(binding)), "identity")
    path = home / expected
    require(digest(path) == meta["sha256"], "checkpoint bytes")
    with np.load(path, allow_pickle=False) as z:
        require(sorted(z.files) == sorted((*TrainState._fields, "record")), "checkpoint fields")
        host = {k: z[k] for k in TrainState._fields}
        data = json.loads(z["record"].tobytes())
    for k, x in host.items():
        a = getattr(template, k)
        require(x.shape == a.shape and x.dtype == a.dtype, "array metadata")
    require(fingerprint(host) == meta["state"] and data["binding"] == binding, "weights or Adam")
    schedule = data["schedule"]
    rows = data["rows"]
    require(meta["epoch"] == schedule["epoch"] and len(rows) == meta["cursor"], "epoch cursor")
    require(data == inspect_record(binding, schedule, rows, host["step"]), "plan or progress")
    require(not meta["final"] or data["plan"]["batches"] == len(rows), "short checkpoint")
    return jax.device_put(TrainState(**host)), schedule, rows, meta
