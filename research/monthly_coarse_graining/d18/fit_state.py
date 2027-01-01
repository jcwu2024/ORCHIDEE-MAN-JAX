"""D18-01 recoverable model, AdamW, live lanes and complete D17 state. No pickle."""

import io
import json

import jax
import numpy as np

from .. import compact_package
from ..compact_carbon import CompactCarbonState
from ..d16.epoch import atomic
from ..d16.restart import fingerprint
from ..d17 import engine, exchange, model, route, train
from ..d17.split import require, sha
from . import fit_plan as fp


def stamp(state):
    return fingerprint(jax.device_get(state)._asdict())


def fields(carry):
    return compact_package.flatten(jax.device_get(carry)) if carry is not None else {}


def digest(carry):
    return fingerprint(fields(carry)) if carry is not None else None


def unflatten(arrays):
    data = arrays.copy()

    def take(prefix, cls):
        return cls(*(data.pop(prefix + "." + k) for k in cls._fields))

    x = model.State(
        take("plant", CompactCarbonState),
        take("boundary", exchange.Boundary),
        data.pop("inundation"),
        data.pop("clock"),
    )
    require(not data, "unknown live state fields")
    return x


def check(binding, epoch, rows, opt, carry):
    audit = fp.verify_epoch(binding, epoch, rows)
    require(
        len(rows) > 0 and int(opt.step) == rows[-1]["step"] and stamp(opt) == rows[-1]["after"], "optimizer mismatch"
    )
    require(
        opt.step.shape == ()
        and opt.step.dtype == np.int64
        and all(a.shape == (357857,) and a.dtype == np.float64 for a in opt[:3]),
        "parameter layout",
    )
    require((carry is not None) == bool(len(rows) % 10), "missing live state or cross-batch leak")
    if carry is not None:
        require(
            digest(carry) == rows[-1]["exit"]
            and all(a.shape[0] == rows[-1]["effective"] for a in fields(carry).values()),
            "physical restart mismatch",
        )
        np.testing.assert_array_equal(carry.clock, 87600 * (len(rows) % 10))
    return audit


def read_file(home, binding, meta):
    path = home / meta["file"]
    require(path.parent == home and path.resolve(strict=True) == path and not path.is_symlink(), "checkpoint path")
    raw = path.read_bytes()
    require(
        sha(raw) == meta["sha256"] and meta["binding"] == sha(route.encode(binding)), "checkpoint content or binding"
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        rec = json.loads(z["record"].tobytes())
        state = engine.TrainState(*(z[k] for k in engine.TrainState._fields))
        live = {k[5:]: z[k] for k in z.files if k.startswith("live.")}
        require(len(z.files) == 5 + len(live), "unexpected fields")
    carry = unflatten(live) if live else None
    epoch = rec["epoch"]
    rows = rec["rows"]
    require(
        rec["binding"] == binding
        and meta["epoch"] == epoch
        and meta["cursor"] == len(rows)
        and meta["optimizer"] == stamp(state)
        and meta["carry"] == digest(carry)
        and meta["final"] == (len(rows) == len(fp.order(epoch, binding["smoke"])))
        and meta["step"] == int(state.step)
        and rec["audit"] == check(binding, epoch, rows, state, carry),
        "resume",
    )
    return state, carry, rec


def restore(home, binding):
    meta = train.recover(home / "head.json")
    state, carry, record = read_file(home, binding, meta)
    return jax.device_put(state), carry, record, meta


def save(home, binding, epoch, rows, state, carry):
    state = jax.device_get(state)
    audit = check(binding, epoch, rows, state, carry)
    cursor = len(rows)
    final = cursor == len(fp.order(epoch, binding["smoke"]))
    head = home / "head.json"
    prev = train.recover(head) if head.exists() else None
    pin = sha(route.encode(binding))
    if prev:
        require(
            prev["binding"] == pin
            and (
                (prev["epoch"] == epoch and not prev["final"] and prev["cursor"] < cursor)
                or (prev["epoch"] + 1 == epoch and prev["final"])
            ),
            "non-monotonic write",
        )
        i = 0 if prev["final"] else prev["cursor"]
        require(rows[i]["before"] == prev["optimizer"], "wrong optimizer at save boundary")
    else:
        require(epoch == 1 and rows[0]["before"] == binding["fresh"], "wrong initial Adam")
    serial = prev["serial"] + 1 if prev else 0
    name = f"epoch-{epoch:02}.npz" if final else f"slot-{serial % 2}.npz"
    record = dict(binding=binding, epoch=epoch, rows=rows, audit=audit)
    data = io.BytesIO()
    np.savez(
        data,
        **state._asdict(),
        **{"live." + k: v for k, v in fields(carry).items()},
        record=np.frombuffer(route.encode(record), dtype=np.uint8),
    )
    raw = data.getvalue()
    meta = dict(
        serial=serial,
        file=name,
        epoch=epoch,
        step=int(state.step),
        cursor=cursor,
        final=final,
        optimizer=stamp(state),
        carry=digest(carry),
        binding=pin,
        sha256=sha(raw),
    )
    target = home / name
    if final and target.exists():
        # Interrupted publication may already have the same physical endpoint.
        # Never replace a completed endpoint or use different optimiser history.
        meta["sha256"] = sha(target.read_bytes())
        _, _, prior = read_file(home, binding, meta)
        require([x["after"] for x in prior["rows"]] == [x["after"] for x in rows], "endpoint conflict")
    else:
        atomic(target, raw)
        require(sha(target.read_bytes()) == meta["sha256"], "write verification")
    if final:
        train.sealed(home / f"epoch-{epoch:02}.json", meta)
    train.sealed(head, meta)
    return meta
