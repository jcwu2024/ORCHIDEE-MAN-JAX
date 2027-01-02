"""Read-only source identities for the D18-01 fixed forward evaluation."""

import hashlib
import json
from pathlib import Path

FIT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/hybrid-d18-fit-01/run-01")
CODE = "91fed85f49781976b26fcc114975f57dfbba1a4d"
PINS = {
    "binding.json": "0119bb736e172b0f199c3e10070f07f57e3b7f7cadea822981b04099f87401e7",
    "epoch-02.json": "46bc44f431224e82e07f17d08243764d96c3739bfb5b7528eeee4ac9a5d89dcb",
    "epoch-02.npz": "69e339fc80595553dee9bc077423acf030027a6995f105754aef21081969adcd",
    "epoch-03.json": "1b5c962157f7c79ecc3ba41f3496e0c8bae854e907e291be2f0a06afb55c1f9c",
    "epoch-03.npz": "a9d81899560af6ab9a704164034c067cacb814839b4562c11c830656ea12141e",
    "validation-02.json": "42d7afb5fe253bf5f3caa9fc5556b2de54a2f58c7b92557c2efc0887bdeeffb7",
    "validation-03.json": "f21c651e8e4e0fe2a0ca1d834b055d20da6d7dd30727aeb3fb662f94b74fe580",
}
EPOCHS = (2, 3)
WIDTH = 16
GROUPS = ("validation", "train")
BIND = "5a936534e23be9fc787481e0d10fe1226419a17be24ba96b6e966115aee62656"
TOL = 1e-6


def checked(path, name):
    p = path / name
    if p.resolve(strict=True) != p or hashlib.sha256(p.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError("unexpected endpoint " + name)
    return p


def signed(root, name):
    record = json.loads(checked(root, name).read_bytes())
    raw = json.dumps(record["payload"], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or (name == "binding.json" and record["sha256"] != BIND):
        raise ValueError("signature " + name)
    return record["payload"]


def weights(root, epoch, validation):
    import numpy as np

    from ..d17.split import require

    require(epoch in EPOCHS, "unassigned epoch")
    pin = signed(root, f"epoch-{epoch:02}.json")
    val = signed(root, f"validation-{epoch:02}.json")
    name = f"epoch-{epoch:02}.npz"
    require(
        pin["epoch"] == epoch
        and pin["final"]
        and pin["step"] == 170 * epoch
        and pin["file"] == name
        and pin["binding"] == BIND
        and val["weights"] == pin["sha256"] == PINS[name]
        and val["results"]["strict"] == 67
        and set(val["results"]["rows"]) == set(validation),
        "checkpoint, validation or cohort mismatch",
    )
    with np.load(checked(root, name), allow_pickle=False) as z:
        require(int(z["step"]) == pin["step"], "weight step")
        w = z["weights"]  # No online predictions, optimizer or journal.
    require(w.shape == (357857,) and w.dtype == np.float64 and np.isfinite(w).all(), "vector")
    w.setflags(write=False)
    return w, val["results"]["rows"]


def blocks(groups):
    train, valid = groups["train"], groups["validation"]
    if not (len(train) == 535 and len(valid) == 67 and len(set(train + valid)) == 602):
        raise ValueError("cohort overlap or denominator")
    return [
        (group, i // WIDTH, groups[group][i : i + WIDTH])
        for group in GROUPS
        for i in range(0, len(groups[group]), WIDTH)
    ]


def label(group, index, epoch):
    if group not in GROUPS or epoch not in EPOCHS:
        raise ValueError("unassigned role or epoch")
    return f"{group}-{index:02}-e{epoch:02}"
