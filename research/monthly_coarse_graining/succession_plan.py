"""D12 frozen ancestry, sampling and read-only access to D11's station-addressable shards."""

import json
import zipfile
from functools import lru_cache

from . import canopy_data as data
from . import canopy_inputs as inputs
from . import canopy_run as d11
from . import canopy_train as prior
from . import forge_checkpoint as ck
from . import forge_pool as pool
from .delivery_capture import verify

PLAN = "42f825fc1c5d65900014279c323a18507f55a5a8e392fc8dce08dc7c6e74741e"
PREVIOUS = "9f84bf283fe9ed18c79f69cb73a8481911a6b8b8fcf57aa9da35792c166e52cd"
PARENT_TAR = "c7f008e26c06557de793ce38895a5789edf641e852d496c87f5cb09b20708cec"
TAG = "hybrid-succession-67abc5fd"
RT = d11.RT
TP = RT / "transfer" / TAG
OUT = RT / "outputs/research" / TAG
OLD = d11.RESULT / "epoch-01"
ROOT = d11.TRANSFER / "evidence"
HOME = d11.TRANSFER / "data"
EPOCH = {"F2": 1, "F3": 2, "S": 0, "B": 0}
PARENT = {"F2": "F1", "F3": "F2", "S": "J", "B": "P"}


@lru_cache(maxsize=1)
def history():
    data.checked(pool.HERE / "SUCCESSION_PROTOCOL.md", PLAN)
    data.checked(pool.HERE / "CANOPY_PROTOCOL.md", prior.PLAN)
    h = json.loads(data.checked(pool.HERE / "CANOPY_MANIFEST.json", PREVIOUS).read_bytes())
    verify(
        h["protocol"] == prior.PLAN
        and h["previous_manifest"] == data.D10
        and h["dataset"] == data.manifest()["pins"]["data"]
        and h["physics"] == pool.PHYSICS
        and h["split"] == data.plan.SPLIT_SHA
        and h["shards"] == d11.SHARDS
        and h["controls"] == d11.CONTROLS
        and h["run"]["job"] == "17763511",
        "D11 identity",
    )
    return h


def schedule(experiment):
    stage = "J" if experiment == "S" else "F"
    seed, order = pool.groups("F", EPOCH[experiment])
    verify(
        seed == 20263228 + EPOCH[experiment]
        and list(map(len, order)) == [4] * 90 + [3]
        and sorted(sum(order, [])) == sorted(pool.pool()),
        "not the registered epoch",
    )
    return stage, seed, order


def parent_files(arm, label):
    """Verify just the last needed checkpoint and its bindings to the upstream release."""
    if label == "J":
        return prior.original(ROOT, arm, "J")
    if label == "P":
        base = TP / "fit" / arm / "P"
        pin = data.manifest()["fit"][arm + "-P"]
        result = data.sealed(base, pin)
        idx, count = 46, 2300
        cfg = result["config"]
        verify(
            result["batches"] == idx
            and result["step"] == count
            and result["full_update"] == 363
            and not result["pilot"]
            and cfg["stage"] == "P"
            and cfg["init"] == pool.INIT
            and cfg["schedule"] == list(pool.STAGES["P"])
            and cfg["protocol"] == pool.PROTOCOL
            and cfg["source"] == pool.source(*cfg["source"]),
            "P generation",
        )
    else:
        verify(label == "F1", "unregistered ancestor")
        base = OLD / arm / "fit"
        meta = history()["run"]["arms"][arm]
        pin = meta["fit"]
        result = data.sealed(base, pin)
        idx, count = 91, meta["step"]
        cfg = result["config"]
        verify(
            result["summary"]["batches"] == idx
            and result["summary"]["step"] == count
            and not result["pilot"]
            and cfg["stage"] == "F"
            and cfg["plan"] == prior.PLAN
            and cfg["schedule"] == list(pool.STAGES["F"])
            and cfg["git"] == history()["execution"]
            and cfg["parent"] == meta["parent"] == data.manifest()["fit"][arm + "-J"]
            and cfg["shards"] == d11.SHARDS
            and cfg["run"] == "epoch-01",
            "F1 generation",
        )
    verify(
        cfg["arm"] == arm
        and cfg["dataset"] == history()["dataset"]
        and cfg["x64"]
        and (cfg["seed"], cfg["order"]) == pool.groups(cfg["stage"]),
        "wrong start",
    )
    path = ck.folder(base, idx)
    row = data.sealed(path, result["last"])
    verify(
        row["config"] == cfg
        and row["step"] == count
        and ck.audit(row, cfg["order"][-1], cfg["stage"], idx, count - row["updates"]) == count,
        "terminal batch",
    )
    if label == "F1":
        verify(row["state"] == meta["restored"]["state"] and count == meta["restored"]["adam"], "recovery")
    data.checked(path / "state.npz", row["state"])
    return base, row, pin


def shard_map(index):
    result = {}
    for key, rec in index["shards"].items():
        if key.startswith("train-"):
            for s in rec["sites"]:
                verify(s not in result, "duplicate station")
                result[s] = key
    verify(set(result) == set(pool.pool()) and not set(result).intersection(data.plan.DEV), "wrong train pool")
    return result


class Reader:
    """Read a reshuffled station from its original archive, without copying the dataset."""

    def __init__(self, home, index, catalog):
        self.home = home
        self.index = index
        self.catalog = catalog
        self.lookup = shard_map(index)
        self.checked = {}

    def read(self, sites):
        rows, hashes = [], {}
        for s in sites:
            k = self.lookup[s]
            path = self.home / (k + ".zip")
            stat = path.stat()
            token = stat.st_ino, stat.st_size, stat.st_mtime_ns
            if k not in self.checked:
                verify(
                    path.resolve() == path and inputs.validated(self.home, k, self.index) == path, "archive identity"
                )
                self.checked[k] = token
            verify(self.checked[k] == token, "shard changed during epoch")
            with zipfile.ZipFile(path) as z:
                rows.append(inputs.decode(self.home, z, s, self.catalog["rows"][s], True))
            hashes[s] = self.index["shards"][k]["sha256"]
        return rows, hashes
