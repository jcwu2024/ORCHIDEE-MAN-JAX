"""D13 locked training roster and verified D12 parent. No physical or network changes."""

import json
from functools import lru_cache

from . import canopy_data as data
from . import forge_pool as pool
from . import succession_plan as prior
from . import succession_train as previous
from .delivery_capture import sha, verify

PLAN = "d2ba8bbcb2b17b4cc0c2cecf47cda9cc08b5be7a46cd8463f83fdea5cf081cfd"
HISTORY = "10a2fbdac5a50c10bb5916967597db693ac2f2afe553a93058db5639594dcd45"
EXTRA = "70f11510e6812083cc6d8dcf608cda4627f3d26d631b0657b0e03ff6eaf5e9b8"
TAG = "hybrid-replicate-18ece7ee"
TP = prior.RT / "transfer" / TAG
OUT = prior.RT / "outputs/research" / TAG
D12 = prior.OUT / "run-01"
SEEDS = (17, 71)
LANES = {"extend": (pool.INIT,), "seeds": SEEDS}
STEPS = {"extend": ("F4", "F5"), "seeds": ("P", "J", "F1", "F2", "F3")}
PARENT = {"P": "random", "J": "P", "F1": "J", "F2": "F1", "F3": "F2", "F4": "F3", "F5": "F4"}
PARAMS = {"m96": 78312, "intraday": 80616}


@lru_cache(maxsize=1)
def history():
    data.checked(pool.HERE / "REPLICATE_PROTOCOL.md", PLAN)
    doc = json.loads(data.checked(pool.HERE / "SUCCESSION_MANIFEST.json", HISTORY).read_bytes())
    verify(
        doc["campaign"] == prior.TAG
        and doc["protocol"] == prior.PLAN
        and doc["previous"] == prior.PREVIOUS
        and doc["execution"] == "64bab151cfda74de488d7274cdedeb34c8aa968c"
        and doc["physics"] == pool.PHYSICS
        and doc["dataset"] == prior.history()["dataset"]
        and doc["split"] == data.plan.SPLIT_SHA
        and doc["shards"] == prior.d11.SHARDS
        and doc["inputs"]["D9-007"] == prior.history()["history"]
        and doc["slurm"]["jobs"][0]["job"] == "17770537",
        "wrong D12 release",
    )
    return doc


def schedule(key):
    verify(key in PARENT, "experiment")
    stage = key[0]
    epoch = int(key[1:]) - 1 if stage == "F" else 0
    seed, order = pool.groups(stage, epoch)
    verify(
        seed == {"P": 20261228, "J": 20262228, "F": 20263228}[stage] + epoch
        and list(map(len, order)) == ([8] * 45 + [3] if stage == "P" else [4] * 90 + [3])
        and sorted(sum(order, [])) == sorted(pool.pool()),
        "wrong epoch",
    )
    return dict(stage=stage, epoch=epoch, seed=seed, order=order, schedule=list(pool.STAGES[stage]))


def lane(seed):
    verify(seed in (pool.INIT, *SEEDS), "unregistered seed")
    return "extend" if seed == pool.INIT else "seeds"


def name(seed, arm, key):
    verify(arm in pool.ARMS and key in PARENT and (seed != pool.INIT or key != "P"), "endpoint name")
    return f"s{seed}-{arm}-{key}"


def parent_files(arm):
    """Require the original array archive and last receipt, including rejected-step accounting."""
    from .succession_restore import flat_state

    doc = history()
    group = arm + "-F3"
    record = doc["packages"][group]
    base = D12 / group / "fit"
    release = data.sealed(base / "release", record["fit"])
    cfg = release["config"]
    last = previous.batch_path(base, 91).read_bytes()
    row = json.loads(last)
    verify(
        record["fit"] == doc["endpoints"][group]
        and not release["pilot"]
        and cfg["arm"] == arm
        and cfg["init"] == pool.INIT
        and cfg["experiment"] == "F3"
        and cfg["parent"] == doc["packages"][arm + "-F2"]["fit"]
        and cfg["git"] == doc["execution"]
        and cfg["dataset"] == doc["dataset"]
        and cfg["plan"] == prior.PLAN
        and cfg["split"] == doc["split"]
        and all(cfg[k] == v for k, v in schedule("F3").items())
        and release["last"] == sha(last)
        and row["config"] == sha(data.encoded(cfg))
        and row["batch"] == 91
        and row["sites"] == cfg["order"][-1]
        and release["summary"]["seen"] == 363
        and release["summary"]["batches"] == 91
        and row["step"] == release["adam"] == (272 if arm == "m96" else 273),
        "wrong F3 parent",
    )
    raw = previous.state_path(base, row).read_bytes()
    verify(flat_state(raw, row["step"], PARAMS[arm]) == record["restored"], "F3 weight or moment bytes")
    return base, row, record["fit"]


def initialize(arm, seed):
    """Parameterize only forge_method.initialize's seed. Check the 43 control on device."""
    import jax.numpy as jnp
    import numpy as np

    from . import large_boundary as decoder

    lane(seed)
    verify(arm in pool.ARMS, "arm")
    p = decoder.initialize("m96_soil", seed)
    if arm == "intraday":
        width = p["stem"][1].size
        qkv = np.random.default_rng(seed + 19531).standard_normal((width, width * 3)) / np.sqrt(width)
        p = dict(p, intraday=(jnp.asarray(qkv), jnp.zeros((width, width), dtype=qkv.dtype)))
    return p


def signature(a, info, key, parent, count):
    verify(key in STEPS[lane(a.init)], "unplanned endpoint")
    return dict(
        arm=a.arm,
        init=a.init,
        experiment=key,
        **schedule(key),
        initial=count,
        parent_stage=PARENT[key],
        parent=parent,
        plan=PLAN,
        previous=HISTORY,
        dataset=info["dataset"],
        source=info["source"],
        shards=prior.d11.SHARDS,
        supplement=EXTRA if key == "P" else None,
        split=data.plan.SPLIT_SHA,
        git=info["git"],
        run=a.output.name,
        platform={k: info[k] for k in ("jax", "jaxlib", "optax", "numpy", "version", "backend", "x64", "device")},
    )
