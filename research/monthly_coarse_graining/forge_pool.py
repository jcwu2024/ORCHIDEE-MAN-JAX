"""D10 fixed samples. The reader of D9 is deliberately isolated from device training."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .delivery_capture import verify

HERE = Path(__file__).resolve().parent
NAME = "forge_6cba639e"
OUT = Path("outputs/research/monthly_coarse_graining") / NAME
PROTOCOL = "f0baecb3ea22acf650dbf124fe3a65b0f4f5895ca6707ade1f5515dc9a766370"
HISTORY = "8889deddfa87de5e1d39d07ca109f5cf48811acc072c6e1a8dab0bb2274f8287"
FINAL = "8f2de461165f55fef64dd999e8f2e75cf193b44c6930e2d3fd7a99ae88aae09b"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
STAGES = {"P": (50, 73, 5, 8, 0.002), "J": (2, 365, 2, 4, 1e-4), "F": (50, 365, 50, 4, 1e-4)}
ARMS = ("m96", "intraday")
INIT = 43


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(*names):
    return {k: digest(HERE / (k + ".py")) for k in names}


def history():
    verify(digest(HERE / "FORGE_PROTOCOL.md") == PROTOCOL, "D10 registration")
    path = HERE / "ATLAS_MANIFEST.json"
    verify(digest(path) == HISTORY, "D9 manifest")
    h = json.loads(path.read_bytes())
    verify(h["physics"] == PHYSICS, "D9 version")
    return h


def pool():
    # Only station identities and past training roles are required, never test observations.
    h = history()
    path = HERE / "ATLAS_TRAINING.tsv"
    verify(digest(path) == h["tables"][path.name], "training ledger")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    yes = {r["site"]: r["train_batch_hash"] for r in rows if r["in_last"] == "1"}
    verify(len(rows) == len({r["site"] for r in rows}) == 451 and len(yes) == 363, "fixed enrollment")
    return yes


def groups(stage, epoch=0):
    verify(type(epoch) is int and 0 <= epoch < 1000, "epoch")
    seed = 20261228 + 1000 * tuple(STAGES).index(stage) + epoch
    n = STAGES[stage][3]
    sites = np.random.Generator(np.random.PCG64(seed)).permutation(sorted(pool())).tolist()
    return seed, [sites[i : i + n] for i in range(0, len(sites), n)]


def original(root, site, row):
    from . import atlas_data, multisoil_net
    from .joint_common import fingerprint

    verify(pool()[site] == row["batch"], "frozen batch")
    x = atlas_data.read(root, site, row["index"], row["pin"], training=True)
    verify(fingerprint(multisoil_net.item(x, "joint")) == row["batch"], "unmatched prior training tensors")
    return x


def pack(path, ex):
    """Portable, numeric-only prefix cache. Never reconstruct daily variables into subdaily ones."""
    from . import compact_package as pkg

    c = ex.case
    # Keep the exact sampled canopy and encoded forcing, including log-rain roundoff.
    start = dict(site=c.site, column=c.column, seed=c.seed, params=ex.params)
    a = pkg.flatten(start)
    a.update({"days." + k: v for k, v in pkg.flatten(c.days).items()})
    a.update({"sample." + k: v for k, v in pkg.flatten(ex.sample).items()})
    a["obs"] = np.asarray(ex.obs)
    with path.open("xb") as f:
        np.savez(f, **a)
    return digest(path)


def unpack(path, pin):
    from . import bridge_origin_data, compact_driver, compact_package, daily_boundary, daily_fit, teacher50_data

    a = compact_package.read_npz(path, pin)

    def take(prefix):
        return {k.removeprefix(prefix): a.pop(k) for k in list(a) if k.startswith(prefix)}

    air = compact_driver.Atmosphere(**take("days.air."))
    days = compact_driver.Days(air=air, **take("days."))
    fields = daily_boundary.Fields(**take("sample.target."))
    sample = daily_fit.Sample(target=fields, **take("sample."))
    obs = a.pop("obs")
    case = bridge_origin_data.Case(days=days, **compact_package.rebuild(a))
    verify(obs.shape == (730, 6) and int(case.column.clock) == 0, "cold prefix")
    np.testing.assert_array_equal(days.end_clock, np.arange(1, 731) * 48)
    return teacher50_data.Example(case, case.params, sample, obs)


def read(root, site, catalog, *, full=False):
    verify(site in catalog["rows"] and site in pool(), "outside training pool")
    item = catalog["rows"][site]
    if full:
        return original(root, site, item)
    return unpack(root / OUT / "prefix" / (site + ".npz"), item["prefix"])


def catalog(root, pin=None):
    from . import teacher50_store as store

    r, actual = store.sealed(root / OUT / "data", pin)
    verify(
        r["protocol"] == PROTOCOL and r["history"] == HISTORY and r["fit"] == FINAL and r["physics"] == PHYSICS,
        "wrong teacher",
    )
    verify({k: v["batch"] for k, v in r["rows"].items()} == pool(), "different training population")
    return r, actual


def norm(r):
    from .daily_boundary import Norm, Scale

    return Norm(*(Scale(np.asarray(mu), np.asarray(sd)) for mu, sd in r["norm"]))
