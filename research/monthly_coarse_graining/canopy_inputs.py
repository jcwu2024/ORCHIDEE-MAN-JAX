"""Load D11 shards at the compute node. No teacher fields enter an autonomous forecast."""

import io
import json
import zipfile
from functools import lru_cache

import numpy as np

from . import canopy_data as data
from . import forge_pool as pool
from .delivery_capture import verify


@lru_cache(maxsize=1)
def roster():
    return data.schedule()


def catalogue(home, digest):
    record = json.loads(data.checked(home / "shards.json", digest).read_bytes())
    verify(record["d10"] == data.D10 and record["dataset"] == data.manifest()["pins"]["data"], "wrong inventory")
    verify({k: v["sites"] for k, v in record["shards"].items()} == roster(), "shard schedule mismatch")
    verify(record["unavailable"]["reason"] == "warm no-snow forcing", "unregistered exclusion")
    return record


def validated(home, key, index):
    row = index["shards"][key]
    path = home / (key + ".zip")
    verify(path.stat().st_size == row["size"] and row["sites"] == roster()[key], "truncated or reordered shard")
    return data.checked(path, row["sha256"])


def from_npz(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        verify(len(set(z.files)) == len(z.files), "duplicate fields")
        return dict(z)


def decode(home, z, site, token, training):
    from . import bridge_origin_data, compact_package, large_eval_core, multisoil_cache
    from . import teacher50_source as source

    rec = json.loads(z.read("origins.json"))[site]
    verify(rec["site"] == site and rec["role"] == ("train" if training else "dev"), "station binding")
    verify(rec["format"] in (data.codec.FORMAT, data.codec.RAW), "unknown compression")
    if training:
        verify(site in pool.pool() and rec["index"] == token["pin"] and rec["batch"] == token["batch"], "D10 origin")
    else:
        verify(site in data.plan.DEV and rec["inputs"] == token["inputs"] and rec["params"] == token["params"], "dev")
    start = compact_package.rebuild(from_npz(z.read(site + "/initial.npz")))
    verify(set(start) == {"site", "params", "column", "seed"}, "cold state")
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["params"], rec["params"])
    np.testing.assert_array_equal(start["site"].heat.njsc, [data.plan.SITES[site]])

    def arrays(kind, end):
        name = kind + "-" + end + ".npz"
        if site == data.LOOSE and kind == "base":
            pin = rec["loose"][end]
            x = compact_package.read_npz(home / (site + "-" + name), pin)
        else:
            x = from_npz(z.read(site + "/" + name))
        return data.codec.unpack(x) if rec["format"] == data.codec.FORMAT else x

    parts = [multisoil_cache.split(arrays("forcing", end), "half") for end in ("1995", "2010")]
    days = source.check_weather(source.join(parts), rec["years"], start)
    del parts
    # Only replace rounded trigonometric channels by the original D10 sender's exact phase.
    # Every non-calendar field comes directly from the signed driver. Check all 50 years.
    phase = np.load(io.BytesIO(z.read("phase.npy")), allow_pickle=False)
    verify(phase.shape == (365, 48, 4) and phase.dtype == np.float64, "phase layout")
    for i in range(0, 18250, 365):
        a = days.met[i : i + 365, :, -4:]
        np.testing.assert_allclose(a, phase, rtol=0, atol=2e-15)
        a[...] = phase
    case = bridge_origin_data.Case(**start, days=days)
    verify(large_eval_core._admit(case) == 18250, "cold noleap calendar")
    if not training:
        return case

    from . import daily_boundary, daily_joint, joint_common
    from .compact_water import texture_matches

    verify(texture_matches(case.site.water, case.site.heat.njsc), "soil mismatch")
    fields = multisoil_cache.join(
        [{k: a[k] for k in data.FIELDS} for a in (arrays("base", t) for t in ("1995", "2010"))]
    )

    def ends(k):
        # Same end-of-interval target as daily_fit.sample, skipping unused conditional features.
        return np.concatenate((fields[k][:, 1:], fields["next_" + k][:, None]), axis=1)

    boundary = daily_boundary.Fields(
        ends("humrel"), ends("qsurf"), fields["growth"], fields["stempdiag"], fields["shumdiag"]
    )
    target = daily_joint.Target(fields["obs"], boundary, fields["moisture"], fields["roots"])
    row = case.site, case.column, np.asarray(rec["params"]), case.seed, days, target
    # Includes tree structure, finite check, 158 dtypes, shapes and every byte.
    verify(joint_common.fingerprint(row) == token["batch"] == pool.pool()[site], "D10 tensor mismatch " + site)
    return row


def training(home, index, catalog, i, sites):
    key = f"train-{i:03}"
    verify(roster()[key] == sites, "unplanned sample order")
    with zipfile.ZipFile(validated(home, key, index)) as z:
        return [decode(home, z, s, catalog["rows"][s], True) for s in sites]


def development(home, index, s, ref, seen):
    verify(s in data.plan.DEV and s != data.MISSING, "not an available developer")
    (key,) = [k for k, v in roster().items() if s in v]
    verify(key.startswith("dev-"), "training spill")
    if key not in seen:
        validated(home, key, index)
        seen.add(key)
    with zipfile.ZipFile(home / (key + ".zip")) as z:
        return decode(home, z, s, ref, False)
