"""D11. Transport the frozen D10 joint inputs without executing a model on the sender."""

import argparse
import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from . import atlas_plan as plan
from . import forge_pool as pool
from . import multisoil_filters as codec
from . import net5_inventory as meta
from .delivery_capture import verify

TAG = "hybrid-canopy-7fac24de"
D10 = "c529dcd9d3c6b6241247bd960871e96a4d21d532ea1c4e522de0ce02278c9ee0"
ATLAS = meta.BASE / plan.NAME
DATES = tuple(map(str, range(1965, 2011, 5)))
# Two original teacher shards already sent to check the link. Do not duplicate them.
LOOSE = "133.0-089.0"
FIELDS = ("obs", "humrel", "qsurf", "next_humrel", "next_qsurf", "growth", "shumdiag", "stempdiag", "moisture", "roots")
FIRST_DEV = "089.0-109.0"
MISSING = "229.0-117.0"


def manifest():
    path = pool.HERE / "FORGE_MANIFEST.json"
    verify(pool.digest(path) == D10, "changed D10")
    return json.loads(path.read_bytes())


def sealed(path, pin):
    verify(json.loads((path / "complete.json").read_bytes()) == {"report": pin}, "marker mismatch")
    verify(not (path / "failure.json").exists() and pool.digest(path / "run.json") == pin, "wrong release")
    return json.loads((path / "run.json").read_bytes())


def schedule():
    plan.registered()
    seed, groups = pool.groups("F")
    verify(seed == 20263228 and list(map(len, groups)) == [4] * 90 + [3], "F schedule")
    verify(len(set(sum(groups, []))) == 363 and not set(pool.pool()).intersection(plan.DEV), "station leak")
    training = {f"train-{i:03}": g for i, g in enumerate(groups, 1)}
    dev = [FIRST_DEV] + [s for s in plan.DEV if s not in (FIRST_DEV, MISSING)]
    verify(len(dev) == 67 and MISSING in plan.DEV, "D10 availability")
    return {**training, **{f"dev-{1 + i // 4:03}": dev[i : i + 4] for i in range(0, len(dev), 4)}}


def checked(path, pin):
    verify(pool.digest(path) == pin, "changed " + str(path))
    return path


def numbers(path, pin, names=None):
    with np.load(checked(path, pin), allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if names is None else names)}


def pack_arrays(data):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name, arr in data.items():
            if arr.dtype == np.float64 and arr.ndim in (1, 2, 3):
                arr = codec.encode(name, arr)
                name = codec.PREFIX + name
            ar = io.BytesIO()
            np.lib.format.write_array(ar, arr, allow_pickle=False)
            z.writestr(member(name + ".npy", zipfile.ZIP_DEFLATED), ar.getbuffer(), compresslevel=3)
    return buf.getvalue()


def member(name, method=zipfile.ZIP_STORED):
    result = zipfile.ZipInfo(name)
    result.compress_type = method
    return result


def legacy(root, s, row):
    first = row["provider"] == meta.D2
    station = root / meta.BASE / row["provider"]
    station = station / s if first else station / "sites" / s
    labels = station / ("labels01" if first else "base-blocks") / "base"
    src = station / ("input01" if first else "input-01")
    return src, labels


def copy_station(root, archive, s, item, dev):
    """D5-D9 bit-packed shards can travel unchanged. Repack only legacy columns and dev weather."""

    def put(name, content):
        archive.writestr(member(s + "/" + name), content)

    if dev:
        verify(s in plan.DEV and "inputs" in item, "development origin")
        src = root / ATLAS / "sites" / s / "input-01"
        pin = item["inputs"]
        record = dict(site=s, inputs=pin, params=item["params"], role="dev")
    else:
        plan.fit_only([s])
        row = sealed(root / ATLAS / "sites" / s / item["index"], item["pin"])
        verify(
            row["site"] == s
            and row["role"] == "train"
            and row["physics"] == pool.PHYSICS
            and row["protocol"] == plan.PROTOCOL
            and row["eligible"]
            and row["end_clock"] == 876000
            and row["batch"] == item["batch"] == pool.pool()[s]
            and row["signed"]["passed"],
            "station index",
        )
        pin = row["pins"]["inputs"]
        record = dict(
            site=s,
            inputs=pin,
            params=row["origin"]["parameters"],
            role="train",
            index=item["pin"],
            batch=item["batch"],
            category=row["category"],
        )
        if row["provider"] not in (meta.D2, meta.D3):
            verify(row["provider"] in {*meta.SOURCES, plan.NAME}, "cache origin")
            home = root / meta.BASE / row["provider"] / "sites" / s / row["cache_dir"]
            q = sealed(home, row["pins"]["cache"])
            verify(
                q["inputs"] == pin
                and q["site"] == s
                and q["physics"] == pool.PHYSICS
                and q["format"] in (codec.FORMAT, codec.RAW),
                "cache series",
            )
            put("initial.npz", checked(home / "initial.npz", q["initial"]).read_bytes())
            for kind, keys in (("base", q["arms"]["base"]["files"]), ("forcing", q["drivers"])):
                for end in ("1995", "2010"):
                    name = f"{kind}-{end}.npz"
                    data = checked(home / name, keys[end])
                    if s != LOOSE or kind != "base":
                        put(name, data.read_bytes())
            if s == LOOSE:
                record["loose"] = q["arms"]["base"]["files"]
            return dict(record, years=q["years"], format=q["format"], cache=row["pins"]["cache"])
        src, labels = legacy(root, s, row)
    q = sealed(src, pin)
    verify(q["site"] == s and q["paper"]["parameter_readback"] == record["params"], "input version")
    put("initial.npz", checked(src / "initial.npz", q["initial"]).read_bytes())
    for ends in (DATES[:7], DATES[7:]):
        halves = [numbers(src / f"half-{k}.npz", q["blocks"][k]["half"]) for k in ends]
        weather = {}
        for key, first in halves[0].items():
            if key in ("salinity", "tide_height"):
                for part in halves:
                    np.testing.assert_array_equal(first, part[key], strict=True)
                x = first
            else:
                x = np.concatenate([part[key] for part in halves])
            weather["half." + key] = x
        put(f"forcing-{ends[-1]}.npz", pack_arrays(weather))
        del halves, weather
        if not dev:
            parts = [numbers(labels / k / "labels.npz", row["pins"]["labels"][k], FIELDS) for k in ends]
            put(f"base-{ends[-1]}.npz", pack_arrays({k: np.concatenate([p[k] for p in parts]) for k in FIELDS}))
            del parts
    return dict(record, years=q["years"], format=codec.FORMAT)


def phase():
    # Save the four repeated phases once, before platform-specific trigonometric rounding.
    from .decoder_weather import weather

    zero = np.zeros((365, 48))
    fields = dict.fromkeys(("t2m", "pb", "qair", "v", "u", "swdown", "lwdown", "rain", "precip_snow"), zero)
    a = weather(dict(fields, istp=np.arange(1, 17521).reshape(365, 48)))[..., -4:]
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def encoded(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def produce(root, home, selected):
    """A local file-only export. Never call a simulation, evaluation, device or JIT here."""
    roster = schedule()
    pins = manifest()["pins"]
    rows = sealed(root / pool.OUT / "data", pins["data"])["rows"]
    key = "scores/D9-007-01"
    dev = sealed(root / ATLAS / key, pool.history()["pins"][key])["rows"]
    verify(set(dev) == set(plan.DEV) and {s for s in dev if "weather" in dev[s]} == {MISSING}, "D9 availability")
    verify({s: x["batch"] for s, x in rows.items()} == pool.pool(), "D10 set")
    home.mkdir(exist_ok=True, parents=True)
    phases = phase()
    index = {}
    first = ["train-001", "train-091", "dev-001"]
    keys = selected or list(dict.fromkeys(first + list(roster)))
    for key in keys:
        start = time.monotonic()
        sites = roster[key]
        out = home / (key + ".zip")
        if not out.exists():
            verify(shutil.disk_usage(home).free > 80 * 2**30, "export headroom")
            tmp = out.with_suffix(f".{time.time_ns()}.pending")
            records = {}
            with zipfile.ZipFile(tmp, "x") as z:
                for s in sites:
                    records[s] = copy_station(root, z, s, (dev if s in dev else rows)[s], s in dev)
                z.writestr(member("origins.json", zipfile.ZIP_DEFLATED), encoded(records))
                z.writestr(member("phase.npy", zipfile.ZIP_DEFLATED), phases)
            tmp.rename(out)
        with zipfile.ZipFile(out) as z:
            records = json.loads(z.read("origins.json"))
            verify(set(records) == set(sites) and phases == z.read("phase.npy"), "reused shard")
            for s, r in records.items():
                verify(r["inputs"] == dev[s]["inputs"] if s in dev else r["index"] == rows[s]["pin"], "input seal")
        entry = index[key] = dict(sha256=pool.digest(out), size=out.stat().st_size, sites=sites)
        print(key, entry["sha256"], entry["size"], round(time.monotonic() - start, 3), flush=True)
    if not selected:
        record = dict(d10=D10, dataset=pins["data"], shards=index, unavailable=dev[MISSING]["weather"])
        path = home / "shards.json"
        if path.exists():
            verify(path.read_bytes() == encoded(record), "changed shard catalogue")
        else:
            path.write_bytes(encoded(record))
        print("catalogue", pool.digest(path), sum(x["size"] for x in index.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--select", nargs="+", choices=schedule())
    args = p.parse_args()
    produce(args.source, args.dest, args.select)
