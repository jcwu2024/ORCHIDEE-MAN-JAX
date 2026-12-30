"""Content-authenticated per-site shards. No model imports in the independent reader."""

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from .plan import COMPACT, FIRST, HOLDS, JAX, PHYSICAL, PRODUCTION, ROLES, SAMPLE, SOURCE, require, sha

PLAN = "7b7e3ad1e586d08baf504026badd7ab8a363e688c649774922c8051964b124ff"
SPLIT = "ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed"
TAG = "compact-d16-formal-20261230"
RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TRANSFER = RT / "transfer" / TAG
OUTPUT = RT / "outputs/research" / TAG
VAULT = RT / "outputs/research" / "compact-d16-vault-20261230"
BASE = RT / "worktrees/compact-unified-54eef0c6-df0319fd1d2b"
BIND = dict(
    production_sha256=PRODUCTION,
    source_id=SOURCE,
    physical=PHYSICAL,
    compact_tree=COMPACT,
    jax_tree=JAX,
    split_sha256=SPLIT,
    plan=PLAN,
)
NPZ = {"origin": 136, "weather": 16, "start": 70, "annual": 70, "cut": 70, "optics": None, "labels": 54, "aux": None}
CHANNELS = ("solid_input", "snow", "freeze", "cold", "water_warning", "independent_restriction", "dry_review")


def plan(path):
    require(path.resolve(strict=True) == path, "plan alias")
    raw = path.read_bytes()
    require(sha(raw) == PLAN, "plan signature")
    m = json.loads(raw)
    require(all(m[k] == v for k, v in BIND.items() if k not in ("plan", "production_sha256")), "source signature")
    require(len(m["sites"]) == 669 and all(r["role"] in ROLES for r in m["sites"].values()), "split")
    return m["sites"]


def encode(x):
    def item(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    return (json.dumps(x, sort_keys=True, separators=(",", ":"), default=item, allow_nan=False) + "\n").encode()


def digest(path):
    require(path.resolve(strict=True) == path and path.is_file(), "invalid file")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write(path, data):
    require(path.resolve() == path and not path.is_symlink(), "output alias")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    require(digest(path) == sha(data), "write error")
    return sha(data)


def signature(fields):
    h = hashlib.sha256()
    for name, value in sorted(fields.items()):
        v = np.asarray(value)
        require(v.dtype.kind in "biuf" and np.isfinite(v).all(), name)
        h.update(repr((name, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def packet(fields):
    pin = signature(fields)
    buf = io.BytesIO()
    np.savez_compressed(buf, **fields)
    data = buf.getvalue()
    return data, dict(
        sha=sha(data),
        arrays=pin,
        bytes=len(data),
        fields=len(fields),
        raw=sum(np.asarray(v).nbytes for v in fields.values()),
    )


def decode(data, meta):
    require(meta["bytes"] == len(data) and meta["sha"] == sha(data), "NPZ signature")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files) == meta["fields"], "field count")
        z = dict(f)
    require(signature(z) == meta["arrays"] and sum(v.nbytes for v in z.values()) == meta["raw"], "array signature")
    return z


def take(data, i):
    return {k: np.asarray(v[i]) for k, v in data.items()}


def bound(m):
    return all(m[k] == v for k, v in BIND.items())


def reasons(role, flags, rejected):
    require(set(flags) == set(CHANNELS) and role in ROLES, "unknown decision")
    return [k for k in CHANNELS if flags[k]] + sorted(set(rejected))


def cover(m):
    return dict(
        first=m["first"],
        last=m["last"],
        before=m["before"],
        after=m["after"],
        prefix=str(m["first"]) + "/",
        receipt=sha(encode(m)),
        params=m["input"]["parameters"],
        njsc=m["input"]["njsc"],
        flags=m["flags"],
        eligible=m["eligible"],
        reasons=m["reasons"],
        start=m["files"]["start"]["arrays"],
        end=m["end"],
        role=m["role"],
        technical=m["technical"],
        fit_authorized=False,
        strict_water=m["strict_water"],
    )


def stage(archive, report, files):
    first = report["first"]
    require(files.keys() == NPZ.keys(), "inventory")
    prefix = f"{first}/"
    report["files"] = {}
    for k, (raw, meta) in files.items():
        report["files"][k] = meta
        archive.writestr(prefix + k + ".npz", raw)
    body = encode(report)
    archive.writestr(prefix + "run.json", body)
    archive.writestr(prefix + "receipt", sha(body) + "\n")
    return cover(report)


def verify_states(v, r):
    start, annual, cut = v["start"], v["annual"], v["cut"]
    keys = start.keys()
    require(
        keys == annual.keys() == cut.keys() and len(keys) == 70 and sum(k.startswith("column.") for k in keys) == 45,
        "complete state",
    )
    require(
        all(annual[k].shape == (5, *start[k].shape) and annual[k].dtype == start[k].dtype for k in keys), "state shape"
    )
    require(signature(take(annual, 0)) == signature(cut) and signature(take(annual, -1)) == r["end"], "cut and end")
    np.testing.assert_array_equal(annual["column.clock"], r["before"] + np.arange(1, 6) * 17520)
    require(int(start["column.clock"]) == r["before"], "opening clock")
    if r["before"] == 0:
        cold = [k for k in keys if k.startswith("column.")]
        require(signature({k: v["origin"][k] for k in cold}) == signature({k: start[k] for k in cold}), "cold state")
        require(not start["column.plant.carbon"].any(), "seed duplicated")
    return start, annual


def verify_payload(v, r):
    start, annual = verify_states(v, r)
    w, o, d, aux = v["weather"], v["origin"], v["labels"], v["aux"]
    x = r["input"]
    require(
        x["executed"] == x["effective"]
        and x["site"] == r["key"]
        and x["role"] == r["role"]
        and x["njsc"] == int(o["site.heat.njsc"].item()),
        "site",
    )
    np.testing.assert_array_equal(o["params"], x["parameters"])
    np.testing.assert_array_equal(o["site.arjv"], x["arjv"])
    np.testing.assert_array_equal(o["site.tide"], w["tide_height"])
    np.testing.assert_array_equal(w["salinity"], [x["salinity"]])
    np.testing.assert_array_equal(w["istp"], (r["before"] + np.arange(1, 87601)).reshape(1825, 48))
    np.testing.assert_array_equal(w["new_year"], np.arange(1825) % 365 == 0)
    np.testing.assert_array_equal(d["clock"], w["istp"][:, -1])
    require(d["obs"].shape == (1825, 6) and w["precip_snow"].shape == (1825, 48), "window data")
    for j, (year, source) in enumerate(zip(r["years"], x["weather"], strict=True)):
        require(
            year["year"] == r["first"] + j == source["year"]
            and year["first"] == r["before"] + 1 + 17520 * j
            and year["last"] == r["before"] + 17520 * (j + 1)
            and year["days"] == 365
            and year["forcing_sha256"] == source["original_sha"]
            and year["co2"] == source["co2"],
            "forcing",
        )
        np.testing.assert_array_equal(w["ccanopy"][365 * j : 365 * (j + 1)], year["co2"])
    require(
        len(r["years"]) == 5 and np.max(abs(d["obs"][:, 0] - d["obs"][:, 4] - d["obs"][:, 5] - d["obs"][:, 1])) < 1e-8,
        "carbon",
    )
    require(aux["bits"].shape == (1825, 48) and len(aux["heat_min"]) == 1825, "physical diagnostics")
    require(
        r["flags"]["solid_input"] == bool(w["precip_snow"].any())
        and r["flags"]["cold"] == bool(w["temp_air"].min() <= 273.15 or aux["heat_min"].min() <= 274.15),
        "domain",
    )
    require(
        r["flags"]["independent_restriction"] == (r["key"] in HOLDS)
        and r["flags"]["dry_review"] == (r["key"] == "331.0-067.0" and r["first"] == 1976),
        "risk record",
    )
    require(r["technical"] and not r["fit_authorized"] and not r["independent_certified"], "rights")
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(d[k][0, 0], start["column.fast." + k])
        np.testing.assert_array_equal(d[k][1:, 0], d["next_" + k][:-1])
    for k, p in (
        ("carbon", "plant.carbon"),
        ("roots", "fast.soil.soil.roots"),
        ("us", "fast.soil.soil.us"),
        ("moisture", "fast.soil.soil.mc"),
        ("next_humrel", "fast.humrel"),
        ("next_qsurf", "fast.qsurf"),
        ("store", "fast.soil.store"),
    ):
        np.testing.assert_array_equal(d[k][364::365], annual["column." + p])
    np.testing.assert_array_equal(d["temperature"][364::365], annual["column.fast.thermal.ptn"][:, 0, :, 1])
    np.testing.assert_array_equal(d["temp_sol"][364::365, -1], annual["column.fast.ground_temperature"])
    np.testing.assert_array_equal(d["temperature"][:, :11], d["stempdiag"][:, -1])
    require(d["carbon.valid"].all() and np.max(abs(d["carbon.balance"])) < 1e-8, "carbon validity")
    if r["eligible"]:
        require(r["rain_residual_mm"] < 1e-8 and r["strict_water"] and len(r["witness"]) == 5, "admitted gates")
        np.testing.assert_allclose(d["us"].sum(1), d["next_humrel"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(d["gpp"].sum(1), d["obs"][:, 0], atol=1e-13, rtol=1e-13)
        require(not d["gpp"][~d["active"]].any(), "inactive gpp")


def verify_shard(path, key, row, kind, code, expected=None):
    require((row["role"] == "test") == (VAULT in path.parents), "isolated read")
    pin = digest(path)
    require(expected is None or expected == pin, "station digest")
    with zipfile.ZipFile(path) as z:

        def header(prefix, member):
            raw = z.read(prefix + member)
            value = json.loads(raw)
            require(encode(value) == raw and z.read(prefix + "receipt") == (sha(raw) + "\n").encode(), "metadata")
            require(
                bound(value)
                and value["key"] == key
                and value["role"] == row["role"]
                and value["panel"] == row["panel"]
                and value["kind"] == kind
                and value["code"] == code,
                "provenance",
            )
            return value, sha(raw)

        m, root = header("", "station.json")
        seq = [SAMPLE[key]] if kind == "sample" else FIRST
        require(m["status"] == "complete" and [w["first"] for w in m["windows"]] == list(seq), "station span")
        members = {"station.json", "receipt"}
        end = None
        immutable = None
        for w in m["windows"]:
            prefix = f"{w['first']}/"
            r, ref = header(prefix, "run.json")
            require(ref == w["receipt"] and cover(r) == w and r["files"].keys() == NPZ.keys(), "window binding")
            require(
                w["before"] == (w["first"] - 1961) * 17520
                and w["after"] == w["before"] + 87600
                and w["last"] == w["first"] + 4
                and w["njsc"] == row["njsc"],
                "window identity",
            )
            require(
                (end is None or end == w["start"]) and r["verified_history"] and r["panel_days"] == row["days_digest"],
                "continuity",
            )
            require(
                r["reasons"] == reasons(row["role"], r["flags"], r["rejected"]) and r["eligible"] == (not r["reasons"]),
                "disposition",
            )
            if immutable is None:
                immutable = (r["files"]["origin"]["arrays"], r["files"]["optics"]["arrays"])
            require(immutable == (r["files"]["origin"]["arrays"], r["files"]["optics"]["arrays"]), "changed constants")
            members.update([prefix + "run.json", prefix + "receipt"])
            v = {}
            for name, meta in r["files"].items():
                file = prefix + name + ".npz"
                members.add(file)
                count = NPZ[name]
                require(count is None or meta["fields"] == count, name)
                v[name] = decode(z.read(file), meta)
            verify_payload(v, r)
            end = w["end"]
            del v
        require(
            len(z.namelist()) == len(members)
            and members == set(z.namelist())
            and all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()),
            "shard members",
        )
        return dict(
            key=key,
            role=row["role"],
            source_id=SOURCE,
            physical=PHYSICAL,
            code=code,
            kind=kind,
            njsc=row["njsc"],
            panel=row["panel"],
            sha256=pin,
            bytes=path.stat().st_size,
            receipt=root,
            windows=m["windows"],
            status=m["status"],
            strict_water=row["strict_water"],
            prior_363=row["previous"],
            independent_certified=False,
            fit_authorized=False,
            technical=True,
            job=m["job"],
            rank=m["rank"],
            wall_s=m["wall_s"],
            cpu_s=m["cpu_s"],
            rss_kib=m["rss_kib"],
        )


def publish(src, dest):
    require(src.resolve(strict=True) == src and dest.resolve() == dest and not dest.is_symlink(), "aliased archive")
    os.link(src, dest)
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
