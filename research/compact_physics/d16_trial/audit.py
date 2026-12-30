"""Read-only audit of the two trial receipts and three archived 331 days. No model execution."""

import base64
import csv
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from adapter import D16, LEGACY, PHYSICAL, SOURCE, compare, encode, fingerprint, pkg, read, sha, unpack, verify

PINS = {
    "reader-01.json": "4607f4e28b179e1d3d2fdff69efef2a4987c12c5dc37a4f2b0387b94059c73af",
    "loss-01.json": "a81bd7b7572b3badb5c1720617ea906cbb6d03eb64e7967e563de7be45a3e3ac",
    "site/clock-01.log": "a771deddd94dd45651b80433888a7fde7337599b4e7b20d8c69e693e387c5484",
    "review/r02.json": "12e2ee0a8f4aa90a6ec70b298f71893ea110e6b9a29213b1dc1a3a0fd5542181",
    "followup-02/index.json": "619ae8752a7917539c8d2b89122065c21d62a147f71ef68bc7605289b7aa923b",
}


def original(base, name):
    data = (base / name).read_bytes()
    verify(sha(data) == PINS[name], name)
    return data


def table(dest, name, rows):
    with (dest / name).open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, rows[0].keys(), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def clocks(home, both, linux):
    log = original(home, "site/clock-01.log").decode("utf-8-sig").splitlines()
    signature = [s.split()[2] for s in log if s.startswith("without-calendar ")]
    (signal,) = [s.split()[1] for s in log if s.startswith("phase64 ")]
    phase = np.frombuffer(base64.b64decode(signal, validate=True), "<f8").reshape(413, 2)
    rows = []
    for batch, pin, partial in zip(both, linux["batch"], signature, strict=True):
        x = pkg.flatten(batch)
        met = x["days.met"]
        verify(fingerprint({**x, "days.met": met[..., :9]}) == partial, "non-calendar bytes")
        # Only reconstruct the hash, never use this scratch array for inference.
        scratch = met.copy()
        scratch[..., 9:11] = phase[:48]
        scratch[..., 11:] = np.tile(phase[48:], (5, 1))[:, None, :]
        verify(fingerprint({**x, "days.met": scratch}) == pin, "Linux batch")
        delta = abs(met[..., 9:] - scratch[..., 9:])
        rows.append(
            dict(
                changed=(delta > 0).sum((0, 1, 2)).tolist(),
                maximum=delta.max((0, 1, 2)).tolist(),
                without_calendar=partial,
                linux_batch=pin,
            )
        )
    return rows


def modules(hybrid, remote):
    paths = {k: k.replace(".", "/") + ("/__init__.py" if k.endswith(".d16") else ".py") for k in remote}
    verify(len(paths) == 99 and all(k.startswith("research.monthly_coarse_graining.") for k in paths), "package")
    archive = subprocess.check_output(["git", "-C", str(hybrid), "archive", "--format=tar", D16, "--", *paths.values()])
    with tarfile.open(fileobj=io.BytesIO(archive)) as git:
        for k, path in paths.items():
            verify(sha(git.extractfile(path).read()) == remote[k], k)
    return len(paths)


def losses(ds, linux):
    old = json.loads(original(ds, "review/r02.json"))["update"]
    run = linux["objective"]
    check = old["binding"]
    verify(
        check["order"] == linux["readback"]["order"]
        and check["weights"] == run["weights"]
        and check["source"] == LEGACY
        and old["names"] == run["names"],
        "r02 binding",
    )
    verify(old["loss"] == run["atlas"]["loss"], "baseline")
    result = {"source": check}
    for arm in ("atlas", "unified"):
        v = run[arm]
        verify(v["clock"] == [87600, 175200] and old["events"] == v["events"], arm)
        result[arm] = dict(
            loss=v["loss"],
            difference=v["loss"] - old["loss"],
            maxima={
                k: float(abs(np.asarray(v[k]) - np.asarray(old[k])).max()) for k in ("terms", "prediction", "target")
            },
        )
    return result


def station(home, old, site, first, batch, rows):
    d = home / (site + "-01")
    m = json.loads((d / "run.json").read_bytes())
    meta = m["input"]
    root = "atlas_f5e254c1/sites/" + site + "/"
    base = "labels-01/base/"
    last = first + 4

    def origin(name):
        return json.loads(old.read(root + name + "/run.json"))

    source = origin("input-01")
    labels = origin("labels-01")
    for header, fields in [
        (source, ("effective", "materials", "date0", "forcing_indices", "seed_gC", "njsc")),
        (labels, ("controls", "materials", "njsc")),
    ]:
        for field in fields:
            verify(header[field] == meta[field], field)

    def archived(key):
        return unpack(old.read(root + key + ".npz"))

    def trial(key):
        return unpack((d / (key + ".npz")).read_bytes())

    prior = archived("input-01/initial")
    native = trial("start")
    annual = trial("annual")
    start = {k: v for k, v in native.items() if k.startswith("column.")}
    left = archived(base + str(first - 1) + "/end") if first > 1961 else {k: prior[k] for k in start}
    weather = trial("weather")
    obs = trial("labels")
    legacy = archived(base + str(last) + "/labels")
    np.testing.assert_array_equal(weather["istp"].ravel(), m["before"] + np.arange(1, 87601))
    np.testing.assert_array_equal(np.flatnonzero(weather["new_year"]), np.arange(0, 1825, 365))
    np.testing.assert_array_equal(obs["clock"], weather["istp"][:, -1])
    for k, label in (("humrel", "supply"), ("qsurf", "qsurf")):
        np.testing.assert_array_equal(obs[k][0, 0], native["column.fast." + k])
        np.testing.assert_array_equal(obs[k][1:, 0], obs["next_" + k][:-1])
        np.testing.assert_array_equal(
            getattr(batch.target, label)[tuple(SOURCE).index((site, first))],
            np.column_stack((obs[k][:, 1:], obs["next_" + k])),
        )
    for k, dest in (
        ("carbon", "plant.carbon"),
        ("roots", "fast.soil.soil.roots"),
        ("us", "fast.soil.soil.us"),
        ("moisture", "fast.soil.soil.mc"),
        ("next_humrel", "fast.humrel"),
        ("next_qsurf", "fast.qsurf"),
    ):
        np.testing.assert_array_equal(obs[k][364::365], annual["column." + dest])
    np.testing.assert_array_equal(obs["temperature"][364::365], annual["column.fast.thermal.ptn"][:, 0, :, 1])
    groups = dict(
        origin=compare(prior, trial("origin")),
        weather=compare(archived("input-01/half-" + str(last)), weather),
        start=compare(left, start),
        end=compare(archived(base + str(last) + "/end"), {k: v[-1] for k, v in annual.items() if k in start}),
        labels=compare(legacy, obs),
    )
    verify([len(x) for x in groups.values()] == [136, 16, 45, 45, 54], "trial layout")
    for kind, diff in groups.items():
        for k, v in sorted(diff.items()):
            rows.append(dict(site=site, group=kind, name=k, **v))
    detail = {}
    for k in ("shumdiag", "stempdiag", "temp_sol", "temperature"):
        delta = abs(obs[k] - legacy[k])
        idx = np.argwhere(delta > 1e-8)
        detail[k] = dict(scalars=len(idx), days=len(set(idx[:, 0].tolist())))
    detail["daily_duplicate"] = int((abs(obs["temperature"][:, :11] - legacy["temperature"][:, :11]) > 1e-8).sum())
    clocks = set()
    work = {"ordinary": 0.0, "capture": 0.0, "repeat": 0.0}
    for call in m["calls"]:
        kind = "ordinary" if call["kernel"].startswith("plain") else "capture"
        key = kind, call["clock"]
        work["repeat" if key in clocks else kind] += call["wall_s"]
        clocks.add(key)
    w = m["witness"]
    return dict(
        start=m["start_from"],
        params=meta["parameters"],
        arjv=meta["arjv"],
        soil=meta["njsc"],
        old_input=source["git"],
        old_labels=labels["git"],
        old_platform=labels["platform"],
        count={
            k: sum(row[k]["values"] for row in w if k in row)
            for k in ("ordinary", "continued", "restored", "january", "december", "history")
        },
        changed={k: [field for field, value in group.items() if value["changed"]] for k, group in groups.items()},
        detail=detail,
        carbon_residual=max(row["carbon"] for row in w),
        min_soil=min(row["min_soil"] for row in w),
        signed_store_days=sum(row["signed_store"] for row in w),
        max_errors={
            k: max(row["balance"][k] for row in w)
            for k in ("grid_residual", "layer_residual", "max_supply_gap", "energy_peak")
        },
        bytes=sum(v["bytes"] for v in m["files"].values()),
        labels_bytes=m["files"]["labels"]["bytes"],
        wall_s=m["wall_s"],
        cpu_s=m["cpu_s"],
        rss_kib=m["rss_kib"],
        prepare_s=m["prepared"],
        kernel_s=work,
        build_s={k: sum(x[k]["wall_s"] for x in m["builds"].values()) for k in ("lower", "compile")},
    )


def event(unified, previous):
    site = "331.0-067.0"
    index = json.loads(original(unified, "followup-02/index.json"))
    edges = (unified / "followup-02/edges.tsv").read_bytes()
    verify(sha(edges) == index["files"]["edges"], "event register")
    lines = {
        int(r["day"]): r
        for r in csv.DictReader(edges.decode("utf-8-sig").splitlines(), delimiter="\t")
        if r["site"] == site
        and r["year"] == "1980"
        and r["day"] in ("88", "89", "90")
        and r["trigger"].startswith("numeric+")
    }
    # Read this train member only. No traversal of target groups.
    with tarfile.open(previous / "seals/17769158-train-40.tar", "r:") as f:
        old = f.extractfile("train/" + site + "/evidence.zip").read()
    new = (unified / "panel-01/train" / site / "column.zip").read_bytes()
    verify(
        sha(old) == "bcbd705eb3b9b9e0c5d6bf401a6c9e83ffdaee33aeacdcad96757924a16374a9"
        and sha(new) == "e201c5135f34da86bac9c449b591a509e3466154dd29161d9f3b150886c599cf",
        "331 signatures",
    )
    with zipfile.ZipFile(io.BytesIO(old)) as x, zipfile.ZipFile(io.BytesIO(new)) as y:
        a, b = [json.loads(p.read("run.json")) for p in (x, y)]
        verify(
            a["candidate"].startswith("587ed91e")
            and b["code"] == PHYSICAL
            and a["site"] == b["key"] == site
            and b["role"] == "train"
            and a["control"]["passed"]
            and a["control"]["bits_different"] == 0,
            "331 provenance",
        )
        for key in (
            "effective",
            "njsc",
            "date0",
            "forcing_indices",
            "salinity",
            "tide",
            "seed_gC",
            "materials",
            "controls",
        ):
            verify(a[key] == b["input"][key], key)
        d = unpack(x.read("plain/daily.npz"))
        h = unpack(y.read("history.npz"))
    rows = []
    for day in (88, 89, 90):
        i = 19 * 365 + day - 1
        k = (i + 1) * 48
        row = lines[day]
        verify(d["clock"][i] == h["clock"][i] == k == int(row["k"]), "331 clock")
        if rows:
            verify(
                h["supply_first"][i] == h["supply_end"][i - 1] and h["roots_first"][i] == h["active_roots"][i - 1],
                "continuity",
            )
        # Bits from df0319fd, renewal/events.py BITS and summarize.
        bits = h["bits"][i].astype(np.uint32)
        verify(not np.any(bits & sum(1 << n for n in (0, 5, 7, 8, 9, *range(18, 25)))), "unexpected snow, ice or check")

        def slots(pos):
            return (np.flatnonzero(bits & (1 << pos)) + 1).tolist()

        cut = slots(27)
        verify(len(cut) == int(row["root_cut_slots"]) and (not cut or cut[0] == int(row["root_cut_first"])), "root cut")
        verify(
            len(slots(13)) == int(row["positive_gpp_slots"]) and len(slots(16)) == int(row["under_mcr_slots"]), "flags"
        )
        prior = np.flatnonzero(d["roots"][i] > 0) + 1
        verify(len(prior) == d["ledger.active_roots"][i], "root count")
        info = dict(
            site=site,
            year=1980,
            day=day,
            k=k,
            old_positive_layers=prior.tolist(),
            new_roots_in=h["roots_first"][i],
            new_root_cut_k=[k + s - 48 for s in cut],
            old_water_available=d["ledger.water_available"][i],
            new_supply_in_steps=len(slots(10)),
            new_supply_out_steps=len(slots(11)),
            new_supply_in=h["supply_first"][i],
            new_supply_out=h["supply_end"][i],
            new_positive_gpp_steps=len(slots(13)),
            new_undertarget_steps=len(slots(16)),
            new_uptake=h["uptake"][i],
            new_uptake_error=h["uptake_error"][i],
            new_us_gap=h["us_gap"][i],
            new_soil_error=h["soil"][i],
            old_soil_error=d["ledger.soil"][i],
        )
        verify(
            info["new_supply_in"] == float(row["supply_in"]) and info["new_supply_out"] == float(row["supply_out"]),
            "supply",
        )
        for arm, roots, growth, obs in (
            ("old", len(prior), d["carbon.growth_water"][i], d["obs"][i]),
            ("new", h["active_roots"][i], h["growth_water"][i], h["days"][i, :6]),
        ):
            fields = dict(
                roots=roots,
                growth_water=growth,
                **dict(zip(("gpp", "npp", "AGB", "BGB", "maint", "growth_resp"), obs, strict=True)),
            )
            for name, value in fields.items():
                key = arm + "_" + name
                verify(value == float(row[key]), key)
                info[key] = value
            verify(abs(obs[0] - obs[4] - obs[5] - obs[1]) < 1e-12, "carbon identity")
        for name in ("growth_water", "gpp", "npp", "maint", "growth_resp"):
            info["delta_" + name] = info["new_" + name] - info["old_" + name]
        rows.append(info)
    return rows


def main(home, ds, hybrid, dest):
    win = json.loads(original(home, "reader-01.json"))
    linux = json.loads(original(home, "loss-01.json"))
    manifest = json.loads((ds / "deploy/sample.json").read_bytes())
    verify(
        manifest["sha256"] == LEGACY and manifest["members"] == win["pins"] == linux["readback"]["pins"],
        "sample manifest",
    )
    verify(sha(encode(linux["readback"])) == linux["verification"], "reader")
    sample = ds / "deploy/sample.zip"
    verify(manifest["bytes"] == sample.stat().st_size, "stored size")
    local, both, _ = read(home, sample)
    verify(sha(encode(local)) == PINS["reader-01.json"], "local reread")
    checks = dict(
        calendar=clocks(home, both, linux),
        source_modules=modules(hybrid, linux["modules"]),
        loss=losses(ds, linux),
        pins=PINS,
        release=False,
        training=False,
    )
    rows = []
    with zipfile.ZipFile(sample) as old:
        for name, pin in manifest["members"].items():
            verify(sha(old.read(name)) == pin, name)
        for site, first in SOURCE:
            checks[site] = station(home, old, site, first, both[1], rows)
            c = win["comparison"][site]
            verify(
                all(linux["readback"]["comparison"][site][k] == c[k] for k in ("arrays", "masks", "parts")),
                "comparisons",
            )
            rows.extend(dict(site=site, group="D16", name=name, **v) for name, v in c["arrays"].items())
    near = event(home.parent / "20261230-unified-physical", home.parent / "20261228-compact-669")
    dest.mkdir()
    table(dest, "events-331.tsv", near)
    table(dest, "field-deltas.tsv", rows)
    (dest / "checks.json").write_bytes(encode(checks))
    print("Verified two batches, two windows and three event days", sha(encode(checks)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
