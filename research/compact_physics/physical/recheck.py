"""Independently count the physical results with Python's standard library.

Reads only the compact rollup journals and the four needed audit tables.
No JAX imports, source trajectories, training data or notebook required.
The pinned paper columns are the ones previously verified against the
paper files. This is an arithmetic cross-check, not another integration.
"""

import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

CHECK = "4f886198111bc4beb084b081ac1fa6b83caa5177d0a97c2a9fc894f71ac09940"
PRODUCER = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"


def checked(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(path)
    return raw.decode("utf-8-sig")


def rows(root, index, role, name):
    hint = index["groups"][role][name]
    body = checked(root / "check-01" / role / (name + ".tsv"), hint["sha"])
    data = list(csv.DictReader(io.StringIO(body), delimiter="\t"))
    assert len(data) == hint["rows"] and all(r["role"] == role for r in data)
    return data


def audit(values, ref):
    assert len(values) == len(ref) == 50
    assert all(math.isfinite(x) for col in (values, ref) for x in col)
    errors = [x - y for x, y in zip(values, ref, strict=True)]
    count = sum(abs(d) <= 1e-5 + 1e-3 * abs(y) for d, y in zip(errors, ref, strict=True))
    bias = math.fsum(errors) / max(math.fsum(map(abs, ref)), 1e-30)
    rms = math.sqrt(math.fsum(d * d for d in errors) / 50)
    scale = max(math.sqrt(math.fsum(y * y for y in ref) / 50), 1e-30)
    return count, int(abs(bias) <= 1e-3 and rms / scale <= 1e-3)


def journals(data, groups, group, ids):
    # boundaries.tsv is deliberately sparse. Use the full site journals.
    cuts_by_site = {}
    group_file = data / (group + ".zip")
    assert hashlib.sha256(group_file.read_bytes()).hexdigest() == groups[group]["sha"]
    with ZipFile(group_file) as packets:
        raw = json.loads(packets.read("index.json"))
        assert raw.keys() == ids
        for site in ids:
            record = packets.read(site + ".json")
            seal, series = raw[site]["seal"], raw[site]["series"]
            assert hashlib.sha256(record).hexdigest() == seal["receipt"] and raw[site]["exit_read"]
            m = json.loads(record)
            assert m["role"] == group and not (m["release"] or m["teacher"] or m["gradient"] or m["assimilation"])
            assert m["key"] == site and m["code"] == PRODUCER and m["mode"] == "source"
            assert m["closure"]["last_clock"] == 876000 and m["validated_days"] == 18250
            assert set(m["restarts"]) == set(m["water_restarts"]) and series["links"] == 49
            years_run = set(map(int, m["restarts"]))
            assert {1961, 1990, 1995, 2009} <= years_run <= set(range(1961, 2010))
            assert set(series["ice"] + series["snow"]) <= years_run
            for restart in ("restarts", "water_restarts"):
                assert all(x["passed"] and not x["bits_different"] for x in m[restart].values())
            cuts_by_site[site] = len(years_run)
    return raw, cuts_by_site


def run(root):
    if not __debug__:
        raise ValueError("enable verification")
    index = json.loads(checked(root / "check-01/index.json", CHECK))
    assert index["producer"] == PRODUCER and index["total"] == 669 and not index["release"]
    assert set(index["groups"]) == {"train", "dev", "test"}
    assert index["folder"] == "roll-all-01"
    data = root / index["folder"]
    roll = json.loads(checked(data / "verified.json", index["source"]))
    groups = json.loads(checked(data / "run.json", roll["receipt"]))["groups"]
    assert roll["producer"] == PRODUCER and not roll["pilot"] and not roll["release"]
    total = Counter()
    seen = set()
    order = "n points curves paper water both C108 agree_pass agree_fail events cuts".split()
    print("role", *order, sep="\t")
    for group, size in (("train", 451), ("dev", 68), ("test", 150)):
        stations = rows(root, index, group, "sites")
        ids = {r["site"] for r in stations}
        assert len(stations) == size == len(ids) and not seen.intersection(ids)
        seen.update(ids)
        years = defaultdict(list)
        for rec in rows(root, index, group, "annual"):
            years[rec["site"]].append(rec)
        assert years.keys() == ids
        water = defaultdict(dict)
        for rec in rows(root, index, group, "water"):
            current = water[rec["site"]]
            assert rec["field"] not in current and int(rec["steps"]) == 876000
            current[rec["field"]] = float(rec["maximum"])
        assert water.keys() == ids
        warnings = rows(root, index, group, "alerts")
        events = Counter(r["site"] for r in warnings)
        assert len(warnings) == len({(r["site"], r["k"]) for r in warnings}) and events.keys() <= ids
        raw, cuts_by_site = journals(data, groups, group, ids)
        votes = Counter()
        for r in stations:
            name = r["site"]
            assert r["status"] == "complete" and r["through"] == "2010" and r["read"] == "True"
            assert all(r[f] == "False" for f in ("teacher", "gradient", "assimilation", "release"))
            annual = years[name]
            assert [int(v["year"]) for v in annual] == list(range(1961, 2011))
            archive = raw[name]["series"]
            assert archive["means"] == [[float(v[f + "_mean"]) for f in ("AGB", "BGB", "GPP", "NPP")] for v in annual]
            assert archive["ends"] == [[float(v[f + "_dec"]) for f in ("AGB", "BGB")] for v in annual]
            p, c = 0, 0
            for field in ("AGB", "BGB", "GPP", "NPP"):
                v = [float(a[field + "_mean"]) for a in annual]
                b = [float(a[field + "_paper"]) for a in annual]
                ni, nc = audit(v, b)
                p, c = p + ni, c + nc
            ok = (p, c) == (200, 4)
            assert (p, c, str(ok)) == (int(r["annual"]), int(r["series"]), r["paper"])
            assert set(water[name]) == {"soil_balance", "snow_balance", "combined_balance"}
            assert all(0 <= m and math.isfinite(m) for m in water[name].values())
            strict = max(water[name].values()) < 1e-8
            assert str(strict) == r["strict_water"] and strict == (events[name] == 0)
            assert int(r["warnings"]) == events[name]
            cuts = cuts_by_site[name]
            assert r["seal"] == raw[name]["seal"]["archive"]
            assert cuts == int(r["cuts"])
            assert r["C108"] in ("True", "False")
            h = r["C108"] == "True"
            votes.update(
                n=1,
                points=p,
                curves=c,
                paper=ok,
                water=strict,
                both=ok and strict,
                C108=h,
                agree_pass=ok and h,
                agree_fail=not ok and not h,
                events=events[name],
                cuts=cuts,
            )
        print(group, *(votes[f] for f in order), sep="\t")
        total.update(votes)

    assert len(seen) == 669
    print("all", *(total[f] for f in order), sep="\t")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
