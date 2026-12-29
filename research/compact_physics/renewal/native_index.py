"""Read authenticated physical packets only. No Hybrid labels or model invocation.

Cache just numeric, non-executable January/December projections and cold fields.
Keep native ledger files in place. Seven original training, two development and
one perturbed training arm. No reference is inferred for other stations.
"""

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import phase_pair
from ..global_validation import baseline, references
from ..global_validation.domain_readback import Records
from ..winter import annual, paired, review, windows
from . import cohort, records
from .repeat_check import BATCH

ROOT = paired.ROOT
OLD = ROOT / "20261228-compact-669"
CASES = (
    "163.0-109.0",
    "221.0-107.0",
    "221.0-111.0",
    "225.0-101.0",
    "231.0-115.0",
    "239.0-115.0",
    "247.0-115.0",
    cohort.WARM,
    cohort.NATURAL,
    cohort.PLUS,
)


def inventory():
    verify(ROOT.resolve(strict=True) == ROOT, "base")
    plan, origins, _ = references.read(ROOT.parents[2], OLD)
    rows = cohort.roster()
    verify([s for s in rows if s in origins] == list(CASES[:-1]), "changed independent panel")
    verify(
        all(plan["sites"][rows[s]["site"]]["isolation"] == rows[s]["role"] in ("train", "dev") for s in CASES)
        and {s for s in CASES if rows[s]["role"] == "dev"} == {"163.0-109.0", "221.0-111.0"},
        "authenticated physical references only",
    )
    return plan, origins


def take(packet, *, first=False):
    parts = pairs.check.packet_fields(packet, step=first)
    phase = phase_pair.profiles(packet)
    if first:
        clock = packet.source_clock_runtime.binding
        verify(clock.calendar == "noleap" and clock.dt == 1800 and clock.date0 == 715765.0, "cold clock")
        np.testing.assert_array_equal(packet.fields_by_component[pairs.SLOW]["biomass"], 0)
    else:
        parts["altmax"] = packet.fields_by_component[pairs.SLOW]["altmax"][0, [0, 13]]
    result = dict(parts, **phase)
    verify(sum(np.asarray(a).size for a in result.values()) == (413 if first else 467), "scope")
    return result


def ordinary(plan, origins, site, collect):
    row = plan["sites"][site]
    path, m = references.resolve(ROOT.parents[2], row, origins)
    meta, daily = baseline.native(OLD, row)
    paper = m["job"]["paper"] if "job" in m else m["paper"]
    verify(
        meta["schema"] == "28d"
        and m["physics"] == references.ENGINE
        and m["years"] == meta["years"]
        and m["last_clock"] == 876000
        and references.arm(paper, row) == meta["effective"],
        "provenance",
    )
    references.runtime(m["runtime"])
    weather = dict(paper=paper, njsc=row["njsc"], effective=meta["effective"], years=meta["source"])
    prior = "-"
    for i, year in enumerate(range(1961, 2011)):
        home = path / str(year)
        verify(home.resolve(strict=True) == home, "aliased annual state")
        pin = m["years"][str(year)]
        info, days, start, end = pairs.native_year(home, year, weather, pin, prior, daily[i * 365 - 1, 6] if i else 0.0)
        np.testing.assert_array_equal(days, daily[i * 365 : (i + 1) * 365])
        verify([info["first_sha"], info["final"]] == meta["stocks"][i], "year pins")

        def extract(name, pin, k):
            p = home / (name + ".pkl")
            verify(p.resolve(strict=True) == p, "aliased packet")
            return pairs.checkpoint(home, name, pin, 17520 * i + k, k - 1, row["njsc"])

        if not i:
            collect("first", take(extract("step1", info["cold"]["first_half_hour_sha"], 1), first=True))
        for key, name, p, k, fields in (
            ("jan", "day1", info["first_sha"], 48, start),
            ("dec", "final", info["final"], 17520, end),
        ):
            full = take(extract(name, p, k))
            verify(not pairs.state_score(fields, {k: full[k] for k in fields})["different"], "projection")
            collect(key, full)
        prior = pin
    return dict(
        platform=meta["platform"],
        pin=meta["pin"],
        effective=meta["effective"],
        deck=meta["deck"],
        compatibility=meta["compatibility"],
        source=meta["source"],
        reference=path.relative_to(ROOT.parent).as_posix(),
        annual=meta["years"],
        daily=meta["daily"],
    ), daily


def plus(collect=None):
    a = Records(ROOT)
    raw = Path(paired.__file__).with_name("RECORDS.json").read_bytes()
    verify(sha(raw) == paired.OLD, "winter reference root")
    old = json.loads(raw)
    key = "follow-tail-plus"
    run = review.load(a, dict(old, runs={key: old["runs"][key]}))[key]
    opts = run.meta["input"]
    parent = a.run(annual.ORIGINAL, annual.RESPONSE)
    source = []

    def observe(data, path, row, days):
        i = row["year"] - 1961
        verify(
            row["before"] == opts["executed"]
            and row["parameters"] == opts["parameters"]
            and row["njsc"] == opts["njsc"]
            and row["arjv"] == opts["arjv"],
            "perturbed inputs",
        )
        source.append({k: row[k] for k in ("year", "co2", "forcing_sha256", "first_forcing")})
        if collect is not None:
            if not i:
                collect("first", take(annual.packet(data, path, row, "step1"), first=True))
            for group, name in (("jan", "day1"), ("dec", "final")):
                collect(group, take(annual.packet(data, path, row, name)))

    x = windows.selected(a, parent, run.decks[1], opts["weather"], observer=observe)
    return dict(
        platform="Windows",
        pin=annual.RESPONSE,
        effective=opts["executed"],
        deck=run.decks[1],
        compatibility=["VEGETATION_FILE"],
        source=source,
        reference=annual.ORIGINAL.as_posix(),
        annual=parent["segments"],
        daily=parent["selection"],
    ), x


def fetch(plan, origins, key):
    rows = {"first": [], "jan": [], "dec": []}

    def collect(kind, z):
        rows[kind].append(z)

    meta, days = plus(collect) if key == cohort.PLUS else ordinary(plan, origins, key, collect)
    verify([len(z) for z in rows.values()] == [1, 50, 50] and days.shape == (18250, 10), "reference span")
    arrays = {}
    for kind, values in rows.items():
        for field in values[0]:
            arrays[kind + "." + field] = np.stack([z[field] for z in values])
    for kind, indices in (("jan", slice(0, None, 365)), ("dec", slice(364, None, 365))):
        carbon = arrays[kind + ".column.plant.carbon"]
        np.testing.assert_allclose(carbon[:, :12].sum(1), days[indices, 6], atol=1e-10, rtol=0.0)
        verify(carbon.shape == (50, 21) and np.all(carbon[:, :12] >= 0), "native pools")
    meta["values"] = sum(a.size for a in arrays.values())
    meta["signature"] = records.tree_signature(arrays)
    meta["ledger"] = sha(days.tobytes())
    verify(meta["values"] == 47113, "wrong projection")
    return meta, arrays


def read(cache, key, pin):
    verify(key in CASES and cache.resolve() == cache and cache.parent == ROOT / BATCH, "reference group")
    index = records.data(cache / "index.json", pin)
    verify(set(index) == set(CASES), "missing cases")
    meta = index[key]
    verify(meta["role"] == cohort.roster()[key]["role"] in ("train", "dev"), "reference role")
    raw = (cache / meta["role"] / (key + ".npz")).read_bytes()
    verify(sha(raw) == meta["packet"], "endpoint cache")
    with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
        z = dict(npz)
    verify(records.tree_signature(z) == meta["signature"], "endpoint mismatch")
    if key == cohort.PLUS:
        _, daily = plus()
    else:
        plan, _ = inventory()
        _, daily = baseline.native(OLD, plan["sites"][key])
    verify(sha(daily.tobytes()) == meta["ledger"], "different daily stock")
    return meta, z, daily


def main(label):
    plan, origins = inventory()
    verify(re.fullmatch(r"independent-[0-9]{2}", label), "folder")
    out = ROOT / BATCH / label
    verify(out.resolve() == out, "alias")
    out.mkdir()
    for role in ("train", "dev"):
        (out / role).mkdir()
    index = {}
    for key in CASES:
        meta, arrays = fetch(plan, origins, key)
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        meta["role"] = cohort.roster()[key]["role"]
        meta["packet"] = records.write(out / meta["role"] / (key + ".npz"), stream.getvalue())
        index[key] = meta
        leaf = arrays["dec.column.plant.carbon"][:, 0]
        print(key, meta["platform"], meta["values"], int((leaf < 1e-8).sum()), int((leaf == 0).sum()), flush=True)
    token = records.write(out / "index.json", records.encode(index))
    print(label, token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    main(parser.parse_args().label)
