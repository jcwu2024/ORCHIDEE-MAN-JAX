"""Read independent VCMAX25 annual chains for both signs. Never select an older Compact output."""

import io
import re
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import references
from ..global_validation.domain_readback import Records, U
from ..winter.records import DEPLOY, LEGACY
from . import cohort, native_index, records
from .native_index import OLD, ROOT
from .repeat_check import BATCH

BASE = ROOT / BATCH / "independent-01"
TOKEN = "d8b081063ab274433cbd048d246061269ed1174b130a8ee406f78279e688a75d"
PARENT = {
    cohort.WARM_PLUS: ("plus-02", "d9d1ef58f956f231590cccea356d96b2f393d4e93b72e5b96d9ac49e92b8ad22"),
    cohort.WARM_MINUS: ("minus-01", "76b217a9214007beb9f14db3d678468c5d3526888a66af8b3f0f8230ac07d8d8"),
    cohort.MINUS: ("minus-01", "e1a81c8d84d65c7bfc18b8e8f116a15c00e4e3b8637c53028560ba2aebd493d8"),
}


def weather_and_deck(plan, key, nominal, parent):
    site = key.split("-vc")[0]
    row = plan["sites"][site]
    values = cohort.parameters(key, np.array(row["paper"]["parameter_readback"]), row)
    np.testing.assert_array_equal(parent["parameters"], values)
    verify(parent["arjv"] == row["paper"]["arjv"], "changed ARJV")
    original = (OLD / "deploy/kit-01/decks.zip").read_bytes()
    verify(sha(original) == plan["decks"], "deck inventory")
    with zipfile.ZipFile(io.BytesIO(original)) as z:
        base = z.read(site + ".def")
    verify(sha(base) == row["paper"]["deck"] and base.count(DEPLOY) == 1, "paper controls")
    raw, n = re.subn(
        rb"(?m)^VCMAX25__00014 = [^\r\n]+", b"VCMAX25__00014 = " + format(values[0], ".17g").encode(), base
    )
    verify(n == 1 and sha(raw.replace(DEPLOY, LEGACY)) == parent["deck"], "not one perturbation")
    paper = dict(row["paper"], parameter_readback=values.tolist(), deck=parent["deck"])
    return dict(
        paper=paper,
        njsc=row["njsc"],
        years=nominal["source"],
        effective=dict(nominal["effective"], VCMAX25=float(values[0])),
    )


def chain(key, plan, nominal):
    s = key.split("-vc")[0]
    tag, pin = PARENT[key]
    data = Records(ROOT)
    source = U / f"response-{s}-vcmax25_{tag}"
    m = data.run(source, pin)
    verify(
        m["reference"] == nominal["pin"]
        and m["site"] == s
        and not m["registered"]
        and m["arm"] == "vcmax25_" + tag.split("-")[0]
        and len(m["segments"]) == 10
        and m["through"] == 2010
        and m["physics"] == references.ENGINE,
        "parent",
    )
    weather = weather_and_deck(plan, key, nominal, m)
    prior = m["station"]
    pins = {}
    for stop, token in zip(range(1965, 2011, 5), m["segments"], strict=True):
        sub, digest = token
        verify(sub == f"native-{s}-{m['arm']}-{stop}-01", "source path")
        path = U / sub
        segment = data.run(path, digest)
        verify(
            segment["previous"] == prior
            and segment["through"] == stop
            and segment["stage"] == "matched_native"
            and all(segment[k] == m[k] for k in ("site", "deck", "parameters", "arm", "identity", "arjv"))
            and list(segment["years"]) == [str(k) for k in range(stop - 4, stop + 1)],
            "annual identity",
        )
        pins.update({int(y): (path / y, p) for y, p in segment["years"].items()})
        prior = token
    verify(list(pins) == list(range(1961, 2011)), "50 annual links")
    frames = {"first": [], "jan": [], "dec": []}
    parts = []
    previous = "-"
    stock = 0.0
    locations = []
    for year, (folder, digest) in pins.items():
        path = ROOT / folder
        verify(path.resolve(strict=True) == path, "alias")
        row, daily, start, end = pairs.native_year(path, year, weather, digest, previous, stock)
        parts.append(daily)
        locations.append([(folder / "days.npy").as_posix(), row["daily"]])
        previous, stock = digest, daily[-1, 6]

        def state(name, fp, k):
            f = path / (name + ".pkl")
            verify(f.resolve(strict=True) == f, "alias packet")
            return pairs.checkpoint(path, name, fp, (year - 1961) * 17520 + k, k - 1, row["njsc"])

        if year == 1961:
            verify(row["cold"]["mode"] == "cold_start_no_restart" and row["initial"] == 0.0, "initial")
            frames["first"].append(native_index.take(state("step1", row["cold"]["first_half_hour_sha"], 1), first=True))
        for role, name, fp, k, c in (
            ("jan", "day1", row["first_sha"], 48, start),
            ("dec", "final", row["final"], 17520, end),
        ):
            observed = native_index.take(state(name, fp, k))
            verify(not pairs.state_score(c, {k: observed[k] for k in c})["different"], "packet")
            frames[role].append(observed)
    z = {kind + "." + field: np.stack([x[field] for x in rows]) for kind, rows in frames.items() for field in rows[0]}
    values = sum(a.size for a in z.values())
    verify(values == 47113, "numeric comparison scope")
    days = np.concatenate(parts)
    info = dict(
        platform="Windows",
        pin=pin,
        reference=source.as_posix(),
        ledger=sha(days.tobytes()),
        values=values,
        role="train",
        effective=weather["effective"],
        deck=m["deck"],
        signature=records.tree_signature(z),
        compatibility=["VEGETATION_FILE"],
        source=weather["years"],
        daily=locations,
        historical_strict=m["trajectory_passed"],
    )
    return z, info


def inspect(cache, pin, key):
    verify(cache.parent == ROOT / BATCH and cache.resolve() == cache and key in PARENT, "input")
    meta = records.data(cache / "index.json", pin)[key]
    verify(meta["pin"] == PARENT[key][1], "parent")
    data = Records(cache)
    z = data.packet(Path(key + ".npz"), meta["packet"])
    verify(records.tree_signature(z) == meta["signature"], "endpoint cache")
    parts = []
    for name, token in meta["daily"]:
        path = ROOT / name
        verify(path.resolve() == path and path.is_relative_to(ROOT / U) and path.name == "days.npy", "native file")
        raw = path.read_bytes()
        verify(sha(raw) == token, "native days")
        parts.append(np.load(io.BytesIO(raw), allow_pickle=False))
    days = np.concatenate(parts)
    verify(sha(days.tobytes()) == meta["ledger"] and days.shape == (18250, 10), "native chain")
    return meta, z, days


def main():
    plan, _ = native_index.inventory()
    nominal = records.data(BASE / "index.json", TOKEN)
    home = BASE.parent / "vcmax-01"
    verify(home.resolve() == home, "location")
    homes = {}
    for key in PARENT:
        arrays, meta = chain(key, plan, nominal[key.split("-vc")[0]])
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        homes[key] = (stream.getvalue(), meta)
        print(key, meta["effective"]["VCMAX25"], meta["values"], meta["historical_strict"], flush=True)
    home.mkdir()
    index = {}
    for key, (raw, meta) in homes.items():
        meta["packet"] = records.write(home / (key + ".npz"), raw)
        index[key] = meta
    pin = records.write(home / "index.json", records.encode(index))
    for key in PARENT:
        inspect(home, pin, key)
    print(pin)


if __name__ == "__main__":
    main()
