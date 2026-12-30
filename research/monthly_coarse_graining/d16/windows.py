"""Window-level source reader. The frozen D10 index authorizes and pins each training input."""

import argparse
import io
import json
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify

MANIFEST = "c529dcd9d3c6b6241247bd960871e96a4d21d532ea1c4e522de0ce02278c9ee0"
SAMPLE = (("005.0-069.0", 1961), ("305.0-097.0", 1966))
YEARS = tuple(range(1961, 2011, 5))
PROVIDER = "atlas_f5e254c1"
EARLY = ("teacher50_e5c0e4eb", "teacher_bulk_f660541f")
MULTI = ("multisoil_631620da", "expand_837c9fb5", "joint_ac0e292d")
DAYS = 5 * 365
NORM = "forge_6cba639e/data"


class OutsideDomain(ValueError):
    """Intact data outside D16's physical domain. Never swallow corrupt inputs."""


class Target(NamedTuple):
    obs: object
    moisture: object
    temperature: object
    roots: object
    us: object
    store: object
    supply: object
    qsurf: object
    wetness: object
    soil_k: object
    surface_k: object
    growth: object
    flux: object
    routes: object


class Example(NamedTuple):
    site: object
    initial: object
    params: object
    seed: object
    days: object
    target: Target


def shuffle(pairs, epoch, batch_size, *, formal=False):
    """Every distinct (station, start) exactly once, including an incomplete last batch."""
    if formal:
        from .. import atlas_plan

        authorized = set(atlas_plan.TRAIN)
    else:
        authorized = forge_pool.pool()
    keys = sorted(pairs)
    verify(keys and len(set(keys)) == len(keys) and 0 <= epoch < 10000 and batch_size > 0, "epoch or duplicate")
    verify(all(station in authorized and first in YEARS for station, first in keys), "training windows only")
    seed = 20261230 + epoch
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(keys))
    items = [keys[i] for i in order]
    return seed, [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


class Reader:
    """Same provenance chain for a directory or a strictly bounded test-only zip."""

    def __init__(self, source):
        self.source = source
        self.pins = {}
        self.pool = forge_pool.pool()
        manifest = forge_pool.HERE / "FORGE_MANIFEST.json"
        verify(forge_pool.digest(manifest) == MANIFEST, "frozen training manifest")
        self.catalog = self.report(NORM, json.loads(manifest.read_bytes())["pins"]["data"])
        c = self.catalog
        verify(c["physics"] == forge_pool.PHYSICS and set(c["rows"]) == set(self.pool), "pool")
        verify(c["protocol"] == forge_pool.PROTOCOL and c["fit"] == forge_pool.FINAL, "normalization source")

    def checked(self, name, pin):
        data = self.source.read(name) if isinstance(self.source, zipfile.ZipFile) else (self.source / name).read_bytes()
        verify(sha256(data).hexdigest() == pin, name)
        self.pins[name] = pin
        return data

    def report(self, directory, pin):
        name = directory + "/complete.json"
        raw = self.source.read(name) if isinstance(self.source, zipfile.ZipFile) else (self.source / name).read_bytes()
        verify(json.loads(raw) == {"report": pin}, "unsealed " + name)
        self.pins[name] = sha256(raw).hexdigest()
        return json.loads(self.checked(directory + "/run.json", pin))

    def _origin(self, index):
        """Resolve only the teacher attested by the pinned training index. No newest-file fallback."""
        provider, station, pins = index["provider"], index["site"], index["pins"]
        verify(provider in (*EARLY, *MULTI, PROVIDER), "unknown teacher")
        pilot = provider == EARLY[0]
        site = f"{provider}/{station}" if pilot else f"{provider}/sites/{station}"
        inputs = site + ("/input01" if pilot else "/input-01")
        origin = self.report(inputs, pins["inputs"])
        if provider in EARLY:
            labels = site + ("/labels01" if pilot else "/base-blocks")
            label = self.report(site + ("/accept01" if pilot else "/accept-01"), pins["seal"])
            base = label["arms"]["base"]["blocks"]
        else:
            if provider in MULTI:
                # D5 retained multiple revisions. The cache report pins the exact label report.
                verify(index["cache_dir"] in ("cache-01", "cache-04"), "unknown cache")
                cache = self.report(site + "/" + index["cache_dir"], pins["cache"])
                verify(
                    cache["inputs"] == pins["inputs"]
                    and cache["physics"] == forge_pool.PHYSICS
                    and cache["site"] == station
                    and cache["njsc"] == index["njsc"],
                    "cache identity",
                )
                pin = cache["labels"]
                revision = ("03" if station == "021.0-111.0" else "02") if provider == MULTI[0] else "01"
            else:
                pin, revision = pins["labels"], "01"
            labels = site + "/labels-" + revision
            label = self.report(labels, pin)
            base = {k: v["report"] for k, v in label["arms"]["base"].items()}
        for record in (origin, label):
            verify(record["physics"] == forge_pool.PHYSICS and record["site"] == station, "source")
            if provider not in EARLY:
                verify(record["njsc"] == index["njsc"], "source texture")
        verify(label["inputs"] == pins["inputs"] and origin["initial"] == index["origin"]["initial"], "input links")
        return inputs, origin, labels, base

    def resolve(self, station, first):
        """Only read signed reports. Reader.sample separately validates actual arrays and physical domain."""
        verify(station in self.pool and first in YEARS, "training station and aligned window required")
        root = f"{PROVIDER}/sites/{station}"
        row = self.catalog["rows"][station]
        verify(row["index"] == "index-01", "unsupported index revision")
        index = self.report(root + "/index-01", row["pin"])
        verify(
            index["site"] == station
            and index["role"] == "train"
            and index["eligible"]
            and index["physics"] == forge_pool.PHYSICS
            and index["njsc"] == row["soil"]
            and index["signed"]["passed"]
            and index["batch"] == row["batch"] == self.pool[station]
            and index["end_clock"] == 876000,
            "admission",
        )
        pins = index["pins"]
        inputs, origin, labels, base = self._origin(index)
        last = first + 4
        block = origin["blocks"][str(last)]
        verify((block["first"], block["last"]) == (first, last), "weather block")
        path = f"{labels}/base/{last}"
        report = self.report(path, base[str(last)])
        header = report["header"]
        link = header["link"]
        if index["provider"] in EARLY:
            # These two prior releases did not store njsc in the block header.
            # The frozen index and the actual site.heat.njsc must agree on texture 2.
            verify(row["soil"] == 2 and report["labels"] == pins["labels"][str(last)], "early source")
        prior = pins["inputs"] if first == 1961 else base[str(first - 1)]
        verify(
            header["first"] == first
            and header["last"] == last
            and header["previous"] == prior
            and header["before"] == (first - 1961) * 17520
            and header["after"] == (last - 1960) * 17520
            and link["site"] == station
            and (link.get("njsc", 2) == row["soil"] if index["provider"] in EARLY else link["njsc"] == row["soil"])
            and link["arm"] == "base"
            and link["inputs"] == pins["inputs"]
            and link["params"] == index["origin"]["parameters"]
            and link["scales"] == [1.0] * 4
            and link["contract"]["physics"] == forge_pool.PHYSICS,
            "reference, clock or parameter mismatch",
        )
        blobs = {
            "origin": (inputs + "/initial.npz", origin["initial"]),
            "weather": (inputs + f"/half-{last}.npz", block["half"]),
            "labels": (path + "/labels.npz", report["labels"]),
            "last": (path + "/end.npz", report["state"]),
        }
        if first != 1961:
            prev_path = f"{labels}/base/{first - 1}"
            prev = self.report(prev_path, prior)
            verify(prev["header"]["link"] == link and prev["header"]["after"] == header["before"], "restart chain")
            blobs["restart"] = (prev_path + "/end.npz", prev["state"])
        years = origin["years"][first - 1961 : last - 1960]
        verify([y["year"] for y in years] == list(range(first, last + 1)), "calendar sequence")
        return blobs, years, header, index["category"]

    def records(self, station, first):
        blobs, years, header, category = self.resolve(station, first)
        return {k: self.checked(*v) for k, v in blobs.items()}, years, header, category

    def sample(self, station, first):
        from .. import compact_package, daily_labels, teacher50_source

        blobs, years, header, category = self.records(station, first)

        def fields(name):
            with np.load(io.BytesIO(blobs.pop(name)), allow_pickle=False) as z:
                verify(len(set(z.files)) == len(z.files), "duplicate array")
                return dict(z)

        origin = compact_package.rebuild(fields("origin"))
        site = origin["site"]
        start = compact_package.rebuild(fields("restart"))["column"] if first > 1961 else origin["column"]
        verify(
            int(site.heat.njsc.item()) == self.catalog["rows"][station]["soil"]
            and int(start.clock) == header["before"],
            "initial state",
        )
        np.testing.assert_array_equal(origin["params"], header["link"]["params"])
        if np.any(site.snow["snowdz"]):
            raise OutsideDomain("snow")
        np.testing.assert_array_equal(site.heat.veget_max, [[0.0, 1.0]])
        expected_dh = (site.water.dz + np.r_[site.water.dz[1:], 0.0]) / 2
        np.testing.assert_allclose(site.water.dh, expected_dh, atol=1e-10, rtol=0)
        weather = fields("weather")
        days = teacher50_source.check_weather(weather, years, origin, first_year=first)
        labels = fields("labels")
        daily_labels.validate(labels, days.end_clock, start)
        # The target's last state only checks the package. Never return it as an input.
        end = compact_package.rebuild(fields("last"))["column"]
        verify(int(end.clock) == header["after"] == days.end_clock[-1] and len(days.end_clock) == DAYS, "end state")
        f = end.fast
        for k, v in {
            "next_humrel": f.humrel,
            "next_qsurf": f.qsurf,
            "roots": f.soil.soil.roots,
            "us": f.soil.soil.us,
            "store": f.soil.store,
            "moisture": f.soil.soil.mc,
            "temperature": f.thermal.ptn[0, :, 1],
            "carbon": end.plant.carbon,
        }.items():
            np.testing.assert_array_equal(labels[k][-1], v)
        np.testing.assert_array_equal(labels["temp_sol"][-1, -1], f.ground_temperature)
        np.testing.assert_array_equal(labels["temperature"][:, :11], labels["stempdiag"][:, -1])
        np.testing.assert_allclose(labels["us"].sum(1), labels["next_humrel"], atol=1e-12, rtol=0)
        if not np.all(labels["carbon.valid"]) or not np.all(labels["ledger.heat_min"] > 274.15):
            raise OutsideDomain("teacher carbon or warm-soil gate")
        flux = np.stack([labels[k] for k in ("wet", "bare", "transpir")], axis=-1)
        routes = np.stack([labels["ledger.runoff"], labels["ledger.drainage"]], axis=-1)
        storage = np.r_[
            start.fast.soil.soil.mc @ expected_dh + start.fast.soil.store,
            labels["moisture"] @ expected_dh + labels["store"],
        ]
        residual = np.diff(storage) + flux.sum((1, 2)) + routes.sum(1) - days.air.precip_rain.sum(1)
        peak = float(np.max(np.abs(residual)))
        if not peak < 1e-8:
            raise OutsideDomain(f"teacher signed rain/soil/canopy ledger {peak}")
        target = Target(
            *(labels[k] for k in ("obs", "moisture", "temperature", "roots", "us", "store")),
            *[np.concatenate((labels[k][:, 1:], labels["next_" + k][:, None]), axis=1) for k in ("humrel", "qsurf")],
            labels["shumdiag"],
            labels["stempdiag"],
            labels["temp_sol"],
            labels["growth"],
            flux,
            routes,
        )
        meta = dict(
            station=station,
            first=first,
            last=first + 4,
            category=category,
            header=header,
            signed_water_residual_mm=peak,
        )
        return Example(site, start, origin["params"], origin["seed"], days, target), meta


def package(home, destination):
    """No model execution or array conversion. Only copy approved, pinned five-year members."""
    reader = Reader(home)
    for key in SAMPLE:
        reader.records(*key)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_STORED) as archive:
        for name, pin in sorted(reader.pins.items()):
            archive.writestr(zipfile.ZipInfo(name), reader.checked(name, pin))
    with zipfile.ZipFile(destination) as archive:
        verify(set(archive.namelist()) == set(reader.pins) and len(archive.namelist()) == len(reader.pins), "members")
        check = Reader(archive)
        for key in SAMPLE:
            check.records(*key)
        verify(check.pins == reader.pins, "input readback")
    return dict(
        sample=SAMPLE, members=reader.pins, bytes=destination.stat().st_size, sha256=forge_pool.digest(destination)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.home, args.destination), sort_keys=True, indent=2))
