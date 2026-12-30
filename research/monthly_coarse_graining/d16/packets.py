"""Verified random access to public Compact D16 station packets. No directory discovery."""

import io
import zipfile
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify
from . import access, unified, windows

PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
FLAGS = ("solid_input", "snow", "freeze", "cold", "water_warning", "independent_restriction", "dry_review")


def file_bytes(z, prefix, key, manifest):
    b = z.read(prefix + key + ".npz")
    m = manifest["files"][key]
    verify(len(b) == m["bytes"] and sha256(b).hexdigest() == m["sha"], "packet content " + key)
    return b


def receipt(z, prefix, name, pin):
    verify(z.read(prefix + "receipt").decode("ascii").strip() == pin, "receipt")
    return access.signed(z.read(prefix + name), pin)


def subset(raw, fields):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        verify(len(z.files) == len(set(z.files)), "duplicate NPZ entry")
        return {k: z[k] for k in fields}


def project(fields):
    """Preserve all native fields in the archive and project only the supported D16 domain."""
    return unified.pack(unified.project(fields))


def warm(s):
    if any(np.any(s[k]) for k in ("frozen", "pack.snow", "pack.snowdz", "pack.snowliq", "pack.snow_nobio")):
        raise windows.OutsideDomain("solid, snow or frozen storage")
    if np.max(np.abs(s["liquid"] - s["column.fast.soil.soil.mc"])) > 1e-12:
        raise windows.OutsideDomain("ice or liquid partition")


@dataclass
class Packet:
    meta: dict
    blobs: dict
    start: dict
    end: dict
    origin: str
    receipt: str

    def link(self):
        return dict(
            key=self.meta["key"],
            after=self.meta["after"],
            end=unified.fingerprint(self.end),
            origin=self.origin,
            parameters=self.meta["input"]["parameters"],
            code=self.meta["code"],
        )

    def connect(self, previous):
        m = self.meta
        verify(
            previous
            == dict(
                key=m["key"],
                after=m["before"],
                end=unified.fingerprint(self.start),
                origin=self.origin,
                parameters=m["input"]["parameters"],
                code=m["code"],
            ),
            "discontinuous native restart, origin or code",
        )

    def check_warm(self):
        warm(self.start)
        warm(self.end)
        weather = subset(self.blobs["weather"], ["precip_snow", "temp_air"])
        if np.any(weather["precip_snow"]) or np.min(weather["temp_air"]) <= 273.15:
            raise windows.OutsideDomain("solid input or nonwarm air")

    def training(self):
        self.check_warm()
        m = self.meta
        blobs = {k: self.blobs[k] for k in ("origin", "weather", "labels")}
        if m["first"] > 1961:
            blobs["restart"] = project(self.start)
        blobs["last"] = project(self.end)
        header = {k: m[k] for k in ("first", "last", "before", "after", "physical", "code", "panel")}
        header.update(receipt=self.receipt, link=dict(params=m["input"]["parameters"], site=m["key"]))
        return blobs, m["years"], header, m["source_id"]


class Store:
    def __init__(self, root, index, public, usage, *, probe):
        self.kind = access.catalog(index, public, probe=probe)
        self.root = root.resolve(strict=True)
        self.index = index["sites"]
        self.producer = {k: index[k] for k in ("code", "production_sha256", "plan")}
        self.public = public
        self.usage = usage
        self.verified = {}
        verify(
            set(usage) <= public.keys() and all(x in ("train", "evaluate") for x in usage.values()), "read permissions"
        )
        if not probe:
            verify(self.root == access.REMOTE, "production location")

    def shard(self, s):
        verify(s in self.usage, "outside explicit assignment")
        row = self.index[s]
        path = self.root / row["path"]
        verify(path.resolve(strict=True) == path and path.is_relative_to(self.root), "aliased shard")
        st = path.stat()
        stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        verify(row["bytes"] == st.st_size, "length")
        if s not in self.verified:
            verify(forge_pool.digest(path) == row["sha256"], "shard digest")
            self.verified[s] = stamp
        verify(stamp == self.verified[s], "station changed while reading")
        return path

    def read(self, site, first, *, use):
        verify(use == self.usage.get(site) and use in ("train", "evaluate"), "group permission")
        row = self.index[site]
        selected = [w for w in row["windows"] if w["first"] == first]
        verify(len(selected) == 1 and first in windows.YEARS, "unknown window")
        w = selected[0]
        prefix = w["prefix"]
        with zipfile.ZipFile(self.shard(site)) as z:
            verify(
                len(z.namelist()) == len(set(z.namelist()))
                and all(b.compress_type == zipfile.ZIP_STORED for b in z.infolist()),
                "station ZIP",
            )
            header = receipt(z, "", "station.json", row["receipt"])
            m = receipt(z, prefix, "run.json", w["receipt"])
            for r in (header, m):
                access.check_id(r, self.kind)
                verify(
                    r["key"] == site
                    and r["role"] == self.public[site]["role"]
                    and all(r[k] == v for k, v in self.producer.items())
                    and r["panel_days"] == self.public[site]["reference_days_digest"]
                    and r["panel"] == self.public[site]["reference_seal"],
                    "physical chain",
                )
            verify(header["code"] == m["code"] and len(m["code"]) == 40, "collector")
            verify(header["windows"] == row["windows"], "station/window table mismatch")
            access.clock(m)
            verify(
                all(
                    m[k] == w[k]
                    for k in (
                        "first",
                        "last",
                        "before",
                        "after",
                        "role",
                        "njsc",
                        "flags",
                        "eligible",
                        "technical",
                        "strict_water",
                        "reasons",
                    )
                )
                and (not w["eligible"] or (m["verified_history"] and m["technical"] and m["status"] == "complete")),
                "window metadata",
            )
            verify(all(k in w["flags"] for k in FLAGS), "missing domain flag")
            verify(set(m["files"]) in (unified.NAMES, unified.NAMES | {"aux"}), "packet schema")
            required = unified.NAMES if use == "train" else unified.NAMES - {"optics"}
            raw = {k: file_bytes(z, prefix, k, m) for k in required}
        info = m["input"]
        verify(
            info["site"] == site
            and info["njsc"] == row["njsc"]
            and info["parameters"] == w["params"]
            and info["effective"] == info["executed"]
            and [info["executed"][k] for k in PARAMS] == w["params"]
            and info["executed"]["ARJV"] == info["arjv"],
            "materialized parameter mismatch",
        )
        verify([v["year"] for v in m["years"]] == list(range(first, first + 5)), "calendar")
        fields = {}
        for k, b in raw.items():
            meta = m["files"][k]
            if use == "evaluate" and k == "labels":
                # The complete public file was byte-verified. Do not deserialize unused process supervision.
                continue
            a = unified.unpack(b)
            verify(len(a) == meta["fields"] and unified.fingerprint(a) == meta["arrays"], "arrays " + k)
            if k in ("origin", "start", "annual", "cut"):
                fields[k] = a
        verify(m["files"]["labels"]["fields"] == 54, "full mother labels")
        start, annual, cut, origin = (fields[k] for k in ("start", "annual", "cut", "origin"))
        verify(
            len(origin) == 136 and len(start) == 70 and start.keys() == cut.keys() == annual.keys(),
            "origin or restart schema",
        )
        for k, v in start.items():
            a = annual[k]
            verify(a.shape == (5, *v.shape) and a.dtype == v.dtype and np.array_equal(a[0], cut[k]), "cut " + k)
        np.testing.assert_array_equal(annual["column.clock"], m["before"] + 17520 * np.arange(1, 6))
        verify(int(start["column.clock"]) == m["before"], "start clock")
        if first == 1961:
            for k, value in unified.project(start).items():
                np.testing.assert_array_equal(value, origin[k])
        np.testing.assert_array_equal(origin["params"], w["params"])
        np.testing.assert_array_equal(origin["site.arjv"], info["arjv"])
        np.testing.assert_array_equal(origin["site.heat.njsc"], [row["njsc"]])
        np.testing.assert_allclose(origin["seed"][:12].sum(), info["seed_gC"], atol=1e-10, rtol=0)
        end = {k: np.asarray(v[-1]) for k, v in annual.items()}
        verify(
            m["files"]["start"]["arrays"] == w["start"] and unified.fingerprint(end) == w["end"] == m["end"],
            "native state receipt",
        )
        return Packet(m, raw, start, end, m["files"]["origin"]["arrays"], w["receipt"])


class TrainingReader:
    """Only training uses the full labels. Reuse the checked mapping to the 14 target slots."""

    sample = windows.Reader.sample

    def __init__(self, store, allowed, norm=None):
        self.store = store
        self.allowed = frozenset(map(tuple, allowed))
        verify(
            all(store.usage.get(s) == "train" and y in windows.YEARS for s, y in self.allowed), "training permission"
        )
        self.catalog = dict(rows={s: dict(soil=store.index[s]["njsc"]) for s, _ in self.allowed}, norm=norm)

    def records(self, site, first):
        verify((site, first) in self.allowed, "outside frozen windows")
        packet = self.store.read(site, first, use="train")
        item = next(w for w in self.store.index[site]["windows"] if w["first"] == first)
        issues = access.technical(item)
        if issues:
            raise windows.OutsideDomain(str(issues))
        return packet.training()
