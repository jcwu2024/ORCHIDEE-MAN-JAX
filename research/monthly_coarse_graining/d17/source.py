"""D17 train / score access. No globbing, split fallback or warm-site exclusion."""

import zipfile
from typing import NamedTuple

import numpy as np

from .. import archive_panel, compact_package, daily_labels
from ..compact_driver import Atmosphere, Days
from ..d16 import access, packets, unified, windows
from ..d16.normalization import merge, moments
from ..d16.packets import FLAGS, PARAMS, file_bytes, receipt, subset
from ..d16.windows import DAYS, Example
from ..decoder_weather import weather
from ..delivery_capture import verify
from . import route, split

RELEASE = "abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79"
Supervision = NamedTuple("Supervision", [(k, object) for k in (*windows.Target._fields, "swe")])


class Start(NamedTuple):
    column: object
    liquid: object
    frozen: object
    snow: object


def start_state(fields):
    column = compact_package.rebuild(unified.project(fields))["column"]
    if np.any(fields["pack.snow_nobio"]):
        raise windows.OutsideDomain("non-vegetated snow reservoir")
    return Start(column, fields["liquid"].reshape(11), fields["frozen"].reshape(11), fields["pack.snow"].reshape(()))


def check_origin(start, origin, info, row, w):
    verify(len(origin) == 136 and len(start) == 70 and int(start["column.clock"]) == w["before"], "restart")
    if w["first"] == 1961:
        for k, value in unified.project(start).items():
            np.testing.assert_array_equal(value, origin[k])
    np.testing.assert_array_equal(origin["params"], w["params"])
    np.testing.assert_array_equal(origin["site.arjv"], info["arjv"])
    np.testing.assert_array_equal(origin["site.heat.njsc"], [row["njsc"]])
    np.testing.assert_allclose(origin["seed"][:12].sum(), info["seed_gC"], atol=1e-10, rtol=0)


# Retain compact_driver.validate and teacher50_source.check_weather checks,
# replacing the warm-only assumption with separate rain and snow forcings.
def validate(data, counts, clock):

    n = sum(counts)
    expected = clock + np.arange(1, 48 * n + 1).reshape(n, 48)
    np.testing.assert_array_equal(data["istp"], expected)
    y = np.zeros(n, dtype=bool)
    y[np.cumsum([0] + list(counts[:-1]))] = True
    np.testing.assert_array_equal(data["new_year"], y)
    for key in (*Atmosphere._fields, "precip_snow"):
        a = data[key]
        verify(a.shape == (n, 48) and a.dtype == np.float64 and np.isfinite(a).all(), key)
    for key in ("qair", "precip_rain", "swdown", "lwdown"):
        verify((data[key] >= 0).all(), key)
    for key in ("zlev", "zlevuv", "pb", "ccanopy"):
        verify((data[key] > 0).all(), key)
    verify(
        np.all(data["precip_snow"] >= 0) and np.min(data["temp_air"]) > 0, "solid input and absolute air temperature"
    )
    verify(data["salinity"].shape == (1,) and data["tide_height"].shape == (1, 584), "mangrove static fields")
    verify(np.isfinite(data["tide_height"]).all() and np.isfinite(data["salinity"]).all(), "mangrove inputs")
    return Days(
        Atmosphere(*(data[k] for k in Atmosphere._fields)),
        weather(dict(data, t2m=data["temp_air"], rain=data["precip_rain"])),
        y,
        expected[:, -1],
    )


def check_weather(data, years, start, first_year=1961):
    n = len(years)
    verify(1961 <= first_year and n and first_year + n <= 2011, "weather interval")
    offset = (first_year - 1961) * 17520
    days = validate(data, [365] * n, offset)
    np.testing.assert_array_equal(data["tide_height"], start["site"].tide)
    if offset == 0:
        np.testing.assert_array_equal(data["qair"][0, 0], start["column"].fast.qsurf)
        np.testing.assert_array_equal(data["temp_air"][0, 0], start["column"].plant.t2m_month)
    for i, item in enumerate(years):
        clock = offset + i * 17520
        verify(
            item["year"] == first_year + i
            and item["first"] == clock + 1
            and item["last"] == clock + 17520
            and item["days"] == 365
            and np.all(days.air.ccanopy[i * 365 : (i + 1) * 365] == item["co2"]),
            "weather date / carbon dioxide",
        )
    archive_panel.verify_first_fields(data, years)
    return days


class _Station:
    """Only an assigned record is resolved. Each ZIP checked once and each member on read."""

    shard = packets.Store.shard

    def __init__(self, site, record, use):
        row = record["row"]
        self.kind = "production"
        self.root = route.ROOTS[record["archive"]][0]
        self.index = {site: row}
        self.usage = {site: use}
        self.verified = {}
        self.producer = dict(
            code=row["code"], production_sha256=route.BIND["production_sha256"], plan=route.BIND["plan"]
        )

    def read(self, site, first, *, use, scaling=False):
        verify(not scaling or use == "train", "normalization must use training rows")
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
                    and r["role"] == row["role"]
                    and all(r[k] == v for k, v in self.producer.items())
                    and r["panel_days"] == header["panel_days"]
                    and r["panel"] == row["panel"],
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
                and m["verified_history"]
                and m["technical"]
                and m["status"] == "complete",
                "window metadata",
            )
            verify(all(k in w["flags"] for k in FLAGS), "missing domain flag")
            verify(set(m["files"]) == unified.NAMES | {"aux"}, "packet schema")
            required = {"weather", "labels"}
            if scaling:
                required.update(("origin", "start"))
            elif use == "train":
                required.update(("origin", "start", "annual", "cut", "aux"))
            elif first == 1961:
                required.update(("origin", "start"))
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
            if scaling and k == "labels":
                # The complete signed NPZ was hashed. Only decompress fields used for scales.
                fields[k] = subset(b, ("clock", "qsurf", "next_qsurf", "stempdiag"))
                continue
            if use == "evaluate" and k == "labels":
                # The complete assigned file was byte-verified. Do not deserialize unused process supervision.
                fields[k] = subset(b, ("clock", "obs"))
                continue
            a = unified.unpack(b)
            verify(len(a) == meta["fields"] and unified.fingerprint(a) == meta["arrays"], "arrays " + k)
            fields[k] = a
        verify(m["files"]["labels"]["fields"] == 54, "full mother labels")
        if scaling:
            check_origin(fields["start"], fields["origin"], info, row, w)
            verify(m["files"]["start"]["arrays"] == w["start"], "scale restart")
            return m, fields, None
        if use == "evaluate":
            if first == 1961:
                check_origin(fields["start"], fields["origin"], info, row, w)
            return m, fields, None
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
        check_origin(start, origin, info, row, w)
        end = {k: np.asarray(v[-1]) for k, v in annual.items()}
        verify(
            m["files"]["start"]["arrays"] == w["start"] and unified.fingerprint(end) == w["end"] == m["end"],
            "native state receipt",
        )
        return m, fields, end


class Source:
    def __init__(self, group, *, score_training=False):
        entries = route.read(route.OUT / "routes", group, RELEASE)
        self.group = group
        self.use = {"train": "train", "validation": "evaluate"}[group]
        if score_training:
            verify(group == "train", "training-only forward check")
            self.use = "evaluate"
        self.stations = {s: _Station(s, r, self.use) for s, r in entries.items()}
        self.keys = tuple((s, y) for s in sorted(entries) for y in route.YEARS)

    def read(self, station, first, *, score=False):
        verify(station in self.stations and first in route.YEARS, "unassigned station/window")
        return self.stations[station].read(station, first, use="evaluate" if score else "train")

    def scale_inputs(self, station, first):
        """Keep the exact training definition without expanding 50 unused label arrays."""
        verify(
            self.group == self.use == "train" and station in self.stations and first in route.YEARS,
            "training scales only",
        )
        m, raw, _ = self.stations[station].read(station, first, use="train", scaling=True)
        start = start_state(raw["start"])
        origin = compact_package.rebuild(raw["origin"])
        days = check_weather(raw["weather"], m["years"], origin, first_year=first)
        label = raw["labels"]
        np.testing.assert_array_equal(label["clock"], days.end_clock)
        np.testing.assert_array_equal(label["qsurf"][0, 0], start.column.fast.qsurf)
        np.testing.assert_array_equal(label["qsurf"][1:, 0], label["next_qsurf"][:-1])
        q = np.concatenate((label["qsurf"][:, 1:], label["next_qsurf"][:, None]), axis=1)
        return int(start.column.clock), days, q, label["stempdiag"]

    def sample(self, station, first):
        m, raw, last = self.read(station, first)
        origin = compact_package.rebuild(raw["origin"])
        site = origin["site"]
        initial = start_state(raw["start"])
        start = initial.column
        np.testing.assert_array_equal(site.heat.veget_max, [[0.0, 1.0]])
        expected_dh = (site.water.dz + np.r_[site.water.dz[1:], 0.0]) / 2
        np.testing.assert_allclose(site.water.dh, expected_dh, atol=1e-10, rtol=0)
        weather = raw["weather"]
        days = check_weather(weather, m["years"], origin, first_year=first)
        labels = raw["labels"]
        daily_labels.validate(labels, days.end_clock, start)
        # The target's last state only checks the package. Never return it as an input.
        end = compact_package.rebuild(unified.project(last))["column"]
        verify(int(end.clock) == m["after"] == days.end_clock[-1] and len(days.end_clock) == DAYS, "end state")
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
        verify(np.all(labels["carbon.valid"]), "teacher carbon ledger")
        flux = np.stack([labels[k] for k in ("wet", "bare", "transpir")], axis=-1)
        routes = np.stack([labels["ledger.runoff"], labels["ledger.drainage"]], axis=-1)
        storage = np.r_[
            start.fast.soil.soil.mc @ expected_dh + start.fast.soil.store,
            labels["moisture"] @ expected_dh + labels["store"],
        ]
        residual = np.diff(storage) + flux.sum((1, 2)) + routes.sum(1) - days.air.precip_rain.sum(1)
        aux = raw["aux"]
        swe = aux["swe_end"].reshape(DAYS)
        np.testing.assert_allclose(swe[364::365], raw["annual"]["pack.snow"].reshape(5), atol=1e-10, rtol=0)
        snow = np.r_[raw["start"]["pack.snow"].item(), swe]
        residual += np.diff(snow) + aux["sub"].reshape(DAYS) - weather["precip_snow"].sum(1)
        peak = float(np.max(np.abs(residual)))
        flags = m["flags"]
        # Never excuse an unregistered discrepancy. Keep the producer's signed warning separate.
        verify(bool(weather["precip_snow"].any()) == flags["solid_input"], "snow flag")
        # Producer reports maxima per interval. Its signed residual bounds a daily sum.
        expected = 48 * np.abs(aux["water_peak"]).reshape(DAYS) + 1e-8
        verify(np.all(np.abs(residual) <= expected), "teacher ledger differs from signed evidence")
        verify(
            peak < 1e-8 or flags["water_warning"] or np.max(expected - 1e-8) >= peak,
            f"unattributed teacher water residual {peak}",
        )
        target = Supervision(
            *(labels[k] for k in ("obs", "moisture", "temperature", "roots", "us", "store")),
            *[np.concatenate((labels[k][:, 1:], labels["next_" + k][:, None]), axis=1) for k in ("humrel", "qsurf")],
            labels["shumdiag"],
            labels["stempdiag"],
            labels["temp_sol"],
            labels["growth"],
            flux,
            routes,
            swe,
        )
        meta = dict(
            site=station,
            first=first,
            flags=flags,
            teacher_ledger_mm=peak,
            producer_water_peak=float(np.abs(aux["water_peak"]).max()),
            signed_days=int((labels["obs"][:, 0] < 0).sum()),
            swe_mm=float(swe.max()),
            first_clock=int(start.clock),
            end_clock=int(days.end_clock[-1]),
            source=m["source_id"],
            soil=m["njsc"],
            receipt=self.stations[station].index[station]["windows"][(first - 1961) // 5]["receipt"],
        )
        return Example(site, initial, origin["params"], origin["seed"], days, target), meta


# Half-hour met order in decoder_weather.COLUMNS. Pressure in Pa, log precipitation in mm.
FLOORS = (np.array([1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]), 0.001, 1.0)


class Streaming:
    """Only the named training keys. No old scale objects or validation targets."""

    def __init__(self, training):
        self.allowed = set(training)
        verify(self.allowed <= set(split.groups()["train"]), "training membership")
        self.seen = set()
        self.parts = [None] * 3

    def add(self, key, example):
        self.consume(key, int(example.initial.column.clock), example.days, example.target.qsurf, example.target.soil_k)

    def consume(self, key, clock, days, qsurf, soil_k):
        site, first = key
        verify(site in self.allowed and key not in self.seen, "non-training or repeated window")
        verify(clock == (first - 1961) * 17520, "statistics clock")
        met = days.met
        x = np.concatenate((met[..., :7], np.log1p(met[..., 7:9] * 1800.0), met[..., 9:]), axis=-1)
        arrays = (x, qsurf - days.air.qair, soil_k)
        for i, v in enumerate(arrays):
            verify(v.shape == (1825, 48) + ((13,), (), (11,))[i], "normalization shape")
            self.parts[i] = merge(self.parts[i], moments(v))
        self.seen.add(key)

    def freeze(self, keys):
        verify(self.seen == set(map(tuple, keys)) and len(self.seen) == len(keys) > 0, "statistics membership")
        result = []
        for (n, mu, total), floor in zip(self.parts, FLOORS, strict=True):
            verify(n == 87600 * len(keys), "observations")
            sd = np.maximum(floor, np.sqrt(total / n))
            verify(np.isfinite(mu).all() and np.isfinite(sd).all(), "statistics")
            result.append([mu.tolist(), sd.tolist()])
        return result
