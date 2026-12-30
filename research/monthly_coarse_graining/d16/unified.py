"""Adapted from Compact 4139f359 d16_trial/adapter.py. Separate pilot provider only.

Keep D16's original Reader and frozen index intact. Only Reader.sample's
numerical checks are shared. This format has its own pinned source chain.
"""

import hashlib
import io
import json

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import windows

D16 = "fa2231ed1c584db0edca6d62fd53370de46f311b"
PHYSICAL = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
COLLECTOR = "91d5806ecc15b7e206aa85057defcc6a39e9a23b"
LEGACY = "621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3"
INITIAL = "7770436d734fe3bfef56c04d011e1f55ff1b679a22cd37e05a2245d79493df38"
SOURCE = {
    ("005.0-069.0", 1961): (
        "23ec7f1fe6fab8b0e392d3f5fa74931b1c27de028c144bb0f8618d32c1b1ee8f",
        "27a6e577c3f3a2dd16e88072eb068ea99037207885aa9ce00f89288519cea2d6",
    ),
    ("305.0-097.0", 1966): (
        "aa076ee4db7f1716de406c324d5b8a31620ef4c86a3ce9fd1709bf0dcde32176",
        "e8ca417f065f02229f3a7d20e5421b9494d4950ff624a1f0bb49a86f6f4696b8",
    ),
}
NAMES = {"start", "origin", "optics", "weather", "labels", "annual", "cut"}


def unpack(content):
    with np.load(io.BytesIO(content), allow_pickle=False) as f:
        verify(len(set(f.files)) == len(f.files), "duplicate array")
        return dict(f)


def pack(fields):
    buf = io.BytesIO()
    np.savez(buf, **fields)
    return buf.getvalue()


def fingerprint(fields):
    h = hashlib.sha256()
    for name, v in sorted(fields.items()):
        verify(v.dtype.kind in "biuf" and np.isfinite(v).all(), name)
        h.update(repr((name, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def checked(base, site, first):
    verify((site, first) in SOURCE, "training probe only")
    receipt, pin = SOURCE[site, first]
    folder = base / (site + "-01")
    verify(folder.resolve(strict=True) == folder, "archive path")

    def take(name):
        p = folder / name
        verify(p.resolve(strict=True) == p, "alias")
        return p.read_bytes()

    raw = take("run.json")
    verify(sha(raw) == receipt == take("receipt").decode().strip(), "collector receipt")
    m = json.loads(raw)
    verify(
        m["key"] == site
        and m["role"] == "train"
        and m["first"] == first
        and m["last"] == first + 4
        and (m["before"], m["after"]) == ((first - 1961) * 17520, (first - 1956) * 17520)
        and m["physical"] == PHYSICAL
        and m["code"] == COLLECTOR
        and m["panel"] == pin
        and m["scope"] == "two-window-test"
        and m["status"] == "probe"
        and not any(m[k] for k in ("release", "teacher", "gradient", "assimilation"))
        and set(m["files"]) == NAMES,
        "window identity",
    )
    verify(
        [r["year"] for r in m["witness"]] == [r["year"] for r in m["plain"]] == list(range(first, first + 5)), "years"
    )
    for i, r in enumerate(m["witness"]):
        fields = ["ordinary", "january", "december", "history"] + (
            ["restored"] if i == 0 else ["continued"] if i == 1 else []
        )
        verify(all(r[t]["passed"] and r[t]["bits_different"] == 0 for t in fields), "not an unchanged sample")
    blobs = {}
    for name, meta in m["files"].items():
        content = take(name + ".npz")
        verify(len(content) == meta["bytes"] and sha(content) == meta["sha"], name)
        arrays = unpack(content)
        verify(len(arrays) == meta["fields"] and fingerprint(arrays) == meta["arrays"], "values " + name)
        blobs[name] = content
    return blobs, m


def project(fields):
    view = {k: v for k, v in fields.items() if k.startswith("column.")}
    verify(len(fields) == 70 and len(view) == 45, "column projection")
    return view


class TwoWindow:
    # Reuse all weather, clock, domain, daily labels, last-state and water tests.
    sample = windows.Reader.sample

    def __init__(self, base, original):
        self.base = base
        self.original = original
        self.catalog = original.catalog
        self.sources = {}

    def records(self, site, first):
        raw, m = checked(self.base, site, first)
        # The pinned D10 catalog remains the authority for enrollment, soil
        # class and the *old* reference. Never return its states as new data.
        _, old_years, old_header, _ = self.original.resolve(site, first)
        x = m["input"]
        verify(
            x["role"] == "train"
            and x["site"] == site
            and x["njsc"] == self.catalog["rows"][site]["soil"]
            and x["parameters"] == old_header["link"]["params"]
            and x["effective"] == x["executed"],
            "reference parameters",
        )
        for y, legacy in zip(m["years"], old_years, strict=True):
            verify(
                all(y[k] == legacy[k] for k in ("year", "days", "first", "last", "forcing_sha256", "co2")),
                "raw weather",
            )
        s = unpack(raw["start"])
        e = unpack(raw["annual"])
        for state in (s, e):
            for k in ("frozen", "pack.snow", "pack.snowdz", "pack.snowliq", "pack.snow_nobio"):
                verify(not np.any(state[k]), "outside warm domain " + k)
            np.testing.assert_allclose(state["liquid"], state["column.fast.soil.soil.mc"], atol=1e-12, rtol=0)
        verify(all(y["min_soil"] > 274.15 for y in m["witness"]), "outside warm domain")
        o = unpack(raw["origin"])
        np.testing.assert_array_equal(o["params"], x["parameters"])
        np.testing.assert_array_equal(o["site.arjv"], x["arjv"])
        unpack_cut = unpack(raw["cut"])
        for k, v in e.items():
            verify(
                v.shape == (5, *s[k].shape) and v.dtype == s[k].dtype and np.array_equal(v[0], unpack_cut[k]),
                "restart " + k,
            )
        np.testing.assert_array_equal(e["column.clock"], m["before"] + 17520 * np.arange(1, 6))
        verify(int(s["column.clock"]) == m["before"], "start clock")
        parts = {k: raw[k] for k in ("origin", "weather", "labels")}
        if first == 1961:
            for k, value in project(s).items():
                np.testing.assert_array_equal(value, o[k])
        else:
            parts["restart"] = pack(project(s))
        parts["last"] = pack(project({k: np.asarray(v[-1]) for k, v in e.items()}))
        header = {
            k: m[k]
            for k in ("first", "last", "before", "after", "physical", "code", "panel", "panel_journal", "start_from")
        }
        header["trial_receipt"] = SOURCE[site, first][0]
        header["link"] = dict(params=x["parameters"], site=site, provider="compact_unified_df0319fd", njsc=x["njsc"])
        self.sources[site] = header
        return parts, m["years"], header, "compact_unified_probe_only"
