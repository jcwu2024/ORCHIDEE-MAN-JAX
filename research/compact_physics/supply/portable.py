"""Authenticated CPU diagnostics. A portable kit contains no network, fit or evaluation split."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import multisoil_physics as physics
from research.monthly_coarse_graining import teacher50_source as weather
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, experiment, transition
from ..atlas import consumer, source
from ..readiness import raw, registry, windows
from . import protocol

WINDOWS = "70bd318dfe0908d2b5ec18e82a9bd0f566d7546b02340f956b695a1daccbe430"
EDGES = ("step1", "day1", "jan-1961", "1961", "jan-1962", "1962")
SAMPLE = "0ef760e6b82f484f50e7419c5c37a285e8da15780cab5db412f2c8fbcac51343"
TABLE = "5ca4fafa94d839a22323e503ffb3c9ef5e284c5cf19ebfd58c14d3a5fdf79c20"
CONTROL = "141.0-075.0"
FIRST = dict(
    input="37f702802530710f2596fddd0a8fb34258e972bda68494cc9088a6851d564b2b",
    native="6e7ccb78e01558fd06d41494190eb1cc89279f1249de1944a17e7d8bed679119",
)
PROFILES = {
    "pilot": (2, (CONTROL, "103.0-095.0", "259.0-101.0", "267.0-109.0")),
    "paired": (50, protocol.EIGHT),
    "negative": (50, ("267.0-109.0", "275.0-105.0")),
}
BLOBS = {
    "forge_schema": (raw.SCHEMA, ("schema", "validate_block")),
    "forge_pool": (windows.PACK, ("digest", "pack", "unpack")),
    "joint_common": (consumer.D9_CODE["joint_common"], ("fingerprint",)),
}
MOTHER = "ccbc734ca4a3db133e661319df600a8e60f1081a"
REPO = Path(__file__).resolve().parents[3]
MAIN = {
    "day1-raw.npz": "9cd2bf356bb60c753e486ce8abcbec4f15e7a9d77922ede488c989da9d32b5ab",
    "block-raw.npz": "2eb5fb0586b5976f65abc0609e37d21edf803ac271a34081c200f50fd4d0f477",
    "daily.npz": "e93c47a1e0f26dd8b9d96a047b00fa5bac597a0d839313a3090844d090b051e4",
}


def manifest(folder):
    actual = {}
    for p in sorted(folder.rglob("*")):
        verify(not p.is_symlink() and (p.is_file() or p.is_dir()), "unsafe kit entry")
        if p.is_file():
            with p.open("rb") as f:
                actual[p.relative_to(folder).as_posix()] = [
                    p.stat().st_size,
                    hashlib.file_digest(f, "sha256").hexdigest(),
                ]
    return actual


def decode(path, pin):
    data = path.read_bytes()
    verify(sha(data) == pin, "changed file " + path.name)
    return data


def codec(path):
    """Extract only frozen D10 functions, also on hosts without the Hybrid Git objects."""
    ns = dict(np=np, hashlib=hashlib, verify=verify, __package__="research.monthly_coarse_graining")
    for name, (pin, keep) in BLOBS.items():
        f = path / (name + ".src")
        tree = ast.parse(decode(f, pin), filename=str(f))
        tree.body = [
            d
            for d in tree.body
            if isinstance(d, ast.FunctionDef)
            and d.name in keep
            or name == "forge_schema"
            and isinstance(d, ast.Assign)
            and len(d.targets) == 1
            and isinstance(d.targets[0], ast.Name)
            and d.targets[0].id in ("SHAPES", "OBS")
        ]
        verify(tuple(d.name for d in tree.body if isinstance(d, ast.FunctionDef)) == keep, "D10 reader")
        exec(compile(tree, str(f), "exec"), ns)
    verify(set(ns["schema"]()) == set(cache.TARGETS) and len(cache.TARGETS) == 15 and len(ns["OBS"]) == 6, "D10 fields")
    return ns


def identity(profile):
    years, sites = PROFILES[profile]
    return dict(
        version=1,
        profile=profile,
        first=1961,
        years=years,
        roster=list(sites),
        arm="base",
        split="train",
        candidate=registry.RC,
        d9=registry.D9,
        forge=protocol.FORGE,
        physics=source.PHYSICS,
        mother=MOTHER,
        config=registry.CONFIG,
        manifest=registry.MANIFEST,
        core=registry.CORE,
        table=TABLE,
        reference_control=FIRST,
        windows=WINDOWS,
        sample=SAMPLE,
        used_for_training=False,
        production=False,
    )


def check_kit(folder, pin):
    """Only a separately reviewed manifest can authorize a kit. No output or model calls."""
    verify(folder.is_dir() and not folder.is_symlink(), "payload path")
    data = folder / "data"
    m = json.loads(decode(folder / "plan.json", pin))
    profile = m["protocol"]["profile"]
    verify(m["protocol"] == identity(profile) and set(m["sites"]) == set(m["protocol"]["roster"]), "station contract")
    verify(
        experiment.git("rev-parse", "HEAD") == m["code"]
        and experiment.git("rev-parse", "HEAD:jax_orchidee") == source.PHYSICS
        and experiment.git("rev-parse", "HEAD:" + registry.BASE) == MOTHER
        and not experiment.git("status", "--porcelain", "--untracked-files=all"),
        "changed checkout",
    )
    decode(REPO / "configs/orchidee_man_250919.yaml", registry.CONFIG)
    verify(not data.is_symlink() and manifest(data) == m["files"], "missing, additional or changed kit file")
    table = registry.unique(registry.table((data / "fourteen.tsv").read_bytes(), TABLE))
    verify(set(table) == set(protocol.STATIONS), "changed panel")
    for site, row in m["sites"].items():
        if site == CONTROL:
            verify(row["pins"] == FIRST, "control binding")
        else:
            s = table[site]
            verify(
                row["pins"]["input"] == s["input_report"]
                and row["pins"].get("native", "") == s["full_report"]
                and row["identity"] == s["identity"]
                and row["usda"] == int(s["usda"]),
                "wrong case " + site,
            )
    return m


class Packet:
    """Expose frozen records to the existing full-period comparator, never to the physics."""

    def __init__(self, data, m, site):
        self.site = site
        row = m["sites"][site]
        self.identity = row["identity"]
        self.pins = row["pins"]
        self.years = m["protocol"]["years"]
        self.paths = {k: data / site / k for k in self.pins}
        self.weather = w = self.read("input")
        paper = w["paper"]
        verify(
            w["initial_clock"] == 0
            and len(w["years"]) == 50
            and w["years"][-1]["last"] == 876000
            and paper["site"] == site
            and paper["config"] == registry.CONFIG
            and all(x == "NONE" for x in paper["restart"].values())
            and w["files"] == inputs.FILES
            and w["njsc"] == row["usda"]
            and w["checks"]
            == dict(deck_sha256=paper["deck"], parameters=paper["parameter_readback"], arjv=paper["arjv"]),
            "wrong clock, deck or site",
        )
        expected = sha(
            json.dumps(
                dict(
                    site=site,
                    deck=paper["deck"],
                    input=self.pins["input"],
                    arm="base",
                    physics=source.PHYSICS,
                    years=[1961, 2010],
                    cold=True,
                ),
                sort_keys=True,
            ).encode()
        )
        verify(
            self.identity == expected and row["params"] == paper["parameter_readback"] and row["arjv"] == paper["arjv"],
            "wrong parent identity or parameters",
        )
        home = self.paths["input"]
        deck = decode(home / "used_run.def", paper["deck"])
        verify(b"\nIMPOSE_VEG = y\n" in deck, "non-imposed vegetation")
        self.controls = physics.audit_deck(deck)
        self.flags = transition.check_deck(deck)
        self.start = c = pkg.rebuild(pkg.read_npz(home / "initial.npz", w["initial"]))
        verify(
            set(c) == {"site", "column", "params", "seed"}
            and int(c["column"].clock) == 0
            and c["params"].dtype == np.float64
            and float(c["seed"][:12].sum()) == w["seed_gC"],
            "cold state",
        )
        np.testing.assert_array_equal(c["column"].plant.carbon, 0)
        np.testing.assert_array_equal(c["params"], paper["parameter_readback"])
        np.testing.assert_array_equal(c["params"], [w["effective"][k] for k in compact_run.PARAMS])
        np.testing.assert_array_equal(c["site"].arjv, paper["arjv"])
        np.testing.assert_array_equal(c["site"].arjv, w["effective"]["ARJV"])
        np.testing.assert_array_equal(c["site"].heat.veget_max, [[0.0, 1.0]])
        for key, value in (("snowdz", 0.0), ("snowtemp", 273.15), ("snowrho", 50.0)):
            np.testing.assert_array_equal(c["site"].snow[key], value)
        physical.check_texture(c["site"], w["njsc"])
        self.material = cache.check_properties(c, w["materials"])
        self.ref = None
        if "native" in self.paths:
            self.ref = ref = self.read("native")
            verify(
                ref["paper"] == paper
                and ref["last_clock"] == 876000
                and ref["njsc"] == w["njsc"]
                and list(ref["years"]) == list(map(str, store.YEARS)),
                "invalid reference",
            )
        if self.years == 50 and self.ref:
            p = self.read("pairs")
            verify(
                p["full"]
                and p["through"] == 2010
                and all(p[k + "s" if k == "input" else k] == self.pins[k] for k in ("input", "native", "physical")),
                "unrelated original comparison",
            )

    def read(self, name):
        w = store.sealed(self.paths[name], self.pins[name])[0]
        verify(
            w["site"] == self.site
            and w["stage"] == name
            and w["physics"] == source.PHYSICS
            and w["backend"] == "cpu"
            and w["precision"] == "float64",
            "wrong frozen " + name,
        )
        return w

    def rejection_pin(self):
        verify("pairs" in self.pins and "physical" in self.pins and self.site in protocol.EIGHT, "not a paired origin")
        return None

    def met(self):
        w = self.weather
        parts = []
        for end in store.ENDS[: (self.years + 4) // 5]:
            part = pkg.read_npz(self.paths["input"] / f"half-{end}.npz", w["blocks"][str(end)]["half"])
            verify(part["istp"].shape == (1825, 48), "source aperture")
            take = min(1825, self.years * 365 - len(parts) * 1825)
            parts.append({k: v if k in weather.STATIC else v[:take] for k, v in part.items()})
        a = weather.join(parts)
        events = domain.forcing_events(a["istp"], a["temp_air"], a["precip_snow"])
        if events:
            raise domain.OutOfDomain(min(events, key=lambda e: e.clock))
        days = weather.check_weather(a, w["years"][: self.years], self.start)
        return days, dict(
            first=int(a["istp"].flat[0]),
            last=int(a["istp"].flat[-1]),
            min_K=float(a["temp_air"].min()),
            max_snow=float(a["precip_snow"].max()),
            weather=[r["forcing_sha256"] for r in w["years"][: self.years]],
        )
