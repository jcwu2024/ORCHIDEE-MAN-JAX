"""Read only pinned, completed D9 training inputs. Never open a D9 target or resume a failed state."""

import csv
import json
import subprocess
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, teacher50_source
from research.monthly_coarse_graining import multisoil_cache as cache_data
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import multisoil_physics as physics
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, transition

ROOT = Path(__file__).resolve().parent
BASE = "fb4fdcfa8279e1df22feba979affa93b40dd03ac"
D9 = "37ee1cc1bf07ee5c2ed04c6855cdd6c237641406"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
NAME = "atlas_f5e254c1"
OUT = Path("outputs/research/compact-physics/20261227-atlas-recovery")
HOME = Path("outputs/research/monthly_coarse_graining") / NAME
PIN = "de09d86097850b0b22685a52cc9cd31c2d3dbd52fa243b1f8c085d114379047a"
SPLIT = "ae7700a79342ed311a32c71c27fafbcc5fd15dbc2e5b863c5ddac68636160aed"
PLAN = "17bee0108068922a633d9348016f9b93cdccac4f3a9474a59f73e85c52229761"
T07 = "2ade6c0325619a37f7e16dd52a39cfc93d02ccd26c502a0ede6862bf494a5ce3"
MODEL = "compact_model compact_carbon compact_run compact_water compact_heat compact_package compact_driver compact_prepare bridge_cold_model carbon_pilot multisoil_physical multisoil_physics".split()


def checked(path, pin):
    raw = path.read_bytes()
    verify(sha(raw) == pin, str(path))
    return json.loads(raw)


@cache
def roster():
    def fixed(key):
        return subprocess.check_output(["git", "show", D9 + ":research/monthly_coarse_graining/" + key], cwd=ROOT)

    raw = fixed("ATLAS_SPLIT.tsv")
    verify(sha(raw) == SPLIT and sha(fixed("ATLAS_PROTOCOL.md")) == PLAN, "D9 publication")
    rows = {r["site"]: r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t") if r["role"] == "train"}
    verify(len(rows) == 451, "unchanged train split")
    return rows


def copies():
    return {p.name: sha(p.read_bytes()) for p in sorted(ROOT.glob("*.py"))}


class Snapshot:
    def __init__(self, root, record):
        self.home = root / HOME
        self.root = root
        self.r = checked(root / OUT / "snapshot.json", PIN)
        self.rows = self.r["rows"]
        self.train = roster()
        verify(
            self.r["base"] == BASE
            and self.r["reference"] == D9
            and self.r["physics"] == record["physics"] == PHYSICS
            and self.r["training_only"]
            and self.r["protocol"] == PLAN
            and self.r["split"] == SPLIT
            and self.train.keys() == self.rows.keys(),
            "snapshot scope",
        )
        arc = checked(self.home / "archive/t07.json", T07)
        self.t07 = sorted({k.split("/")[1] for k in arc["items"] if k.startswith("sites/")})
        verify(len(self.t07) == 16 and self.r["t07"] == self.t07 and set(self.t07) <= self.train.keys(), "T07 roster")
        self.failed = [s for s, d in self.rows.items() if d.get("physical-01", [""])[0] == "failed"]
        self.failed.sort(key=lambda s: (s not in self.t07, s))
        self.record = record
        record.update(
            snapshot=PIN,
            surface_source=D9,
            split=SPLIT,
            protocol=PLAN,
            atlas_sources=copies(),
            registered=False,
            training_ready=False,
            derivatives_qualified=False,
        )
        self.model = {k: sha((common.HERE / (k + ".py")).read_bytes()) for k in MODEL}
        record["legacy_model"] = self.model
        shared = "negative_gpp expand_signed expand_ledger multisoil_cache multisoil_filters multisoil_net multisoil_native".split()
        files = [f"research/monthly_coarse_graining/{k}.py" for k in shared]
        verify(
            not subprocess.check_output(["git", "diff", "--name-only", D9, "--", *files], cwd=ROOT.parents[2]),
            "D9 shared kernels",
        )
        record["shared"] = {k: sha((common.HERE / (k + ".py")).read_bytes()) for k in shared}

    def site(self, s):
        verify(s in self.train and self.train[s]["role"] == "train", "D9 train-only")
        return self.home / "sites" / s

    def receipt(self, s, name):
        path = self.site(s) / name
        status, pin = self.rows[s][name]
        verify(status in ("closed", "failed") and len(pin) == 64, "incomplete stage")
        if status == "closed":
            r = store.sealed(path, pin)[0]
        else:
            r = checked(path / "failure.json", pin)
            verify(not (path / "complete.json").exists(), "conflicting stage markers")
        verify(
            r["site"] == s
            and r["njsc"] == int(self.train[s]["njsc"])
            and r["physics"] == PHYSICS
            and r["runtime"] == self.record["runtime"],
            "D9 runtime or identity",
        )
        return r

    def failure(self, s):
        verify(s in self.failed, "no frozen physical rejection")
        x = self.receipt(s, "physical-01")
        verify(
            all(x["source"][k] == v for k, v in self.model.items())
            and x["plan"] == PLAN
            and x["campaign"]["name"] == NAME
            and x["stage"] == "physical"
            and x["backend"] == "cpu"
            and x["precision"] == "float64",
            "legacy source or runtime drift",
        )
        verify(
            len(x["years"]) == x["active"] - 1961 and x["calls"][-1]["clock"] == max((x["active"] - 1961) * 17520, 48),
            "first incomplete year",
        )
        return x

    def finish(self):
        current = copies()
        verify(
            all(current[k] == v for k, v in self.record["atlas_sources"].items()), "atlas diagnostic changed during run"
        )


@contextmanager
def registration(s):
    """Adapt D5's host-side roster lookup to the *stricter* D9 training-only list.

    Same historical identity cross-check as atlas_plan.check. The adapter is local to one
    isolated process. It does not patch a model, domain check, or numerical function.
    """
    verify(s in roster(), "D9 training station")
    row = roster()[s]
    raw = common.roster.TABLE.read_bytes()
    verify(sha(raw) == common.roster.TABLE_SHA256, "D2 static roster")
    (old,) = [r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t") if r["site"] == s]
    verify(
        all(old[k] == row[k] for k in ("historical_role", "block_roles", "longitude", "latitude"))
        and int(old["reference_njsc"]) == int(row["njsc"]) in common.CLASSES,
        "station history and soil",
    )

    def scope(site):
        verify(site == s, "single station binding")
        return int(row["njsc"])

    with patch.object(common, "scope", scope):
        yield


class Input:
    def __init__(self, db, s):
        self.db, self.site = db, s
        folder = db.site(s)
        self.bad = db.failure(s) if s in db.failed else None
        self.parent = folder
        self.pins = {}
        self.paths = {}
        stamp = (self.bad or db.receipt(s, "physical-01"))["inputs"]
        (name,) = [k for k, v in db.rows[s].items() if k.startswith("input-") and v == ["closed", stamp]]
        self.paths["input"] = folder / name
        self.pins["input"] = stamp
        self.weather = r = db.receipt(s, name)
        with registration(s):
            proof, self.deck = common.paper(db.root, s)
        self.local_deck_sha = proof["deck"]
        if proof["deck"] != r["paper"]["deck"]:
            # Match the D9 producer's literal, unused vegetation path as in evidence.match_deck.
            # The deck itself, including this path, must hash to the archived D9 value.
            (line,) = [item for item in self.deck.splitlines() if item.startswith(b"VEGETATION_FILE = ")]
            filename = "data/INPUTDIR_ZZ/PFT1860_mangr_025deg.nc"
            verify(
                line == f"VEGETATION_FILE = {(db.root / filename).as_posix()}".encode()
                and b"\nIMPOSE_VEG = y\n" in self.deck,
                "vegetation path identity",
            )
            old = Path(r["module"]).parents[1] / filename
            self.deck = self.deck.replace(line, f"VEGETATION_FILE = {old.as_posix()}".encode())
            proof = dict(proof, deck=sha(self.deck))
        verify(
            proof == r["paper"]
            and r["checks"]
            == dict(deck_sha256=proof["deck"], parameters=proof["parameter_readback"], arjv=proof["arjv"])
            and r["plan"] == PLAN
            and r["campaign"]["name"] == NAME
            and r["stage"] == "input"
            and r["files"] == inputs.FILES
            and r["initial_clock"] == 0
            and r["years"][-1]["last"] == 876000
            and len(r["years"]) == 50,
            "D9 deck",
        )
        self.controls = physics.audit_deck(self.deck)
        self.flags = transition.check_deck(self.deck)
        if self.bad:
            verify(
                self.bad["paper"] == proof
                and self.bad["materials"] == r["materials"]
                and self.bad["controls"] == self.controls,
                "failure binding",
            )
        self.identity = sha(
            json.dumps(
                dict(
                    site=s, deck=proof["deck"], input=stamp, arm="base", physics=PHYSICS, years=[1961, 2010], cold=True
                ),
                sort_keys=True,
            ).encode()
        )
        self.start = pkg.rebuild(pkg.read_npz(self.paths["input"] / "initial.npz", r["initial"]))
        v = self.start
        verify(set(v) == {"site", "column", "params", "seed"} and int(v["column"].clock) == 0, "unmodified origin")
        physical.check_texture(v["site"], r["njsc"])
        self.properties = cache_data.check_properties(v, r["materials"])
        verify(np.min(v["site"].water.dh) > 0, "invalid CWRR layer thickness")
        np.testing.assert_array_equal(v["column"].plant.carbon, 0.0)
        np.testing.assert_array_equal(v["params"], proof["parameter_readback"])
        np.testing.assert_array_equal(v["site"].arjv, proof["arjv"])
        np.testing.assert_array_equal(v["params"], [r["effective"][k] for k in compact_run.PARAMS])
        np.testing.assert_array_equal(v["site"].arjv, r["effective"]["ARJV"])
        for k, value in (("snowdz", 0.0), ("snowtemp", 273.15), ("snowrho", 50.0)):
            np.testing.assert_array_equal(v["site"].snow[k], value)

    def block(self, end):
        item = self.weather["blocks"][str(end)]
        verify(end in store.ENDS and (item["first"], item["last"]) == (end - 4, end), "driver span")
        return pkg.read_npz(self.paths["input"] / f"half-{end}.npz", item["half"])

    def forcing(self, *, days=False):
        events = {}
        parts = []
        low, high = np.inf, 0.0
        for i, end in enumerate(store.ENDS):
            data = self.block(end)
            air, snow, clock = (data[k] for k in ("temp_air", "precip_snow", "istp"))
            verify(air.shape == (1825, 48) and clock[0, 0] == 1 + i * 87600, "forcing clock")
            for e in domain.forcing_events(clock, air, snow):
                events.setdefault(e.reason, e)
            low, high = min(low, float(air.min())), max(high, float(snow.max()))
            if days and not events:
                parts.append(data)
        summary = dict(min_air_K=low, max_snow=high)
        if not days:
            return list(events.values()), summary
        if events:
            raise domain.OutOfDomain(min(events.values(), key=lambda e: e.clock))
        full = teacher50_source.join(parts)
        return teacher50_source.check_weather(full, self.weather["years"], self.start), summary

    def failed_year(self):
        f = self.bad
        year = f["active"]
        key = str(year - 1) if year > 1961 else "day1"
        clock = max(48, (year - 1961) * 17520)
        state = pkg.rebuild(pkg.read_npz(self.parent / "physical-01" / (key + ".npz"), f["files"][key]))["column"]
        verify(int(state.clock) == clock, "last successful legacy boundary")
        physical.check_texture(self.start["site"], f["njsc"])
        end = 1965 + (year - 1961) // 5 * 5
        index = end - 1965
        block = teacher50_source.check_weather(
            self.block(end), self.weather["years"][index : index + 5], self.start, end - 4
        )
        offset = 365 * (year - end + 4) + int(year == 1961)
        # Slicing is done directly here as compact_run.interval expects the complete source prefix.
        import jax

        days = jax.tree.map(lambda x: x[offset : offset + 365 - int(year == 1961)], block)
        np.testing.assert_array_equal(days.end_clock, clock + 48 * np.arange(1, 1 + len(days.end_clock)))
        return state, days, key, f["files"][key]
