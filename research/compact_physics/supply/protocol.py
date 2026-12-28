"""Read-only input bindings for the fourteen predeclared D9 training cases."""

import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import multisoil_physics as physics
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import evidence, experiment, transition
from ..atlas import source
from ..readiness import inventory, raw, reference, registry

BASE = "de9ea627547c8bcb7739994ba839e606d18e8827"
FORGE = "7fac24dec3682a3d3ef307a4b083e0b06e14b052"
HOME = registry.HOME.parent / "20261228-compact-supply"
JOINT_RUNS = "221b1d78e4a3b481e79511c0549e15a28776850e015fb736c8bf1e5e7354fa10"
JOINT_PLAN = "3a5264a8d856126ee7c53444241ab7f5e8e87da8b9ef081d96f8abeb7b56b800"
PROVIDER = "joint_ac0e292d"
EIGHT = tuple("103.0-095.0 143.0-079.0 167.0-097.0 219.0-087.0 259.0-101.0 283.0-103.0 307.0-087.0 329.0-085.0".split())
SIX = tuple("267.0-109.0 273.0-103.0 275.0-105.0 067.0-115.0 075.0-111.0 269.0-113.0".split())
STATIONS = EIGHT + SIX
CONTRACT = (
    "forge_schema.py forge_pool.py FORGE_TEACHER.md daily_fit.py daily_boundary.py multisoil_cache.py "
    "joint_common.py multisoil_net.py large_check.py compact_driver.py compact_package.py teacher50_data.py "
    "bridge_origin_data.py"
).split()


def support():
    return {p.name: sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}


def prepare(args, record):
    """Refuse source drift. Only this diagnostics directory is new relative to the handoff."""
    verify(args.output.resolve().parent == (args.root / HOME).resolve(), "new campaign only")
    verify(
        not record["status"]
        and record["physics"] == source.PHYSICS
        and sha((args.root / "configs/orchidee_man_250919.yaml").read_bytes()) == registry.CONFIG,
        "unclean or wrong physics",
    )
    cp = "research/compact_physics"
    trees = ["jax_orchidee", registry.BASE, cp]
    for base, allowed in [(registry.RC, ("supply", "readiness")), (BASE, ("supply",))]:
        diff = experiment.git("diff", "--name-only", base, "HEAD", "--", *trees)
        verify(
            all(
                p.startswith(tuple(cp + "/" + d + "/" for d in allowed))
                or (p.startswith(cp + "/") and not p.endswith(".py"))
                for p in diff.splitlines()
            ),
            "candidate changed",
        )
    verify(
        not experiment.git("diff", "--name-only", raw.FORGE, FORGE, "--", *(registry.BASE + "/" + k for k in CONTRACT)),
        "D10 consumer changed",
    )
    record.update(
        candidate_revision=registry.RC,
        base_revision=BASE,
        final_d9=registry.D9,
        forge=FORGE,
        schema=raw.SCHEMA,
        manifest=registry.MANIFEST,
        core_plan=registry.CORE,
        config=registry.CONFIG,
        trees={k: experiment.git("rev-parse", registry.RC + ":" + k) for k in trees},
        support=support(),
        diagnostic=True,
        production_issued=False,
    )
    db = source.Snapshot(args.root, record)
    ledger = registry.ledger(args.root)
    verify(set(STATIONS) <= ledger.keys() and len(set(STATIONS)) == 14, "finite roster")
    return db, ledger


def finish(db):
    db.finish()
    verify(db.record["support"] == support(), "diagnostic changed")


def archived(site):
    rows = registry.table(registry.fixed("JOINT_RUNS.tsv"), JOINT_RUNS)
    use = registry.unique(registry.table(registry.fixed("JOINT_USE.tsv"), reference.JOINT))[site]
    by = {}
    for k in ("input", "native", "physical", "pairs"):
        (r,) = [v for v in rows if v["site"] == site and v["stage"] == k]
        verify(r["path"] == f"sites/{site}/{k}-01", "wrong station path")
        by[k] = r
    verify(use["provider"] == PROVIDER and use["native"] == by["native"]["receipt"], "D7 annual pin")
    return use, by


class Joint:
    """Bind archived D7 runs to the final D9 epoch, without importing a campaign or adding a site."""

    def __init__(self, db, s, ledger):
        verify(s in EIGHT and ledger[s]["last_update"] == "1", "not a JOINT case")
        self.site, self.db, self.bad = s, db, None
        self.parent = db.root / source.HOME.parent / PROVIDER / "sites" / s
        old, _ = inventory.flags(db.home, ledger[s])
        use, rows = archived(s)
        index = store.sealed(db.site(s) / "index-01", old["old_index"])[0]
        self.paths = {k: self.parent / (k + "-01") for k in rows}
        self.pins = {k: r["receipt"] for k, r in rows.items()}
        verify(
            old["provider"] == PROVIDER
            and index["pins"]["use"] == use["pin"]
            and index["pins"]["inputs"] == self.pins["input"]
            and index["batch"] == use["batch"],
            "not the archived D9 station",
        )
        self.records = {}
        for k, item in rows.items():
            r = self.records[k] = store.sealed(self.paths[k], self.pins[k])[0]
            verify(
                r["site"] == s
                and r["njsc"] == int(db.train[s]["njsc"])
                and r["stage"] == k
                and r["physics"] == source.PHYSICS
                and r["runtime"] == db.record["runtime"]
                and r["git"] == item["git"]
                and r["backend"] == "cpu"
                and r["precision"] == "float64"
                and r["plan"] == JOINT_PLAN
                and r["campaign"]["name"] == PROVIDER
                and r["campaign"]["parameter_plan"] == registry.CORE,
                "D7 source " + k,
            )
        self.weather = w = self.records["input"]
        self.ref = self.records["native"]
        self.legacy = p = self.records["pairs"]
        verify(
            p["full"]
            and p["through"] == 2010
            and str(p["passed"]) == old["prior_strict"]
            and p["inputs"] == self.pins["input"]
            and p["physical"] == self.pins["physical"]
            and p["native"] == self.pins["native"]
            and self.ref["last_clock"] == 876000
            and list(self.ref["years"]) == list(map(str, store.YEARS)),
            "old pair",
        )
        with registry.registration(db.root, s):
            self.deck, self.deck_record = evidence.match_deck(db.root, s, w, self.paths["native"])
        paper = w["paper"]
        verify(
            paper == self.ref["paper"] == self.records["physical"]["paper"]
            and w["checks"]
            == dict(deck_sha256=paper["deck"], parameters=paper["parameter_readback"], arjv=paper["arjv"])
            and w["files"] == inputs.FILES
            and w["initial_clock"] == 0
            and len(w["years"]) == 50
            and w["years"][-1]["last"] == 876000,
            "D7 origin",
        )
        self.controls = physics.audit_deck(self.deck)
        self.flags = transition.check_deck(self.deck)
        self.start = v = pkg.rebuild(pkg.read_npz(self.paths["input"] / "initial.npz", w["initial"]))
        verify(set(v) == {"site", "column", "params", "seed"} and int(v["column"].clock) == 0, "origin")
        physical.check_texture(v["site"], w["njsc"])
        self.properties = cache.check_properties(v, w["materials"])
        np.testing.assert_array_equal(v["column"].plant.carbon, 0)
        np.testing.assert_array_equal(v["params"], paper["parameter_readback"])
        np.testing.assert_array_equal(v["params"], [w["effective"][k] for k in compact_run.PARAMS])
        np.testing.assert_array_equal(v["site"].arjv, paper["arjv"])
        np.testing.assert_array_equal(v["site"].arjv, w["effective"]["ARJV"])
        for k, value in (("snowdz", 0.0), ("snowtemp", 273.15), ("snowrho", 50.0)):
            np.testing.assert_array_equal(v["site"].snow[k], value)
        self.identity = sha(
            json.dumps(
                dict(
                    site=s,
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


def origin(db, ledger, s):
    verify(s in STATIONS, "not in the declared panel")
    if s in EIGHT:
        return Joint(db, s, ledger)
    verify(s in db.failed and ledger[s]["last_update"] == "0", "not a D9 failure")
    case = source.Input(db, s)
    old, _ = inventory.flags(db.home, ledger[s])
    verify(
        case.pins["input"] == old["old_inputs"] and case.bad and db.rows[s]["physical-01"][1] == ledger[s]["detail"],
        "different failed input",
    )
    return case
