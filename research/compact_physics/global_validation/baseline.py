"""Shared, simulation-free checks on the frozen 13 and 8 historical pairs and new cases."""

import csv
import io
import json
import tarfile
from contextlib import ExitStack

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import inventory as inv
from . import oracle, references

INDEX = "440c68591ebe689bc3fe71dcd000ed32d7ffe097f0225ceb28f9c28e09f0a48b"


def array(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {k: f[k] for k in f}


def oracles(batch):
    dest = batch / "review/oracles"
    header = json.loads(inv.pinned(dest / "verified.json", references.ORACLES))
    result = {}
    for role, meta in header["split"].items():
        a = array(inv.pinned(dest / (role + ".npz"), meta["pin"]))
        for i, t in enumerate(a["site"]):
            s = str(t)
            verify(s not in result, "duplicate paper oracle")
            result[s] = (role, a["annual"][i], a["ends"][i], bool(a["c108_annual_pass"][i]))
    verify(len(result) == 669, "paper population")
    return result


def native(batch, row):
    s = row["site"]
    home = batch / "review/native"
    verify(row["isolation"] in ("train", "dev") and row["reference"], "not a reference station")
    stamp = json.loads(inv.pinned(home / "index.json", INDEX))[s]
    meta = json.loads(inv.pinned(home / (s + ".json"), stamp["meta"]))
    verify(
        meta["site"] == s
        and meta["pin"] == stamp["pin"] == row["reference"]["full_pin"]
        and meta["role"] == row["isolation"]
        and meta["daily"] == stamp["daily"],
        "native receipt",
    )
    x = array(inv.pinned(home / (s + ".npz"), stamp["daily"]))["data"]
    verify(x.shape == (18250, 10 if meta["schema"] == "28d" else 6), "full ledger")
    return meta, x


def history(root, plan):
    """No historical trajectory with missing label-control or native evidence is promoted."""
    home = root / inv.ROOT / "20261228-compact-eight"
    old = json.loads(inv.pinned(home / "review/annual-01.json", inv.OCT))
    logged = inv.git("show", inv.BASE + ":" + inv.PKG.as_posix() + "/ATLAS_RUNS.tsv")
    extra = {v["run"]: v["sha256"] for v in csv.DictReader(logged.decode().splitlines(), delimiter="\t")}
    with ExitStack() as opened:
        tars = {}
        for site, row in plan["sites"].items():
            prev = row["reuse"]
            if not prev:
                continue
            verify(prev["reference"] == row["reference"]["full_pin"], "prior reference")
            if prev["campaign"] == "readiness":
                folder = root / prev["path"]
                owner = inv.checked(folder, prev["pin"])
                r = inv.checked(folder / "physical", owner["physical"][1])
                pair = inv.checked(folder / "pair", prev["pair"])
                if "signed" not in r:
                    control = f"consumer-{site}-01"
                    if control in extra:
                        obs = inv.checked(folder.parent / control, extra[control])
                        verify(obs["station"] == [folder.name, prev["pin"]], "frozen readback")
                        r["signed"] = obs["signed"]
                        r["signed_source"] = extra[control]
                    else:
                        verify(site == "101.0-117.0" and not prev["passed"], "missing legacy signed audit")
                data = inv.pinned(folder / "physical/plain/daily.npz", r["runs"]["plain"]["files"]["daily"])
            else:
                member = old["sites"][site]
                job = str(prev["job"])
                archive = {"17765277": "eight-17765277.tar", "17766096": "recovery-17766096.tar"}[job]
                if job not in tars:
                    tars[job] = opened.enter_context(tarfile.open(home / archive, mode="r:"))
                prefix = member["attempt"]
                meta = tars[job].extractfile(prefix + "/run.json").read()
                verify(
                    sha(meta) == prev["pin"] == member["pin"] and prefix.startswith("sites/" + site + "/attempt-"),
                    "historical receipt",
                )
                r = json.loads(meta)
                pair = r["pair"]
                data = tars[job].extractfile(prefix + "/result/plain/daily.npz").read()
                verify(sha(data) == r["runs"]["plain"]["files"]["daily"], "historical ledger")
            verify(
                r["site"] == site
                and (r["first_clock"], r["last_clock"]) == (1, 876000)
                and bool(pair["passed"] and not pair["phase_beyond"]) == prev["passed"],
                "preserve decision " + site,
            )
            yield site, r, array(data), pair


def clocks(r):
    ctrl = r["control"]
    verify(
        ctrl["passed"]
        and ctrl["bits_different"] == 0
        and ctrl["values"] == 3275529
        and (
            ("signed" not in r and r["site"] == "101.0-117.0")
            or (r["signed"]["days"] == 18250 and r["signed"]["passed"])
        ),
        "control",
    )
    for mode, label in (("plain", False), ("labels", True)):
        m = r["runs"][mode]
        verify(
            m["labels"] == label
            and len(m["files"]) == (113 if label else 103)
            and [x["clock"] for x in m["calls"]] == [48, *range(17520, 876001, 17520)]
            and [x["kernel"] for x in m["calls"]] == ["first", "364", *(["365"] * 49)]
            and len(m["years"]) == 50
            and len(m["blocks"]) == (10 if label else 0)
            and m["audit"]["last_clock"] == 876000,
            "year coverage",
        )
        for i, y in enumerate(oracle.YEARS):
            yr = m["years"][str(y)]
            verify(yr["first_clock"] == i * 17520 + 48 and yr["last_clock"] == 17520 * (i + 1), "boundary")


def summary(r, a, row, oracle_data):
    """Report site coverage separately from the independent historical and present numerical gates."""
    clocks(r)
    role, f, refs, historical = oracle_data
    verify(
        r["site"] == row["site"]
        and role == row["isolation"]
        and len(a) == 33
        and np.all(a["carbon.valid"])
        and all(np.isfinite(u).all() and len(u) == 18250 for u in a.values()),
        "daily scope",
    )
    np.testing.assert_array_equal(a["clock"], 48 * np.arange(1, 18251))
    amount = r["runs"]["plain"]["amount"]
    data = cold.ledger(a, amount)
    z = hybrid_run.audit(data, 0.0)
    for k in ("soil", "canopy", "evaporation", "energy"):
        x = float(abs(a["ledger." + k]).max())
        verify(x < (1e-7 if k == "energy" else 1e-8), "closure " + k)
        z["closure"][k] = x
    expected = r["runs"]["plain"]["audit"]["closure"]
    for k, x in z["closure"].items():
        verify(expected[k] == x, "frozen closure " + k)
    means = oracle.year_means(data)
    ends = data[364::365, 2:4]
    annual = np.diff(ends, axis=0, prepend=np.zeros((1, 2)))
    gpp, npp = data[:, 0], data[:, 1]
    low = a["ledger.heat_min"]
    dry = a["ledger.water_available"] == 0
    roots = a["ledger.active_roots"]
    years = [r["runs"]["plain"]["years"][str(y)] for y in oracle.YEARS]
    verify((low > 273.15).all(), "thermal extent")

    def first(mask):
        i = np.flatnonzero(mask)
        return None if not len(i) else int(i[0] + 1)

    negative = int((gpp < 0).sum())
    first_negative = first(gpp < 0)
    if "metrics" in r:
        m = r["metrics"]
        np.testing.assert_array_equal(ends, m["endpoints"])
        verify(
            negative == m["negative_days"]
            and first_negative == m["first_negative"]
            and int(dry.sum()) == m["dry_days"]
            and low.min() == m["min_soil_K"],
            "remote replay",
        )
    paper = oracle.original_score(means, f)
    paper.update(
        end=refs[-1].tolist(),
        end_delta=(ends[-1] - refs[-1]).tolist(),
        increment2010=np.diff(refs, axis=0)[0].tolist(),
        increment2010_delta=(annual[-1] - np.diff(refs, axis=0)[0]).tolist(),
        c108=historical,
    )
    return data, dict(
        site=row["site"],
        role=role,
        paper=paper,
        means=means.tolist(),
        ends=ends.tolist(),
        annual=annual.tolist(),
        annual_flux=data[:, [0, 1, 4, 5]].reshape(50, 365, 4).sum(1).tolist(),
        net15=(ends[-1] - ends[34]).tolist(),
        seed=amount,
        closure=z["closure"],
        zero=z["gpp_zeros"],
        neg=negative,
        first_neg=first_negative,
        min_gpp=float(gpp.min()),
        min_npp=float(npp.min()),
        neg_years=int((gpp.reshape(50, 365) < 0).any(1).sum()),
        min_soil_K=float(low.min()),
        dry_days=int(dry.sum()),
        dry_flips=int(np.count_nonzero(np.diff(dry))),
        inactive_roots=int((roots == 0).sum()),
        root_switches=int((roots[1:] != roots[:-1]).sum()),
        **{k: sum(item["summary"][k] for item in years) for k in ("thermal_steps", "hydro_steps", "surface_steps")},
        passed_checks=r["control"]["values"],
        clock=int(a["clock"][-1]),
        signed=r.get("signed", {}).get("counts"),
        signed_source=r.get("signed_source"),
        additional={
            k: r.get("metrics", {}).get(k) for k in ("min_leaf", "min_root", "zero_supply_intervals", "min_surface_K")
        },
    )
