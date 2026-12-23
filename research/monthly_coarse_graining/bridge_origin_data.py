"""D1 training sampler. Materialize only the locked prefixes, never the mixed arms."""

import json
from typing import NamedTuple

import numpy as np

from . import bridge_cold_audit, compact_run, daily_fit, daily_joint, daily_labels
from . import bridge_origin_teacher as t
from . import compact_package as pkg
from .delivery_capture import verify
from .fit_water import scripts

SITES = t.native.SITES
NET = dict(seed=43, width=24, memory=48)
ARMS = daily_fit.FIT_ARMS
LONG = t.native.BASE / "shared_20261219/long_labels"
PRIOR = "8bbc6c411cf28ae2fc0119680878c04a1950bbf9ae77d14042c8b9ddda0e85f8"
CLOCK = dict(cold=0, warm=35040)
START = dict(cold=1961, warm=1963)


class Case(NamedTuple):
    site: object
    column: object
    params: object
    seed: object
    days: object


def weather(root, ident, key, group):
    """Load matched weather and original parameter values for the selected origin."""
    import jax

    start, cold, proof = t.origin(root, key)
    if group == "cold":
        return Case(**start, days=cold), proof
    verify(group == "warm", "training origin")
    data, origin, met = pkg.load(root / bridge_cold_audit.LONG / "cases" / key, ident, t.native.PHYSICS)
    site, state, params, days, _, _ = data
    lock = t.locked(key)
    verify(
        int(state.clock) == CLOCK[group]
        and origin["weather"] == proof["suffix"]
        and origin["bundle"]["site_code"] == key
        and origin["bundle"]["start"]["checkpoint_sha256"] == lock["c108"]
        and [a["year"] for a in met["years"]] == list(range(1963, 2011)),
        "C108 restart",
    )
    np.testing.assert_array_equal(params, start["params"])
    np.testing.assert_array_equal(site.arjv, start["site"].arjv)
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(a[730:], b), cold, days)
    return Case(site, state, params, None, days), origin


def manifest(root, group):
    if group == "warm":
        old = json.loads(t.verified(root / LONG / "manifest.json", PRIOR))["sites"]
        return {site: old[site] for site in SITES}
    verify(group == "cold", "manifest")
    return {site: None for site in SITES}


def label_info(root, key, group, row):
    lock = t.locked(key)
    if group == "cold":
        folder = root / t.OUT / key[:3] / "train01"
        report, digest = bridge_cold_audit.sealed(folder)
        verify(
            report["inputs"] == lock["inputs"]
            and report["source"] == scripts(t.SOURCES)
            and report["protocol"] == t.PROTOCOL
            and report["gate"] == t.GATE
            and report["kind"] == "train"
            and report["years"] == 25
            and report["last_clock"] == t.CUTOFF
            and report["arms"]["base"]["prefix_control"]["fields"] == 33,
            "cold teacher",
        )
    else:
        folder = root / LONG / "labels" / key
        digest = row["run"]
        report = json.loads(t.verified(folder / "run.json", digest))
        verify(
            group == "warm"
            and row["case"] == report["origin"]["case"]
            and row["status"] == "ok"
            and row["days"] == report["days"] == 8760
            and row["physical"]["primary_status"] == "pass"
            and report["origin"]["bundle"]["site_code"] == key,
            "prior teacher",
        )
    verify(tuple(report["arms"]) == ARMS and report["parameter_axes"] == list(compact_run.PARAMS), "arm roster")
    for arm in ARMS:
        item = report["arms"][arm]
        verify(item["multipliers"] == list(daily_labels.ARMS[arm]), "training perturbation")
        if group == "warm":
            verify(item["sha"] == row["arms"][arm]["sha"] and row["arms"][arm]["status"] == "ok", "archive")
    return folder, digest, report


def sliced(raw, days):
    n = len(days.end_clock)
    verify(int(days.end_clock[-1]) <= t.CUTOFF and n > 0, "teacher cutoff")
    np.testing.assert_array_equal(raw["clock"][:n], days.end_clock)
    return {k: v[:n].copy() for k, v in raw.items()}


def examples(folder, report, group, case, origin):
    for arm in ARMS:
        item = report["arms"][arm]
        params = case.params * np.asarray(daily_labels.ARMS[arm])
        np.testing.assert_array_equal(item["parameters"], params)
        if group == "cold":
            raw = pkg.read_npz(folder / (arm + ".npz"), item["sha"])
        else:
            raw, proof = daily_fit.labels(folder, origin, arm, case.days)
            verify(proof["daily"] == item["sha"], "warm daily file")
        z = sliced(raw, case.days)
        del raw
        sample = daily_fit.sample(case.site, case.column, case.days, z)
        yield arm, params, sample, z["obs"]


def item(case, params, sample, obs, kind):
    """Targets are separate from the autonomous state and forcing arguments."""
    cold = case.seed is not None
    if kind == "conditional":
        first = (case.column.fast.soil.soil.roots,) if cold else ()
        return (sample, *first, case.site.initial_roots, case.column.fast.humrel, case.days.new_year)
    verify(kind == "joint", "stage")
    seed = (case.seed,) if cold else ()
    target = daily_joint.Target(obs, sample.target, sample.moisture, sample.roots)
    return (case.site, case.column, params, *seed, case.days, target)


class Dataset:
    rows = SITES

    def __init__(self, root, ident, group, kind):
        self.group, self.kind = group, kind
        self.years = 6 if kind == "conditional" else 1986 - START[group]
        self.data = {}
        self.roster = self.load(root, ident)

    def load(self, root, ident):
        rows = manifest(root, self.group)
        roster = dict(
            protocol=t.PROTOCOL,
            archive=PRIOR if self.group == "warm" else t.FROZEN,
            group=self.group,
            years=self.years,
            sites={},
        )
        for site in self.rows:
            full, proof = weather(root, ident, site, self.group)
            case = full._replace(days=t.prefix(full.days, CLOCK[self.group], self.years))
            del full
            roots = case.site.initial_roots
            verify(
                np.all(case.site.heat.njsc == 2)
                and roots.shape == (11,)
                and roots[0] == 0
                and np.all(roots >= 0)
                and abs(roots.sum() - 1.0) < 1e-10,
                "annual root geometry",
            )
            folder, digest, report = label_info(root, site, self.group, rows[site])
            roster["sites"][site] = dict(
                case=proof.get("case", proof.get("report")),
                report=digest,
                first=int(case.days.end_clock[0]),
                last=int(case.days.end_clock[-1]),
                labels={k: report["arms"][k]["sha"] for k in ARMS},
            )
            for arm, params, sample, obs in examples(folder, report, self.group, case, proof):
                self.data[site, arm] = item(case, params, sample, obs, self.kind)
        verify(len(self.data) == 15, "three sites times five arms")
        return roster

    def recheck(self, root):
        rows = manifest(root, self.group)
        for key, row in rows.items():
            folder, digest, _ = label_info(root, key, self.group, row)
            stamp = self.roster["sites"][key]
            verify(digest == stamp["report"], "modified labels")
            for name, expected in stamp["labels"].items():
                t.verified(folder / (name + ".npz"), expected)
            case = root / bridge_cold_audit.LONG / "cases" / key
            if self.group == "warm":
                t.verified(case / "case.json", stamp["case"])
            else:
                verify(stamp["case"] == t.locked(key)["inputs"]["report"], "weather report")
        return self.roster

    def get(self, site, arm):
        return self.data[site, arm]

    def normalize(self):
        from .shared_data import normalize

        verify(self.kind == "conditional", "normalization subset")
        return normalize(self.get(site, arm)[0] for site in self.rows for arm in ARMS)
