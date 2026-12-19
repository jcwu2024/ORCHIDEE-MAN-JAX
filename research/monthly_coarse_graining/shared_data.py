"""Read only the specified partition of the frozen spatial experiment.

All primary training trajectories start at the physical restart. Archive
checks run before sampling, and on each subsequent array load. Sharing the
forcing between arms does not share the plant or prognostic fast state.
"""

import json
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_joint as joint
from . import panel_labels as panel
from .archive_panel import selection
from .compact_run import interval
from .daily_labels import ARMS
from .delivery_capture import sha, verify

SELECTION = "9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1"
FLOOR = np.array([1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0])


class Case(NamedTuple):
    site: object
    state: object
    params: object
    days: object
    origin: dict


def group_sites(folder, group, prefix=None):
    order, digest = selection(folder / "selection.json")
    verify(digest == SELECTION and group in panel.ARM_PLAN, "unknown experiment or partition")
    ordered = [site for site, g in order if g == group]
    if prefix is not None:
        verify(group == "train" and 0 < prefix < len(ordered), "only training prefixes are allowed")
        ordered = ordered[:prefix]
    return ordered


def roster(folder, group, prefix=None):
    """Record every scheduled site. A pending site may never be treated as excluded."""
    sites = group_sites(folder, group, prefix)
    rows = []
    for site in sites:
        verify(panel.terminal(folder, site, group, SELECTION), f"still pending: {site}")
        raw = (folder / "label-receipts" / f"{site}.json").read_bytes()
        label = json.loads(raw)
        r = dict(site=site, status=label["status"], receipt=sha(raw), case_receipt=label["case_receipt_sha256"])
        if label["status"] == "admitted":
            verify(label["days"] == panel.DAYS, "label days")
            r.update(case=label["case_sha256"], report=label["run_sha256"], arms=label["arms"])
        else:
            r["reason"] = label["reason"]
        rows.append(r)
    return dict(selection=SELECTION, group=group, prefix=prefix, rows=rows)


def load_case(folder, ident, physics, row, count=panel.DAYS):
    """Check the original public package and calendar without opening target arrays."""
    site = row["site"]
    raw = (folder / "receipts" / f"{site}.json").read_bytes()
    verify(sha(raw) == row["case_receipt"], "admission changed")
    receipt = json.loads(raw)
    data, origin, met = package.load(folder / "cases" / site, ident, physics)
    verify(origin["case"] == row["case"] and receipt["site"] == site, "case identity changed")
    static, state, params, days = panel.checked_input(data, dict(origin=origin), receipt)
    verify([y["year"] for y in met["years"]] == list(range(1963, 1969)), "weather years")
    return Case(static, state, params, interval(days, int(state.clock), 0, count), origin)


def reference(folder, row, case, name):
    verify(name in row["arms"], "arm outside partition")
    params = case.params * np.array(ARMS[name])
    z, proof = fit.labels(folder / "labels" / row["site"], case.origin, name, case.days)
    verify(proof["report"] == row["report"] and proof["daily"] == row["arms"][name], "target changed")
    np.testing.assert_array_equal(proof["parameters"], params)
    return params, z


class Moments:
    """Population mean and variance, one trajectory at a time, avoiding a full stack."""

    def __init__(self):
        self.count = 0

    def add(self, x):
        a = np.asarray(x, dtype=np.float64)
        verify(a.ndim in (2, 3) and a.shape[1] == 48 and len(a) > 0, "expected days and half hours")
        size = len(a) * 48
        mean = a.mean(axis=(0, 1))
        m2 = ((a - mean) ** 2).sum(axis=(0, 1))
        if self.count == 0:
            self.mean, self.m2 = mean, m2
        else:
            verify(mean.shape == self.mean.shape, "variable count")
            total = self.count + size
            delta = mean - self.mean
            self.m2 = self.m2 + m2 + delta**2 * (self.count * size / total)
            self.mean = self.mean + delta * (size / total)
        self.count += size

    def scale(self, floor):
        from .daily_boundary import Scale

        verify(self.count and np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.m2)), "normalizer data")
        return Scale(self.mean, np.maximum(floor, np.sqrt(self.m2 / self.count)))


def normalize(samples):
    from .daily_boundary import Norm

    weather, q, temp = Moments(), Moments(), Moments()
    for s in samples:
        weather.add(s.weather)
        q.add(np.asarray(s.target.qsurf) - np.asarray(s.qair))
        temp.add(s.target.stempdiag)
    return Norm(weather.scale(FLOOR), q.scale(0.001), temp.scale(1.0))


def schedule(sites, epochs, seed):
    """Every epoch visits each site once per arm. The random order does not use losses."""
    verify(len(sites) > 0 and len(set(sites)) == len(sites) and epochs > 0, "schedule")
    rng = np.random.default_rng(seed)
    arms = fit.FIT_ARMS
    for _ in range(epochs):
        perm = {site: rng.permutation(arms).tolist() for site in sites}
        for k in range(len(arms)):
            for site in rng.permutation(sites).tolist():
                yield site, perm[site][k]


class Training:
    """Bound resident memory by the number of atmospheric cases and cached examples."""

    def __init__(self, folder: Path, ident, physics, years, prefix, case_cache=8, example_cache=0):
        verify(1 <= years <= 6 and case_cache >= 1 and example_cache >= 0, "training options")
        self.folder, self.ident, self.physics = folder, ident, physics
        self.count = years * 365
        self.roster = roster(folder, "train", prefix)
        self.rows = {r["site"]: r for r in self.roster["rows"] if r["status"] == "admitted"}
        verify(len(self.rows) > 0, "no usable training rows")
        self.case_cache, self.example_cache = case_cache, example_cache
        self.cases, self.examples = OrderedDict(), OrderedDict()

    def case(self, site):
        verify(site in self.rows, "outside training set")
        if site not in self.cases:
            if len(self.cases) >= self.case_cache:
                self.cases.popitem(last=False)
            self.cases[site] = load_case(self.folder, self.ident, self.physics, self.rows[site], self.count)
        self.cases.move_to_end(site)
        return self.cases[site]

    def read(self, site, arm):
        verify(arm in fit.FIT_ARMS, "non-training arm")
        key = (site, arm)
        if key in self.examples:
            self.examples.move_to_end(key)
            return self.examples[key]
        c = self.case(site)
        params, z = reference(self.folder, self.rows[site], c, arm)
        result = params, fit.sample(c.site, c.state, c.days, z), z["obs"]
        if self.example_cache:
            if len(self.examples) >= self.example_cache:
                self.examples.popitem(last=False)
            self.examples[key] = result
        return result

    def normalizer(self):
        return normalize(self.read(s, a)[1] for s in self.rows for a in fit.FIT_ARMS)

    def conditional(self, site, arm):
        return (self.read(site, arm)[1],)

    def coupled(self, site, arm):
        c = self.case(site)
        params, sample, obs = self.read(site, arm)
        return c.site, c.state, params, c.days, joint.Target(obs, sample.target, sample.moisture, sample.roots)
