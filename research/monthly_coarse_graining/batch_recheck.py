"""Audit the A7 comparison from daily NPZ outputs without importing the model or the original scorers.

An independent reduction checks the two observation calendars, perturbation errors,
three-way choices and their physical consequences. It never calls a forecast.
"""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from time import process_time

import numpy as np

ARMS = ("base", "mixed_lo", "mixed_hi")
DEV = ("163.0-101.0", "259.0-097.0", "339.0-097.0", "261.0-095.0", "321.0-075.0", "237.0-069.0", "003.0-077.0")
LONG = (
    "021.0-111.0",
    "189.0-093.0",
    "313.0-079.0",
    "273.0-109.0",
    "115.0-123.0",
    "331.0-067.0",
    "009.0-087.0",
    "193.0-079.0",
    "249.0-111.0",
)
KEY = ("family", "task", "seed", "mode")
SITE = (*KEY, "backend", "site")
MONTH_EDGES = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def raw(path, digest):
    content = path.read_bytes()
    check(sha256(content).hexdigest() == digest, f"changed {path}")
    return content


def obs(path, digest, years):
    with np.load(BytesIO(raw(path, digest)), allow_pickle=False) as f:
        x = f["obs"]
        np.testing.assert_array_equal(f["clock"], 35040 + np.arange(1, 365 * years + 1) * 48)
    check(x.shape == (365 * years, 6) and np.isfinite(x).all(), "incomplete trajectory")
    return x.reshape(years, 365, 6)


def monthly(x):
    return np.stack([np.mean(x[:, a:b], axis=1) for a, b in pairwise(MONTH_EDGES)], axis=1)


def columns(x):
    means = monthly(x)
    return [x[:, -1, j] if j in (2, 3) else means[:, :, j] for j in range(6)]


def rms(v):
    return np.linalg.norm(v.ravel()) / np.sqrt(v.size)


def score(residual, base):
    # Transform the *daily differences*, in contrast to differencing monthly means.
    floors = (0.25, 0.20, 1.0, 1.0, 0.10, 0.05)
    return np.mean([rms(x) / max(rms(y), f) for x, y, f in zip(columns(residual), columns(base), floors, strict=True)])


def vector(x):
    means = monthly(x)
    return np.column_stack((means[:, :, 0], means[:, :, 4] + means[:, :, 5], x[:, -1, 2:4]))


def costs(candidates, y):
    # One scale per monthly flux channel, one per year-end stock observation.
    sd = np.maximum(np.abs(y) * 0.05, 0.25)
    for a, b in ((0, 12), (12, 24)):
        sd[:, a:b] = max(0.01, 0.05 * rms(y[:, a:b]))
    return np.sum(np.square((candidates - y) / sd), axis=(1, 2)) / 2


def choice(cost):
    selected = np.flatnonzero(abs(cost - cost.min()) <= 1e-10 * (1 + abs(cost.min())))
    return ARMS[selected[0]] if len(selected) == 1 else "tie"


def index(folder, meta, seal, name, keys):
    source = raw(folder / (name + ".tsv"), seal[name]).decode("utf8").splitlines()
    rows = {tuple(r[k] for k in keys): r for r in csv.DictReader(source, delimiter="\t")}
    check(len(rows) == meta["counts"][name] == len(source) - 1, f"row identity {name}")
    return rows


class Audit:
    def __init__(self, root, folder, meta, seal):
        self.base = (root / "outputs" / "research" / "monthly_coarse_graining").resolve()
        self.paths = {h: Path(p).resolve() for p, h in meta["proof"].items()}
        self.dev = index(folder, meta, seal, "development", SITE)
        self.long = index(folder, meta, seal, "endpoints", SITE)
        self.choices = index(folder, meta, seal, "choices", (*SITE, "target"))
        self.terms = index(folder, meta, seal, "terms", (*SITE, "target", "step"))
        self.annual = index(folder, meta, seal, "annual", (*SITE, "year"))
        self.count = Counter()
        self.worst = Counter()

    def numeric(self, label, x, y):
        a, b = float(x), float(y)
        check(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-10 + 1e-12 * abs(a), f"{label} {a} {b}")
        self.worst[label] = max(self.worst[label], abs(a - b))

    def outcomes(self, key, teacher, predicted):
        fit, later = [np.stack([vector(x[s]) for x in teacher]) for s in (slice(3), slice(3, None))]
        estimate = np.stack([vector(x[:3]) for x in predicted])
        corrected = estimate + (fit[0] - estimate[0])
        for i, target in enumerate(ARMS):
            item = self.choices.pop((*key, target))
            exact = costs(fit, fit[i])
            future = costs(later, later[i])
            values = dict(physical=exact, own=costs(estimate, fit[i]), shared=costs(corrected, fit[i]))
            for j, arm in enumerate(ARMS):
                term = self.terms.pop((*key, target, arm))
                for method, values_by_arm in values.items():
                    self.numeric("objective", values_by_arm[j], term[method])
                p, h, q = [v[j] - v[0] for v in (exact, values["shared"], values["own"])]
                for field, value in (
                    ("physical_change", p),
                    ("response_term", h - p),
                    ("baseline_term", q - h),
                    ("own_change", q),
                ):
                    self.numeric("change", value, term[field])
            for method, c in values.items():
                winner = choice(c)
                check(winner == item[method], "choice mismatch")
                if method != "physical":
                    for phase, loss in (("fit", exact), ("future", future)):
                        saved = item[method + "_" + phase + "_delta"]
                        if winner == "tie":
                            check(saved == "", "tie with physical delta")
                        else:
                            self.numeric(phase, loss[ARMS.index(winner)] - loss[0], saved)
            self.count["three_way"] += 1

    def validation(self, path, record, key):
        data = self.dev.pop(key)
        backend, site = key[-2:]
        trial = record[backend]
        check(data["status"] == trial["status"], "development status")
        if trial["status"] != "ok":
            check(not any(data[k] for k in "ABD"), "incomplete development site scored")
            return
        labels = self.base / "compact_20261219" / "panel" / "labels" / site
        teacher = [obs(labels / (k + ".npz"), record["reference"][k]["sha256"], 6) for k in ARMS]
        predicted = [obs(path / backend / (k + ".npz"), trial["arms"][k]["daily"], 6) for k in ARMS]
        errors = [h - p for h, p in zip(predicted, teacher, strict=True)]
        arm_scores = [score(e, teacher[0]) for e in errors]
        response = np.mean([score(e - errors[0], teacher[0]) for e in errors[1:]])
        for k, v in zip("ABD", (np.mean(arm_scores), arm_scores[0], response), strict=True):
            self.numeric(k, v, data[k])
        self.outcomes(key, teacher, predicted)
        self.count["development"] += 1

    def temporal(self, path, record, key):
        row = self.long.pop(key)
        backend = key[-2]
        trial = record["backends"][backend]
        check(row["status"] == trial["status"], "long status")
        if trial["status"] != "ok":
            check(not row["T"], "failed forecast scored")
            return
        p = obs(path / "reference.npz", record["reference"], 48)
        h = obs(path / backend / "base.npz", trial["daily"], 48)
        self.numeric("T", score(h[24:] - p[24:], p[24:]), row["T"])
        for i in range(48):
            year = self.annual.pop((*key, str(i + 1963)))
            for j, k in ((2, "AGB"), (3, "BGB")):
                self.numeric("physical_stock", p[i, -1, j], year[k + "_physical"])
                self.numeric("predicted_stock", h[i, -1, j], year[k + "_predicted"])
        self.count["long"] += 1

    def run(self, work):
        for model, row in work.items():
            for kind, sites, skip, test, table in (
                ("validation", DEV, "229.0-117.0", self.validation, self.dev),
                ("long", LONG, "083.0-113.0", self.temporal, self.long),
            ):
                digest = row[kind + "_report"]
                path = self.paths[digest]
                check(path.is_relative_to(self.base), "outside evidence root")
                records = json.loads(raw(path / "run.json", digest))["sites"]
                check(set(records) == set(sites) | {skip}, "unexpected station")
                for backend in ("strict", "signed"):
                    check(table.pop((*model, backend, skip))["status"] == "physical_failed", "missing expected failure")
                    for site in sites:
                        test(path / site, records[site], (*model, backend, site))
        check(not any((self.dev, self.long, self.terms, self.choices, self.annual)), "orphaned records")


def run(root, folder):
    cpu = process_time()
    seal = json.loads((folder / "complete.json").read_bytes())
    meta = json.loads(raw(folder / "run.json", seal["run"]))
    work = index(folder, meta, seal, "work", KEY)
    check(
        len(work) == 60 and set(meta["main"]) == set(LONG[:-1]) and set(meta["development"]) == set(DEV),
        "unexpected design",
    )
    checker = Audit(root, folder, meta, seal)
    checker.run(work)
    print(
        json.dumps(
            dict(
                summary=seal["run"],
                models=len(work),
                counts=checker.count,
                max_abs=checker.worst,
                cpu_s=process_time() - cpu,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.summary)
