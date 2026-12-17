"""Offline PFT14 turnover diagnostics using the existing three v6 point archives."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import EDGES, MANIFEST, MONTHS, SITES, V6, digest, extract, maxabs, read_year, require, write_csv
from .carbon_audit import demand_parts, invert, settings

PARTS = [0, 5]


def rate(age, frac):
    """stomate_turnover.f90:577–655. Each class removes mass from the remainder."""
    probability = np.where(age > 365.0, np.minimum(0.99, (age / 730.0) ** 4 / 730.0), 0.0)
    return 1 - np.prod(1 - frac * probability, axis=-1)


def entry(d, inv):
    """Reconstruct pre-turnover classes from incoming states and signed stock flows."""
    age = d["leaf_age"][:-1].copy()
    mass = d["biomass"][:-1, 0] - inv["draw"][:, 0]
    new = inv["alloc"][:, 0]
    require(np.all(mass > 0) and np.all(mass + new > 0), "leaf reset")
    classes = d["leaf_frac"][:-1] * mass[:, None]
    require(np.all(classes[:, 0] + new > 0), "empty youngest class")
    age[:, 0] *= classes[:, 0] / (classes[:, 0] + new)
    classes[:, 0] += new
    frac = classes / (mass + new)[:, None]
    np.testing.assert_allclose(frac.sum(1), 1.0, rtol=0, atol=1e-12)
    return age, frac


def endpoint(start, net, mort, h):
    """Apply exact survival weights for a supplied sequence of pre-mortality net additions."""
    factors = (1 - mort) * (1 - h)
    weights = np.cumprod(factors[::-1])[::-1]
    return weights[0] * start + weights @ net


def root_rule(light, resource):
    """Re-evaluate the paper's PFT14 split before the fruit deduction."""
    sap = 1.05 * resource / (2 * light + resource)
    initial_root = np.maximum(0.15, 1.05 * light / (light + 2 * resource))
    leaf = np.clip(1 - initial_root - sap, 0.2, 0.5)
    return 1 - leaf - sap


def root_limits(z, contract, d):
    """Light at day entry and resource limit from the updated daily memories."""
    (level,) = [x for x in contract["static_conditions"]["landpoint_static_leaves"] if x["name"] == "diaglev"]
    depth = z["landpoint_static"][level["start"] : level["stop"]]
    weights = -np.diff(np.exp(-np.r_[0, depth] / 0.2)) / (1 - np.exp(-depth[-1] / 0.2))
    temp = d["tsoil_month"][1:] @ weights
    wet = d["soilhum_month"][1:] @ weights
    proxy = np.clip(np.clip(wet, 0.5, 1.0) * np.clip(2 ** ((temp - 273.15 - 25) / 10), 0.1, 1.0), 0.1, 1.0)
    resource = np.minimum(np.clip(d["moiavail_week"][1:], 0.1, 1.0), proxy)
    light = np.maximum(0.1, np.exp(-0.5 * d["lai"][:-1]))
    return light, resource


def root_flow(light, resource, available):
    fraction = root_rule(light, resource)
    return available * 0.975 * fraction * np.where(fraction > 0, 0.72, 1.0)


def check_root(z, contract, d, inv):
    light, resource = root_limits(z, contract, d)
    available = d["GPP"] - inv["raw"] + inv["draw"].sum(1)
    predicted = root_flow(light, resource, available)
    error = maxabs(predicted - inv["alloc"][:, 5])
    require(error < 1e-10, "fine root allocation")
    expected = (available > 0) & (resource > 6.4 * light)
    np.testing.assert_array_equal(expected, inv["alloc"][:, 5] < -1e-10)
    return dict(negative_root_days=int(expected.sum()), root_alloc_max_error=error)


def annual(d, inv, mort, site, year):
    age, frac = entry(d, inv)
    h = rate(age, frac)
    stocks = d["biomass"][:, PARTS]
    turn = d["turnover_daily"][1:, PARTS]
    exposed = stocks[1:] + turn
    net = (inv["alloc"] - inv["draw"] + inv["repair"])[:, PARTS]
    np.testing.assert_allclose((stocks[:-1] + net) * (1 - mort), exposed, rtol=0, atol=1e-10)
    require(maxabs(turn - exposed * h[:, None]) < 1e-10, "unexplained age loss")
    day_start = rate(d["leaf_age"][:-1], d["leaf_frac"][:-1])
    avg_age = rate((age * frac).sum(1, keepdims=True), np.ones((len(age), 1)))
    offset = 365 - len(h)
    months = []
    for month in range(1 + offset, 13):
        lo, hi = EDGES[month - 1 : month + 1] - offset
        sl = slice(lo, hi)
        total = turn[sl].sum(0)
        rates = {
            "four_class": h[sl],
            "mean_age": avg_age[sl],
            "day_start": day_start[sl],
            "month_start": np.full(hi - lo, day_start[lo]),
        }
        for label, hazard in rates.items():
            loss = hazard @ exposed[sl]
            end = endpoint(stocks[lo], net[sl], mort, hazard)
            if label == "four_class":
                np.testing.assert_allclose(end, stocks[hi], rtol=0, atol=1e-10)
            for i, name in enumerate(("leaf", "root")):
                months.append(
                    dict(
                        site=site,
                        year=year,
                        month=month,
                        primary=int(month in MONTHS[year]),
                        group=label,
                        organ=name,
                        observed_loss=total[i],
                        loss_given_stocks=loss[i],
                        loss_error=loss[i] - total[i],
                        observed_end=stocks[hi, i],
                        end_error=end[i] - stocks[hi, i],
                    )
                )
    checks = dict(
        site=site,
        year=year,
        n=len(h),
        max_daily_error=maxabs(turn - exposed * h[:, None]),
        nonzero_days=int((h > 0).sum()),
        missed_days_mean=int(((h > 0) & (avg_age == 0)).sum()),
        daily_start_error=maxabs(turn - exposed * day_start[:, None]),
    )
    return months, checks


def run(root, archive, output):
    raw = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(digest(raw) == MANIFEST, "v6 manifest")
    m = json.loads(raw)
    require(m["teacher_git_head"] == V6 and m["markov_contract"]["active_pft_indices"] == [0, 13], "teacher")
    require(
        json.loads((archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST, "archive"
    )
    results, checks = [], []
    for site in SITES:
        ref = resolve_paper_landpoint_reference(root, site)
        require(ref.layout == "raw_server_copy", "station")
        mort = settings(ref)
        (critical,) = [
            float(line.split("=")[1])
            for line in ref.used_run_def.read_text().splitlines()
            if line.strip().startswith("LEAFAGECRIT__00014 ")
        ]
        require(critical == 730.0, site)
        path = archive / "points" / (site + ".sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            for year in MONTHS:
                (row,) = [r for r in m["shards"] if r["landpoint_id"] == site and r["year"] == year]
                z = read_year(db, row, m["markov_contract_sha256"])
                d = extract(z, m["markov_contract"])
                inv, _ = invert(d, demand_parts(z, m["markov_contract"]), mort)
                records, control = annual(d, inv, mort, site, year)
                results.extend(records)
                checks.append({**control, **check_root(z, m["markov_contract"], d, inv)})
    require(len(results) == 177 * 4 * 2 and sum(r["n"] for r in checks) == 5472, "sampling")
    metrics = []
    for scope in ("primary", "all"):
        for group in sorted({r["group"] for r in results}):
            for organ in ("leaf", "root"):
                rows = [
                    r
                    for r in results
                    if (r["primary"] or scope == "all") and r["group"] == group and r["organ"] == organ
                ]
                loss = sum(r["observed_loss"] for r in rows)
                errors = np.array([r["loss_error"] for r in rows])
                ends = np.array([r["end_error"] for r in rows])
                metrics.append(
                    dict(
                        scope=scope,
                        group=group,
                        organ=organ,
                        n=len(rows),
                        abs_over_total=np.abs(errors).sum() / loss,
                        bias_over_total=errors.sum() / loss,
                        max_loss_error=maxabs(errors),
                        end_mae=np.abs(ends).mean(),
                        end_max=maxabs(ends),
                    )
                )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [("months", results), ("years", checks), ("metrics", metrics)]:
        write_csv(output / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.archive, args.output)
