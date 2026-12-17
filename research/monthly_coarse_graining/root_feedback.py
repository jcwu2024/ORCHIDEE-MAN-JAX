"""Isolate the effects of monthly substitutions on recorded fine-root flows.

Every day uses the archived carbon supply. No perturbed state is propagated.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import EDGES, MANIFEST, MONTHS, SITES, V6, digest, extract, maxabs, read_year, require, write_csv
from .carbon_audit import EPS, GROWTH, allocation_checks, demand_parts, invert, settings
from .turnover_audit import check_root, endpoint, entry, rate, root_flow, root_limits

TRANSITION = range(1968, 1973)


def substitutes(light, resource, available):
    """Compare fixed light with a perfectly known mean of the daily resource limits."""
    return {
        "control": root_flow(light, resource, available),
        "start_light": root_flow(light[0], resource, available),
        "mean_resource": root_flow(light, resource.mean(), available),
        "both": root_flow(light[0], resource.mean(), available),
    }


def monthly(site, year, z, contract, mort, d, inv):
    check_root(z, contract, d, inv)
    light, resource = root_limits(z, contract, d)
    supply = d["GPP"] - inv["raw"] + inv["draw"].sum(1)
    h = rate(*entry(d, inv))
    stocks = d["biomass"][:, 5]
    flow = inv["alloc"][:, 5]
    # Only negative allocations escape the growth deduction in this sample.
    np.testing.assert_allclose(inv["negative"], np.maximum(-flow, 0), rtol=0, atol=EPS)
    credit = inv["repair"][:, 5]
    net = flow - inv["draw"][:, 5]
    np.testing.assert_allclose((stocks[:-1] + net + credit) * (1 - mort) * (1 - h), stocks[1:], rtol=0, atol=EPS)
    offset = 365 - len(flow)
    for month in range(1 + offset, 13):
        lo, hi = EDGES[month - 1 : month + 1] - offset
        sl = slice(lo, hi)
        raw = endpoint(stocks[lo], net[sl], mort, h[sl])
        carried = endpoint(0, credit[sl], mort, h[sl])
        np.testing.assert_allclose(raw + carried, stocks[hi], rtol=0, atol=EPS)
        hits = np.flatnonzero(credit[sl] > 0)
        truth = flow[sl]
        row = dict(
            site=site,
            year=year,
            month=month,
            days=len(truth),
            window="transition" if year in TRANSITION else "previous",
            light_start=light[lo],
            light_end=light[hi - 1],
            resource_min=resource[sl].min(),
            resource_max=resource[sl].max(),
            stock_start=stocks[lo],
            stock_end=stocks[hi],
            allocation=truth.sum(),
            abs_daily_sum=np.abs(truth).sum(),
            neg_days=int((truth < -EPS).sum()),
            credit_days=len(hits),
            first_negative_day=int(np.argmax(truth < -EPS)) + 1 if np.any(truth < -EPS) else "",
            first_credit_day=int(hits[0]) + 1 if len(hits) else "",
            credit=credit[sl].sum(),
            credit_at_end=carried,
            no_credit_end=raw,
            clip_once_error=max(raw, 0) - stocks[hi],
            clip_once_credit_error=max(-raw, 0) - credit[sl].sum(),
            npp=d["NPP"][sl].sum(),
        )
        for key, estimated in substitutes(light[sl], resource[sl], supply[sl]).items():
            row[key + "_total"] = estimated.sum()
            # Only the signed allocation term changes. Hold raw demand and all
            # credits fixed. This is not a recomputed NPP trajectory.
            row[key + "_growth_effect"] = GROWTH * (np.maximum(-estimated, 0) - np.maximum(-truth, 0)).sum()
            row[key + "_neg_days"] = int((estimated < -EPS).sum())
            row[key + "_disagree"] = int(np.count_nonzero((estimated < -EPS) != (truth < -EPS)))
        yield row


def summarize(rows):
    for scope in ("previous", "transition"):
        selected = [r for r in rows if r["window"] == scope]
        for group in ("control", "start_light", "mean_resource", "both"):
            truth = np.array([r["allocation"] for r in selected])
            predicted = np.array([r[group + "_total"] for r in selected])
            yield dict(
                window=scope,
                group=group,
                months=len(selected),
                days=sum(r["days"] for r in selected),
                neg_day_disagreements=sum(r[group + "_disagree"] for r in selected),
                neg_month_disagreements=int(np.count_nonzero((predicted < -EPS) != (truth < -EPS))),
                abs_month_error=np.abs(predicted - truth).sum(),
                error_over_daily_mass=np.abs(predicted - truth).sum() / sum(r["abs_daily_sum"] for r in selected),
                max_month_error=maxabs(predicted - truth),
            )


def run(root, archive, output):
    raw = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(digest(raw) == MANIFEST, "v6 manifest")
    m = json.loads(raw)
    require(m["teacher_git_head"] == V6 and m["markov_contract"]["active_pft_indices"] == [0, 13], "teacher")
    require(
        json.loads((archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST, "archive"
    )
    rows, checks = [], []
    contract = m["markov_contract"]
    for site in SITES:
        ref = resolve_paper_landpoint_reference(root, site)
        require(ref.layout == "raw_server_copy", "station")
        mort = settings(ref)
        path = archive / "points" / (site + ".sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            previous = None
            for year in sorted(set(MONTHS).union(TRANSITION if site == SITES[2] else ())):
                (row,) = [r for r in m["shards"] if r["landpoint_id"] == site and r["year"] == year]
                if previous and year == previous["year"] + 1:
                    require(previous["checkpoint_sha256"] == row["preceding_checkpoint_sha256"], "checkpoint")
                z = read_year(db, row, m["markov_contract_sha256"])
                d = extract(z, contract)
                inv, _ = invert(d, demand_parts(z, contract), mort)
                if year in TRANSITION:
                    checks.extend(allocation_checks(ref, year, inv["alloc"], root))
                rows.extend(monthly(site, year, z, contract, mort, d, inv))
                previous = row
    require(len(rows) == 237 and sum(r["days"] for r in rows) == 7207, "sampling")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "months.csv", rows)
    write_csv(output / "summary.csv", list(summarize(rows)))
    write_csv(output / "annual_fortran.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.archive, args.output)
