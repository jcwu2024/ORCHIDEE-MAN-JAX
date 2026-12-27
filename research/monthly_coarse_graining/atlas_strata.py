"""D9 descriptive spatial checks. No refitting or resampling as independent observations.

Keep the registered equal-site contrasts. Also report equal 10-degree block
weight and leave-one-block-out ranges of those paired mean differences.
1961 forcing summaries describe coverage only. No held-out outcome access.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import atlas_figure as figure
from . import atlas_plan as plan
from . import atlas_score as score
from . import teacher50_store as store
from .delivery_capture import sha, verify


def block(s):
    return ",".join(plan.ROWS[s][k] for k in ("block_lon_index", "block_lat_index"))


def profile(sites):
    sites = sorted(sites)
    verify(set(sites) <= set(plan.SITES) and len(set(sites)) == len(sites), "only training or development identities")
    if not sites:
        return dict(count=0)

    def figures(key):
        v = np.array([float(plan.ROWS[s][key]) for s in sites])
        verify(np.isfinite(v).all(), "static forcing")
        return dict(zip(("min", "median", "max"), np.percentile(v, (0, 50, 100)).tolist(), strict=True))

    return dict(
        count=len(sites),
        blocks=dict(Counter(map(block, sites))),
        soil=dict(Counter(plan.SITES[s] for s in sites)),
        **{k: figures(k) for k in ("latitude", "longitude", "rain_mm_yr_1961", "tmean_C_1961")},
        **{k: sum(int(plan.ROWS[s][k]) for s in sites) for k in ("default_soil", "cold_or_snow_1961", "warn15")},
    )


def spatial(values, blocks):
    verify(set(values) == set(blocks) and values and np.isfinite(list(values.values())).all(), "matched observations")
    grouped = defaultdict(list)
    for s, x in values.items():
        grouped[blocks[s]].append(x)

    def mean(x):
        return float(np.mean(x))

    local = {k: mean(v) for k, v in grouped.items()}
    leave = {k: mean([x for s, x in values.items() if blocks[s] != k]) for k in grouped if len(grouped) > 1}
    return dict(
        sites=len(values),
        blocks=len(grouped),
        site_mean=mean(list(values.values())),
        block_mean=mean(list(local.values())),
        improved_blocks=sum(d < 0 for d in local.values()),
        by_block=local,
        without=leave,
        low=min(leave.values(), default=None),
        high=max(leave.values(), default=None),
    )


def paired(r, ref, mode):
    summary = r["report"][ref][mode]
    sites = summary["common"]
    verify(set(sites) <= set(plan.DEV) and len(set(sites)) == len(sites), "development membership")
    if not sites:
        return dict(cohort=profile(sites))
    blocks = {s: block(s) for s in sites}
    v = {}
    names = [m["name"] for m in r["models"]]
    for name in names:
        v[name] = {
            s: score.pair(r["rows"][s][ref]["annual"], r["rows"][s]["models"][name][mode]["annual"]) for s in sites
        }
    comparisons = {}
    for baseline in names[:-1]:
        changes = {}
        for field in score.scoring.METRICS:
            for stock in score.scoring.STOCK:
                key = field + "_" + stock
                effect = spatial({s: v[names[-1]][s][key] - v[baseline][s][key] for s in sites}, blocks)
                np.testing.assert_allclose(
                    effect["site_mean"], summary["contrasts"][baseline][key]["delta"], rtol=0, atol=1e-10
                )
                changes[key] = effect
        comparisons[baseline] = changes
    return dict(cohort=profile(sites), contrasts=comparisons)


def run(a):
    r, seen = figure.load(a)
    coverage = dict(
        assigned_train=profile(plan.TRAIN),
        updated=profile(seen),
        not_updated=profile(set(plan.TRAIN) - seen),
        assigned_dev=profile(plan.DEV),
    )
    verify(
        len(coverage["assigned_dev"]["blocks"]) == 10 and len(coverage["assigned_train"]["blocks"]) == 73,
        "fixed spatial blocks",
    )
    result = {}
    for ref in score.REFERENCES:
        covered = {s for s, row in r["rows"].items() if "annual" in row[ref]}
        coverage[ref] = profile(covered)
        coverage[ref + "_unavailable"] = profile(set(plan.DEV) - covered)
        result[ref] = {mode: paired(r, ref, mode) for mode in score.MODES}
    dest = a.root / score.data.OUT / "strata" / f"{score.roll.name(a.epoch)}-{a.version:02}"
    dest.mkdir(parents=True, exist_ok=False)
    report = store.seal(
        dest,
        dict(
            protocol=plan.PROTOCOL,
            split=plan.SPLIT_SHA,
            physics=plan.meta.TREE,
            ledger=a.ledger,
            score=a.score,
            source=sha(Path(__file__).read_bytes()),
            coverage=coverage,
            by_reference=result,
        ),
    )
    print(dest, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--label", default="final")
    p.add_argument("--ledger", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--version", type=int, default=1)
    run(p.parse_args())
