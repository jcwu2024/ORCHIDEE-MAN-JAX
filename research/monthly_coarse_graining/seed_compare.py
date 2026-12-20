"""Paired repeated-seed development and future-window statistics."""

from itertools import product
from math import isfinite
from statistics import fmean

from . import window_analysis as analysis
from .delivery_capture import verify

FAMILIES = ("m48", "m96", "attention", "timescale")
TASKS = ("core29", "expanded")
SEEDS = (17, 43, 71)
METRICS = ("A", "B", "D", "T")
EXPECTED = {"A": 7, "B": 7, "D": 7, "T": 8}
CHECKS = ("complete", "D_lower", "D_majority", "A_protected", "B_protected")


def model_values(models):
    """Require the frozen model grid, while allowing any individual forecast to fail."""
    verify(bool(models) and all(isinstance(k, tuple) and len(k) == 3 for k in models), "repeat model keys")
    tasks = {k[1] for k in models}
    verify(tasks in ({"expanded"}, set(TASKS)), "repeat task grid")
    tasks = tuple(t for t in TASKS if t in tasks)
    verify(set(models) == set(product(FAMILIES, tasks, SEEDS)), "incomplete or unexpected repeat model grid")

    values = {}
    known = {k: set() for k in METRICS}
    for key, backends in models.items():
        verify(set(backends) == set(analysis.BACKENDS), "repeat backend grid")
        for backend, info in backends.items():
            verify(
                "by_site" in info
                and "future" in info
                and isinstance(info["by_site"], dict)
                and isinstance(info["future"], dict)
                and info.get("planned", 8) == 8,
                "repeat forecast denominators",
            )
            verify(all(set(("A", "B", "D")) <= set(v) for v in info["by_site"].values()), "development station metrics")
            data = {k: {s: float(row[k]) for s, row in info["by_site"].items()} for k in METRICS[:3]}
            data["T"] = {s: float(t) for s, t in info["future"].items()}
            for metric, stations in data.items():
                verify(
                    len(stations) <= EXPECTED[metric]
                    and all(isinstance(s, str) and isfinite(v) for s, v in stations.items()),
                    "invalid station metric or denominator",
                )
                known[metric].update(stations)
            values[(*key, backend)] = data
    verify(all(len(known[k]) <= EXPECTED[k] for k in METRICS), "changed reference station cohort")
    return tasks, values, {k: sorted(v) for k, v in known.items()}


def contrasts(tasks):
    for task in tasks:
        for family in FAMILIES[1:]:
            yield f"{family}_minus_m48_{task}", ("m48", task), (family, task)
    if tasks == TASKS:
        for family in FAMILIES:
            yield f"{family}_expanded_minus_core29", (family, "core29"), (family, "expanded")


def site_means(by_seed, sites):
    """A site's average exists only when its three seed values all exist."""
    counts = {s: sum(s in by_seed[k] for k in SEEDS) for s in sites}
    means = {s: fmean(by_seed[k][s] for k in SEEDS) for s in sites if counts[s] == len(SEEDS)}
    return means, counts


def sign(value):
    return int(value > 0) - int(value < 0)


def pair_fields(result, expected, known):
    """Flatten the original paired result without changing its metric definitions."""
    a, b, d = result["before"], result["after"], result["delta"]
    left, right = result["available"]
    leave = result["leave_one_out"]
    return dict(
        expected=expected,
        known_sites=known,
        before_available=left["n"],
        after_available=right["n"],
        n=result["n"],
        before_mean=a["mean"],
        after_mean=b["mean"],
        delta_mean=d["mean"],
        delta_median=d["median"],
        delta_min=d["min"],
        delta_max=d["max"],
        min_site=d["min_site"],
        max_site=d["max_site"],
        relative_pct=result["relative_pct"],
        improved=result["improved"],
        worse=result["worse"],
        tied=result["tied"],
        lost=len(result["lost"]),
        gained=len(result["gained"]),
        loo_n=len(leave),
        loo_min=min(leave.values(), default=None),
        loo_max=max(leave.values(), default=None),
        loo_flip_count=sum(sign(v) != sign(d["mean"]) for v in leave.values()),
        unstable=result["unstable"],
    )


def decision_fields(decision):
    """The registered rule is applied to each seed's development scores only."""
    return {
        **{f"dev_{k}": None if decision is None else decision["checks"][k] for k in CHECKS},
        "dev_eligible": None if decision is None else decision["eligible"],
        "dev_unstable": None if decision is None else decision["unstable"],
    }


def site_rows(header, before, after, result, sites, before_counts, after_counts):
    """Retain incomplete pairs and their seed availability, without inventing scores."""
    for site in sites or (None,):
        has_before, has_after = site in before, site in after
        if site is None:
            status = "no_reported_sites"
        elif has_before and has_after:
            status = "paired"
        elif has_before:
            status = "reference_only"
        elif has_after:
            status = "candidate_only"
        else:
            status = "missing_both"
        yield dict(
            **header,
            site=site,
            status=status,
            before_seed_count=before_counts.get(site, 0),
            after_seed_count=after_counts.get(site, 0),
            before=before.get(site),
            after=after.get(site),
            delta=result["by_site"].get(site, {}).get("delta"),
            leave_one_out_delta=result["leave_one_out"].get(site),
        )


def robust_fields(results, decisions, averaged, expected):
    """Report observed seed range, direction and decisions with explicit completeness."""
    deltas = {seed: results[seed]["delta"]["mean"] for seed in SEEDS}
    observed = [x for x in deltas.values() if x is not None]
    signs = [sign(x) for x in observed]
    positive, negative, zero = signs.count(1), signs.count(-1), signs.count(0)
    full_decisions = [d["eligible"] for d in decisions.values() if d["checks"]["complete"]]
    favorable = sum(d["eligible"] for d in decisions.values())
    averaged_delta = averaged["delta"]
    return dict(
        expected=expected,
        **{f"n_{seed}": results[seed]["n"] for seed in SEEDS},
        **{f"delta_{seed}": deltas[seed] for seed in SEEDS},
        **{f"dev_eligible_{seed}": decisions[seed]["eligible"] for seed in SEEDS},
        seeds_with_pairs=len(observed),
        complete_seeds=sum(r["n"] == expected for r in results.values()),
        missing_seeds=sum(r["n"] == 0 for r in results.values()),
        delta_min=min(observed, default=None),
        delta_max=max(observed, default=None),
        negative_seeds=negative,
        positive_seeds=positive,
        zero_seeds=zero,
        all_three_direction_consistent=len(signs) == len(SEEDS) and len(set(signs)) == 1,
        direction_flip=bool(negative and positive),
        loo_unstable_seeds=sum(r["unstable"] for r in results.values()),
        dev_complete_seeds=len(full_decisions),
        dev_favorable_count=favorable,
        dev_all_three_favorable=favorable == len(SEEDS),
        dev_decision_flip_complete=bool(full_decisions and any(full_decisions) and not all(full_decisions)),
        site_mean_before_available=averaged["available"][0]["n"],
        site_mean_after_available=averaged["available"][1]["n"],
        site_mean_n=averaged["n"],
        site_mean_before=averaged["before"]["mean"],
        site_mean_after=averaged["after"]["mean"],
        site_mean_delta=averaged_delta["mean"],
        site_mean_relative_pct=averaged["relative_pct"],
        site_mean_improved=averaged["improved"],
        site_mean_worse=averaged["worse"],
        site_mean_tied=averaged["tied"],
        site_mean_unstable=averaged["unstable"],
    )


def tables(models):
    """Pair within backend and seed, then compare station means across all three seeds."""
    tasks, values, known = model_values(models)
    pairs, robust, station_rows = [], [], []
    for contrast, reference, candidate in contrasts(tasks):
        for backend in analysis.BACKENDS:
            header = dict(
                contrast=contrast,
                reference_family=reference[0],
                reference_task=reference[1],
                candidate_family=candidate[0],
                candidate_task=candidate[1],
                backend=backend,
            )
            left = {k: values[(*reference, k, backend)] for k in SEEDS}
            right = {k: values[(*candidate, k, backend)] for k in SEEDS}
            results = {seed: {m: analysis.paired(left[seed][m], right[seed][m]) for m in METRICS} for seed in SEEDS}
            decisions = {seed: analysis.decision(results[seed]) for seed in SEEDS}
            for metric in METRICS:
                sites = known[metric]
                expected = EXPECTED[metric]
                for seed in SEEDS:
                    before, after, result = left[seed][metric], right[seed][metric], results[seed][metric]
                    key = dict(**header, aggregation="seed", seed=seed, metric=metric)
                    pairs.append(
                        dict(**key, **pair_fields(result, expected, len(sites)), **decision_fields(decisions[seed]))
                    )
                    station_rows.extend(
                        site_rows(key, before, after, result, sites, dict.fromkeys(before, 1), dict.fromkeys(after, 1))
                    )
                before, counts_left = site_means({seed: left[seed][metric] for seed in SEEDS}, sites)
                after, counts_right = site_means({seed: right[seed][metric] for seed in SEEDS}, sites)
                averaged = analysis.paired(before, after)
                key = dict(**header, aggregation="three_seed_site_mean", seed=None, metric=metric)
                pairs.append(dict(**key, **pair_fields(averaged, expected, len(sites)), **decision_fields(None)))
                station_rows.extend(site_rows(key, before, after, averaged, sites, counts_left, counts_right))
                robust.append(
                    dict(
                        **header,
                        metric=metric,
                        **robust_fields({s: results[s][metric] for s in SEEDS}, decisions, averaged, expected),
                    )
                )
    return dict(repeat_pairs=pairs, repeat_robust=robust, repeat_sites=station_rows)
