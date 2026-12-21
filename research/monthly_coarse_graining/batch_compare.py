"""Paired additional-round and extended-window development statistics."""

from itertools import product
from math import isfinite
from numbers import Real

from . import seed_compare as repeat
from . import window_analysis as analysis
from .delivery_capture import verify

FAMILIES, TASKS, SEEDS = repeat.FAMILIES, repeat.TASKS, repeat.SEEDS
DEV_METRICS = ("A", "B", "D")
LONG_METRICS = ("T", "AGB", "BGB")
METRICS = DEV_METRICS + LONG_METRICS
EXPECTED = dict.fromkeys(DEV_METRICS, 7) | dict.fromkeys(LONG_METRICS, 8)
UNITS = dict.fromkeys((*DEV_METRICS, "T"), "dimensionless") | dict.fromkeys(("AGB", "BGB"), "Mg dry matter ha-1")


def model_grid():
    short = product(FAMILIES, TASKS, SEEDS, ("short", "more"), analysis.BACKENDS)
    extended = product(FAMILIES, ("expanded",), SEEDS, ("extended",), analysis.BACKENDS)
    return set(short) | set(extended)


def site_domain(values, metrics, registered):
    expected = EXPECTED[metrics[0]]
    observed = set().union(*(row[m] for row in values.values() for m in metrics))
    if registered is not None:
        registered = tuple(registered)
        verify(
            len(registered) == len(set(registered)) == expected and all(isinstance(s, str) and s for s in registered),
            "incorrect registered station cohort",
        )
        verify(observed <= set(registered), "changed reference station cohort")
        return sorted(registered)
    verify(len(observed) <= expected, "changed reference station cohort")
    return sorted(observed)


def model_values(models, development, main):
    """Require matched candidate identities, admitting missing site-level forecasts."""
    verify(set(models) == model_grid(), "incomplete or unexpected batch model grid")
    values = {}
    for key, info in models.items():
        verify(set(info) == set(METRICS), "batch metric grid")
        values[key] = {}
        for metric, stations in info.items():
            verify(
                isinstance(stations, dict)
                and len(stations) <= EXPECTED[metric]
                and all(
                    isinstance(s, str) and s and isinstance(v, Real) and isfinite(v) and v >= 0
                    for s, v in stations.items()
                ),
                "invalid station metric or denominator",
            )
            values[key][metric] = {s: float(stations[s]) for s in sorted(stations)}
    dev = site_domain(values, DEV_METRICS, development)
    long = site_domain(values, LONG_METRICS, main)
    return values, dict.fromkeys(DEV_METRICS, dev) | dict.fromkeys(LONG_METRICS, long)


def decisions(results):
    dev = analysis.decision(results)
    # Each component must have all seven sites even if another component is missing none.
    dev["checks"]["complete"] = all(results[k]["n"] == EXPECTED[k] for k in DEV_METRICS)
    dev["eligible"] = all(dev["checks"].values())
    combined = analysis.decision(results, results["T"])
    time_checks = {k: v for k, v in combined["checks"].items() if k.startswith("T_")}
    time = dict(checks=time_checks, eligible=all(time_checks.values()), unstable=results["T"]["unstable"])
    return dev, time


def decision_fields(dev, time):
    return dict(
        **repeat.decision_fields(dev),
        time_complete=None if time is None else time["checks"]["T_complete"],
        time_T_lower=None if time is None else time["checks"]["T_lower"],
        time_T_majority=None if time is None else time["checks"]["T_majority"],
        time_eligible=None if time is None else time["eligible"],
        time_unstable=None if time is None else time["unstable"],
        joint_eligible=None if dev is None else dev["eligible"] and time["eligible"],
        joint_unstable=None if dev is None else dev["unstable"] or time["unstable"],
    )


def robust_fields(results, by_seed, averaged, expected, experiment):
    dev = {s: by_seed[s][0] for s in SEEDS}
    time = {s: by_seed[s][1] for s in SEEDS}
    fields = repeat.robust_fields(results, dev, averaged, expected)
    complete = {
        "dev": {s: dev[s]["checks"]["complete"] for s in SEEDS},
        "time": {s: time[s]["checks"]["T_complete"] for s in SEEDS},
    }
    favorable = {
        "dev": {s: dev[s]["eligible"] for s in SEEDS},
        "time": {s: time[s]["eligible"] for s in SEEDS},
    }
    for states in (complete, favorable):
        states["joint"] = {s: states["dev"][s] and states["time"][s] for s in SEEDS}
    new = SEEDS if experiment == "A2" else SEEDS[1:]
    fields["new_seeds_expected"] = len(new)
    for gate in ("dev", "time", "joint"):
        passed, full = favorable[gate], complete[gate]
        for s in SEEDS:
            fields[f"{gate}_eligible_{s}"] = passed[s]
            fields[f"{gate}_complete_{s}"] = full[s]
        fields[f"{gate}_complete_seeds"] = sum(full.values())
        fields[f"{gate}_favorable_count"] = sum(passed.values())
        fields[f"{gate}_all_three_favorable"] = all(passed.values())
        fields[f"{gate}_prior17_eligible"] = passed[17] if experiment == "A5" else None
        fields[f"{gate}_new_complete_seeds"] = sum(full[s] for s in new)
        fields[f"{gate}_new_favorable_count"] = sum(passed[s] for s in new)
        fields[f"{gate}_all_new_favorable"] = all(passed[s] for s in new)
    return fields


def tables(models, *, development=None, main=None):
    """Pair each seed to its ten-round short baseline, then pair three-seed site means.

    Explicit development and main rosters retain even sites missing from all models.
    Values in both biomass metrics are absolute 2010 stock errors in Mg dry matter/ha.
    """
    values, known = model_values(models, development, main)
    pairs, sites, robust = [], [], []
    contrasts = (("A2", "more", TASKS), ("A5", "extended", ("expanded",)))
    for experiment, mode, tasks in contrasts:
        for family, task, backend in product(FAMILIES, tasks, analysis.BACKENDS):
            header = dict(
                experiment=experiment,
                contrast=f"{family}_{mode}_minus_short_{task}",
                family=family,
                task=task,
                reference_mode="short",
                candidate_mode=mode,
                backend=backend,
            )
            left = {s: values[family, task, s, "short", backend] for s in SEEDS}
            right = {s: values[family, task, s, mode, backend] for s in SEEDS}
            results = {s: {m: analysis.paired(left[s][m], right[s][m]) for m in METRICS} for s in SEEDS}
            by_seed = {s: decisions(results[s]) for s in SEEDS}
            for metric in METRICS:
                stations, expected = known[metric], EXPECTED[metric]
                base = dict(**header, metric=metric, unit=UNITS[metric])
                for s in SEEDS:
                    before, after, result = left[s][metric], right[s][metric], results[s][metric]
                    evidence = "prior" if experiment == "A5" and s == 17 else "new"
                    key = dict(**base, aggregation="seed", seed=s, evidence=evidence)
                    pairs.append(
                        dict(
                            **key, **repeat.pair_fields(result, expected, len(stations)), **decision_fields(*by_seed[s])
                        )
                    )
                    sites.extend(
                        repeat.site_rows(
                            key, before, after, result, stations, dict.fromkeys(before, 1), dict.fromkeys(after, 1)
                        )
                    )
                before, counts_left = repeat.site_means({s: left[s][metric] for s in SEEDS}, stations)
                after, counts_right = repeat.site_means({s: right[s][metric] for s in SEEDS}, stations)
                average = analysis.paired(before, after)
                key = dict(**base, aggregation="three_seed_site_mean", seed=None, evidence="all_three")
                pairs.append(
                    dict(**key, **repeat.pair_fields(average, expected, len(stations)), **decision_fields(None, None))
                )
                sites.extend(repeat.site_rows(key, before, after, average, stations, counts_left, counts_right))
                robust.append(
                    dict(
                        **base,
                        **robust_fields({s: results[s][metric] for s in SEEDS}, by_seed, average, expected, experiment),
                    )
                )
    return dict(pairs=pairs, sites=sites, robust=robust)
