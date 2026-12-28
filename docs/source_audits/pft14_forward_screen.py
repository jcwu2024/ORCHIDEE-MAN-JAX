"""Recompute the PFT14 growth and water-supply summaries from published differences.

Run with Python 3.11+ and no model installation. The input contains aggregates
and selected differences. Reproducing the trajectories requires the run archives.
"""

import json
import re
from collections import Counter
from itertools import product
from math import fsum, isfinite
from pathlib import Path

DATA = Path(__file__).with_suffix(".json")
SITE = re.compile(r"\d{3}\.0-\d{3}\.0")
METRICS = {"AGB", "BGB", "GPP", "NPP"}


def require(valid, name):
    if not valid:
        raise ValueError(f"Inconsistent {name}")


def table(data, columns, name, keys):
    labels = data[columns]
    require(len(labels) == len(set(labels)), columns)
    rows = [dict(zip(labels, row, strict=True)) for row in data[name]]
    require(len({tuple(r[key] for key in keys) for r in rows}) == len(rows), name)
    for r in rows:
        if "site" in r:
            require(SITE.fullmatch(r["site"]), name)
        require(all(isfinite(v) for v in r.values() if isinstance(v, float)), name)
    return rows


def annual(a):
    n = a["unresolved"]
    require(a["direct"] + a["outside"] == 669 and a["attributed"] + n == a["outside"], "site counts")
    require(sum(a["first"].values()) == n and set(a["failures"]) == METRICS, "annual counts")
    require(all(set(key.split(",")) <= METRICS for key in a["first"]), "first year")
    flux_only = sum(v for k, v in a["first"].items() if set(k.split(",")) <= {"GPP", "NPP"})
    return {
        "direct": a["direct"],
        "outside": a["outside"],
        "unresolved": n,
        "unresolved_values_outside": sum(a["failures"].values()),
        "unresolved_values": 50 * n * len(METRICS),
        "first_year_flux_only": flux_only,
    }


def growth(g, n):
    cells = g["open_site_years"]
    expected = set(product(["four_pass", "flux_miss_only", "stock_miss"], ["both_ends", "interval"]))
    require({(r["gates"], r["reference"]) for r in cells} == expected and len(cells) == len(expected), "grid")
    counts = Counter()
    for r in cells:
        for label in ("above", "within", "uncertain"):
            require(type(r[label]) is int and r[label] >= 0, label)
            counts[label] += r[label]
            counts[r["reference"]] += r[label]
            if r["gates"] != "stock_miss":
                counts["means_pass"] += r[label]
                counts["means_pass_" + label] += r[label]
    require(counts["both_ends"] + counts["interval"] == n * 49, "growth total")
    end = g["final_year"]
    require(sum(r["sites"] for r in end) == n, "last year")
    for flag in ("above", "opposite", "opposite_above"):
        counts["last_year_" + flag] = sum(r["sites"] for r in end if r[flag])
    examples = {}
    for r in table(g, "example_columns", "examples", ("site", "year", "pool")):
        require(1962 <= r["year"] <= 2010 and abs(r["mean_error_over_limit"]) <= 1, "annual example")
        gap = r["current_end_error"] - r["previous_end_error"]
        examples.setdefault(f"{r['site']} {r['year']}", {})[r["pool"]] = gap
    for pools in examples.values():
        require(set(pools) == {"AGB", "BGB"} and max(map(abs, pools.values())) > g["screen"], "growth example")
    observed = sum(r["above"] for r in cells if r["gates"] != "stock_miss" and r["reference"] == "both_ends")
    require(len(examples) == observed, "example count")
    rates = {}
    pairs = table(g, "measured_columns", "measured_windows", ("site", "years"))
    require([r["years"] for r in g["windows_ending_2010"]] == [1, 5, 15], "growth windows")
    for r in g["windows_ending_2010"]:
        years = r["years"]
        require(sum(r[k] for k in ("above", "within", "uncertain")) == n, "window counts")
        if years == 1:
            require(r["measured"] == n and r["above"] == counts["last_year_above"], "one-year check")
            rates[years] = r
            continue
        measured = [p for p in pairs if p["years"] == years]
        require(len(measured) == r["measured"], "measured intervals")
        direct_above = sum(max(abs(p["AGB_net_gap"]), abs(p["BGB_net_gap"])) > years * g["screen"] for p in measured)
        require(direct_above <= r["above"], "annualized difference")
        rates[years] = {**r, "measured_above": direct_above}
    return {
        "site_years": dict(counts),
        "net_growth_differences": examples,
        "direct_2010": g["direct_final_year"],
        "annualized_to_2010": rates,
    }


def paired(m):
    result = {}
    for r in table(m, "columns", "pairs", ("flag",)):
        total = sum(r[k] for k in ("outside_only", "direct_only", "both", "neither"))
        require(0 < total <= 37 and 0 <= r["known_flagged"] <= r["known_n"] <= 3, "matched groups")
        result[r["flag"]] = {
            "pairs": total,
            "unresolved": r["outside_only"] + r["both"],
            "direct": r["direct_only"] + r["both"],
            "attributed": r["known_flagged"],
        }
    return result


def daily(d):
    years = table(d, "year_columns", "site_years", ("site",))
    events = table(d, "event_columns", "events", ("site", "day"))
    require(len(years) == 7, "year count")
    coverage = {}
    detail = {}
    for r in years:
        require(1961 <= r["year"] <= 2010 and 1 <= r["selected_blocks"] <= 52, "window")
        require(all(1 <= r[k] <= 365 for k in ("early_day", "peak_day")), "day")
        require(0 <= r["abs_selected"] <= r["abs_all"] and r["abs_all"] > 0, "absolute difference")
        coverage[r["site"]] = r["abs_selected"] / r["abs_all"]
        if r["half_hours"] is not None:
            require(r["half_hours"] == 364 * 48, "observed clock")
            require(r["positive_split"] <= r["supply_split"] <= r["C3_checks"], "supply counts")
            detail[r["site"]] = r["days_split"]
    require(len(detail) == 6 and {r["site"] for r in years if r["site"] not in detail} == {"231.0-115.0"}, "scope")
    require(Counter(r["site"] for r in events) == Counter(detail), "event counts")
    remaining = []
    for r in events:
        require(2 <= r["day"] <= 365 and 0 < r["positive_split"] <= r["supply_split"] <= 48, "event")
        require(0 <= r["max_control_ratio"] <= 1 and {r["reserve_before"], r["reserve_after"]} == {0, 1}, "control")
        change = fsum(r[k] for k in ("gpp_change", "minus_mr_change", "minus_gr_change"))
        remaining.append(abs(r["npp_gap"] - change))
    before = fsum(abs(r["npp_gap"]) for r in events)
    budgets = table(d, "budget_columns", "budgets", ("site",))
    require({r["site"] for r in budgets} == set(detail), "budget coverage")
    residuals = {}
    for r in budgets:
        site = r["site"]
        record = next(row for row in years if row["site"] == site)
        require(0 <= r["selected_splits"] <= record["positive_split"], "selected events")
        gap, shift = r["original_gap_in_limits"], r["fixed_change_in_limits"]
        require(abs(gap) > 1, "annual NPP difference")
        if detail[site]:
            residuals[site] = gap - shift
        else:
            require(shift == 0, "absent event")
    totals = {
        k: sum(r[k] for r in years if r[k] is not None)
        for k in (
            "selected_blocks",
            "early_hit",
            "peak_hit",
            "days_split",
            "days_split_selected",
            "half_hours",
            "supply_split",
            "positive_split",
            "C3_checks",
            "C3_outside",
        )
    }
    return {
        "counts": totals,
        "available_blocks": len(years) * 52,
        "coverage_by_site": coverage,
        "pooled_coverage": fsum(r["abs_selected"] for r in years) / fsum(r["abs_all"] for r in years),
        "mean_site_coverage": fsum(coverage.values()) / len(years),
        "days_replayed": len(events),
        "event_steps": sum(r["supply_split"] for r in events),
        "event_positive_splits": sum(r["positive_split"] for r in events),
        "selected_half_hour_splits": sum(r["selected_splits"] for r in budgets),
        "fixed_day_budget_in_limits": residuals,
        "remaining_within_scale": sum(abs(x) <= 1 for x in residuals.values()),
        "remaining_opposite": sum(
            residuals[r["site"]] * r["original_gap_in_limits"] < 0 for r in budgets if detail[r["site"]]
        ),
        "abs_npp_gap": before,
        "abs_residual": fsum(remaining),
        "reduction": 1 - fsum(remaining) / before,
    }


def summarize(data):
    require(data["revision"] == "6a006d79808fc4a14f967239fd4938bc7e5ecbfe" and data["years"] == [1961, 2010], "cohort")
    counts = annual(data["annual"])
    return {
        "annual": counts,
        "growth": growth(data["growth"], counts["unresolved"]),
        "pairs": paired(data["matched"]),
        "daily": daily(data["daily"]),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(DATA.read_text(encoding="utf-8"))), indent=2, allow_nan=False))
