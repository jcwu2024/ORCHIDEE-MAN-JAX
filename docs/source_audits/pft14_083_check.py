"""Recalculate the annual, sequence and growth checks for 083.0-105.0.

Python 3.11+, standard library. C denotes the historical run, L the linked
control and R the single root adjustment. All differences are JAX minus
Fortran. The daily contrasts use the native 1991 process log. Published
annual reference means have lower precision than that log.
"""

import csv
import json
from collections import Counter
from itertools import product
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

ROOT = Path(__file__).parent
YEARS = range(1961, 2011)
POOLS = ("AGB", "BGB")
FIELDS = (*POOLS, "GPP", "NPP")
ARMS = "CLR"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load_csv(name):
    with (ROOT / f"pft14_083_{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def annual(rows, norms):
    data = {}
    for row in rows:
        key = int(row["year"]), row["metric"]
        require(key not in data, f"duplicate {key}")
        values = {}
        for arm in ARMS:
            val = float(row[arm + "_delta"])
            ratio = float(row[arm + "_ratio"])
            end = row[arm + "_end_delta"]
            require(isfinite(val) and isfinite(ratio), key)
            require(ratio * val > 0 or ratio == val == 0, key)
            require(bool(end) == (key[1] in POOLS), key)
            if end:
                require(isfinite(float(end)), key)
            values[arm] = val, ratio, float(end) if end else None
        if key[0] < 1975:
            require(len(set(values.values())) == 1, "different prefixes")
        # Annual allowances must be common to all arms.
        limits = [v / q for v, q, _ in values.values() if q]
        if limits:
            require(min(limits) >= 1e-5 and isclose(min(limits), max(limits), rel_tol=1e-10), key)
        data[key] = values
    require(set(data) == set(product(YEARS, FIELDS)), "annual coverage")
    result = {}
    for arm in ARMS:
        stats = Counter()
        series = {}
        new = []
        for (year, field), contrasts in data.items():
            original = abs(contrasts["C"][1]) <= 1
            passed = abs(contrasts[arm][1]) <= 1
            status = ("kept" if passed else "new") if original else ("recovered" if passed else "persistent")
            stats[status] += 1
            if status == "new":
                new.append((year, field))
        for field in FIELDS:
            errors = [data[y, field][arm][0] for y in YEARS]
            n = norms[field]
            bias = fsum(errors) / n["abs_sum"]
            nrmse = sqrt(fsum(x * x for x in errors) / n["square_sum"])
            require(isfinite(bias) and isfinite(nrmse), field)
            series[field] = dict(bias=bias, nrmse=nrmse, passed=max(abs(bias), nrmse) <= 0.001)
        result[arm] = dict(annual=dict(stats), new=new, series=series)
    return data, result


def growth(data, base):
    result = {}
    for field in POOLS:

        def gap(y, start, arm, metric=field):
            return data[y, metric][arm][2] - data[start, metric][arm][2]

        improved = [y for y in range(1975, 1991) if abs(gap(y, y - 1, "R")) < abs(gap(y, y - 1, "L"))]
        windows = {}
        for start, stop in [(1990, 1991), (1995, 2010), (2005, 2010), (2009, 2010)]:
            ref = base[field][str(start) if stop == 2010 else "1990-1991"]
            values = {arm: ref + gap(stop, start, arm) for arm in ARMS}
            windows[f"{start}-{stop}"] = dict(Fortran=ref, **values)
        result[field] = dict(improved=len(improved), growth=windows)
    return result


def windows(rows, data):
    result = {}
    require({r["arm"] for r in rows} == set("LR"), "window arms")
    for arm in "LR":
        chunk = [r for r in rows if r["arm"] == arm]
        last = 0
        for r in chunk:
            start, stop = int(r["day0"]), int(r["day1"])
            require(start == last + 1 and stop >= start, "calendar gap")
            counts = [int(r[q + "_positive_only"]) for q in "FJ"]
            require(min(counts) >= 0 and sum(counts) <= stop - last, "invalid day counts")
            last = stop
            delta = float(r["GPP_gap"]) - float(r["MAINT_RESP_gap"]) - float(r["GROWTH_RESP_gap"])
            require(abs(delta - float(r["NPP_gap"])) < 1e-10, "carbon balance")
        require(last == 365, "incomplete year")
        (pulse,) = (r for r in chunk if (int(r["day0"]), int(r["day1"])) == (114, 115))
        for f in ("GPP", "NPP"):
            mean = fsum(float(r[f + "_gap"]) for r in chunk) / 365
            require(abs(mean - data[1991, f][arm][0]) < 1e-7, "annual mean vs diagnostic")
        total = fsum(float(r["NPP_gap"]) for r in chunk)
        result[arm] = dict(
            different_days=sum(int(r[q + "_positive_only"]) for q in "FJ" for r in chunk),
            npp=total,
            days_114_115=float(pulse["NPP_gap"]),
            fixed_input_effect=float(pulse["NPP_fixed_F_given_J_GPP"]),
            signed_share=float(pulse["NPP_gap"]) / total,
        )
    return result


def check():
    meta = json.loads((ROOT / "pft14_083_summary.json").read_text(encoding="utf-8"))
    data, comparison = annual(load_csv("annual"), meta["annual_reference"])
    changes = growth(data, meta["native_growth"])
    events = windows(load_csv("windows"), data)
    require(comparison["C"]["annual"] == comparison["L"]["annual"] == {"kept": 81, "persistent": 119}, "control")
    require(comparison["R"]["annual"] == {"kept": 80, "persistent": 72, "recovered": 47, "new": 1}, "adjustment")
    require(comparison["R"]["new"] == [(1992, "GPP")], "new exception")
    for arm in ARMS:
        require(not any(v["passed"] for v in comparison[arm]["series"].values()), "sequence")
        growth_gap = fsum(
            changes[q]["growth"]["2009-2010"][arm] - changes[q]["growth"]["2009-2010"]["Fortran"] for q in POOLS
        )
        npp = 365 * 0.02 * data[2010, "NPP"][arm][0]
        require(abs(growth_gap - npp - meta["net_2010"][arm]["unassigned"]) < 1e-10, "growth residual")
    return dict(annual_and_sequences=comparison, stocks=changes, windows_1991=events)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
