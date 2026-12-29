"""Recompute the PFT14 rounding test and the annual and long-series decisions at 315.0-057.0.

Uses scalar binary64, exact rational arithmetic for the one-rounding alternative,
and the published contrasts. The check runs offline without executing the model.
"""

import csv
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from math import fsum, isclose, isfinite, sqrt, ulp
from pathlib import Path

HERE = Path(__file__).resolve().parent
YEARS = range(1961, 2011)
FIELDS = ("AGB", "BGB", "GPP", "NPP")


def require(test, description):
    if not test:
        raise ValueError(description)


def rounded_once(q, amount, scale):
    return float(Fraction(q) - Fraction(amount) * Fraction(scale))


def water_deficit(profile, geom):
    """Identify which of the two intermediate results causes an upward rounding tie."""
    m = geom["residual"]
    dz = geom["dz_mm"]
    scale = (dz[0] + dz[1]) / (dz[1] + dz[2])
    amount = m - profile[0]
    separate = profile[1] - amount * scale
    combined = rounded_once(profile[1], amount, scale)
    require(combined - separate == ulp(combined), "node 2 transfer")
    require(separate + (m - separate) == m, "separate operations")
    deficit = m - combined
    distance = Fraction(deficit) - (Fraction(m) - Fraction(combined))
    require(distance == Fraction(ulp(deficit)) / 2, "upward rounding of the deficit")
    require(combined + deficit == m + ulp(m), "residual water excess")
    return {"separate": separate, "combined": combined, "deficit_error_in_ulps": float(distance / ulp(deficit))}


def redistribute(profile, geom, order):
    """hydrol.f90 7666–7755. Each subtraction here rounds in binary64."""
    m = geom["residual"]
    z = profile.copy()
    dz = [*geom["dz_mm"], 0.0]
    for step, cells in ((1, range(10)), (-1, range(10, 0, -1))):
        for i in cells:
            j = i + step
            num, den = dz[i] + dz[i + 1], dz[j] + dz[j + 1]
            d = max(m - z[i], 0.0)
            z[i] += d
            if order == "source" or min(i, j) == 9:
                z[j] -= d * num / den
            elif order == "one" and i == 0:
                z[j] = rounded_once(z[j], d, num / den)
            else:
                z[j] -= d * (num / den)
    excess = max(m - z[0], 0.0)
    z[0] += excess
    return [v - excess * dz[1] / 4000 for v in z]


def profile_weights(z, geom, support):
    """PFT14, no ice, nonzero denominator. Layer indices in the records start at one."""
    dz = geom["dz_mm"]
    w = [0.0] * 11
    for i in range(1, 11):
        w[i] += dz[i] * (3 * z[i] + z[i - 1]) / 8
        w[i - 1] += dz[i] * (3 * z[i - 1] + z[i]) / 8
    tmp = [0.0] * 11
    total = 0.0
    for i, x in enumerate(w):
        if i + 1 not in support or i == 0:
            continue
        lower = geom["wilting"][i]
        span = geom["field_capacity"][i] - lower
        # The two measured capacity spans in this branch coincide. Preserve operation order.
        ratio = (x - lower) / (geom["pcent"] * span) * span / span
        tmp[i] = min(1.0, max(0.0, ratio))
        total += tmp[i]
    require(total > 0, "unexpected zero weight")
    return w[2] - geom["wilting"][2], [v / total for v in tmp]


def event(record):
    require(record["site"] == "315.0-057.0" and record["year"] == 1991, "site or year")
    require(record["revision"] == "6a006d79808fc4a14f967239fd4938bc7e5ecbfe", "baseline")
    require(record["physics"] == "551ac6878b271fa4df1863bf7274e0a889b303d1", "package tree")
    writer = (1991 - 1961) * 17520 + 18 * 48 + 46
    require(writer == record["writer"] == 526510 and writer + 1 == record["reader"], "clock")
    require(record["recovered_clocks"] == [(year - 1960) * 17520 for year in YEARS if year >= 1991], "handoffs")
    geom = record["geometry"]
    f, j = (record["observed"][name] for name in ("F", "J"))
    for v in (f["pre"], f["post"], j["pre"], j["post"], geom["dz_mm"], geom["wilting"], geom["field_capacity"]):
        require(len(v) == 11 and all(map(isfinite, v)), "profile length or value")
    rounding = water_deficit(j["pre"], geom)
    require(f["pre"] != j["pre"], "distinct observed states")
    require(redistribute(f["pre"], geom, "source") == f["post"], "native record")
    require(redistribute(f["pre"], geom, "one") == f["post"], "native input control")
    once = redistribute(j["pre"], geom, "one")
    twice = redistribute(j["pre"], geom, "two")
    require(once == j["post"] and twice == redistribute(j["pre"], geom, "source"), "same-input water")
    require([i + 1 for i in range(11) if once[i] != twice[i]] == [2], "water change outside node 2")
    require(once[1] - twice[1] == ulp(geom["residual"]) and twice[1] == geom["residual"], "spacing")
    wet, natural = profile_weights(once, geom, record["old_support"])
    edge, test = profile_weights(twice, geom, record["old_support"])
    ref_edge, native = profile_weights(f["post"], geom, record["old_support"])
    require(ref_edge == native[2] == 0 and test != native, "independent local reconstruction")
    require(wet == ulp(geom["wilting"][2]) and edge == 0, "layer 3")
    require(natural[2] > 0 and test[2] == 0 and max(abs(x - y) for x, y in zip(test, natural)) < 7e-16, "root change")
    z, w = (record["arms"][name] for name in ("z", "w"))
    require(z["old_key"] != w["old_key"], "retain original program mismatch")
    require(z["matched_key"] == w["matched_key"] and z["matched_ir"] == w["matched_ir"], "same-entry test")
    for arm in (z, w):
        require(arm["end_signature"] == arm["original_signature"] and arm["day_values"] == 8760, "1991 control")
        require(arm["received"] == natural, "old weights")
    require(z["written"] == natural and w["written"] == test, "intervention")
    require(z["end_signature"] != w["end_signature"], "distinct 1991 endpoints")
    steps = record["first_steps"]
    require([x["k"] for x in steps] == list(range(writer - 1, writer + 5)), "six-step coverage")
    for a, b in zip(steps, steps[1:]):
        for model in ("J", "F"):
            require(a[f"{model}_write"] == b[f"{model}_h"], "supply handoff")
    first = {}
    for var, eps in [("write", 1e-8), ("gpp", 1e-8), ("trans", 1e-6)]:
        first[var] = next(r["k"] for r in steps if abs(r[f"F_{var}"] - r[f"J_{var}"]) > eps)
    require(list(first.values()) == [writer + 1, writer + 2, writer + 3], "response order")
    return {
        "rounding": rounding,
        "node_2_difference": once[1] - twice[1],
        "layer_3_mm": wet,
        "root_3": natural[2],
        "response_clocks": first,
    }


def annual(rows, norms):
    data = {}
    counts = Counter()
    for row in rows:
        key = int(row["year"]), row["metric"]
        require(key not in data, f"duplicate {key}")
        old, new, limit = (float(row[f]) for f in ("C108_minus_F", "trial_minus_F", "limit"))
        require(all(map(isfinite, (old, new, limit))) and limit >= 1e-5, key)
        require(old == new or key[0] >= 1991, "prefix changed")
        data[key] = old, new, limit
        if abs(old) <= limit:
            counts["kept" if abs(new) <= limit else "new"] += 1
        else:
            counts["recovered" if abs(new) <= limit else "persistent"] += 1
    require(set(data) == set(product(YEARS, FIELDS)), "annual coverage")
    by_field = {}
    for field in FIELDS:
        values = [data[y, field] for y in YEARS]
        norm = norms[field]
        refs = [(v[2] - 1e-5) / 0.001 for v in values]
        require(isclose(fsum(refs), norm["abs_sum"], rel_tol=1e-13), "absolute reference sum")
        require(isclose(fsum(r * r for r in refs), norm["squares"], rel_tol=1e-13), "squared reference sum")
        by_field[field] = {}
        for i, arm in enumerate(("C108", "trial")):
            errors = [v[i] for v in values]
            bias = fsum(errors) / norm["abs_sum"]
            nrmse = sqrt(fsum(x * x for x in errors) / norm["squares"])
            by_field[field][arm] = dict(
                outside=sum(abs(v[i]) > v[2] for v in values),
                maximum=max(map(abs, errors)),
                bias=bias,
                nrmse=nrmse,
                series_pass=max(abs(bias), nrmse) <= 0.001,
            )
    require(counts == {"recovered": 79, "kept": 121}, "annual verdict")
    require(all(q["trial"]["series_pass"] and not q["C108"]["series_pass"] for q in by_field.values()), "sequences")
    return {"counts": counts, "series": by_field}


def main():
    record = json.loads((HERE / "pft14_315_event.json").read_text(encoding="utf-8"))
    result = event(record)
    with (HERE / "pft14_315_deltas.csv").open(encoding="utf-8", newline="") as stream:
        result.update(annual(csv.DictReader(stream), record["reference_norms"]))
    counts = record["annual_diagnostic_passes"]
    require(all(len(v) == 50 and all(0 <= n <= 28 for n in v) for v in counts.values()), "diagnostic counts")
    result["diagnostic_totals"] = {k: sum(v) for k, v in counts.items()}
    require(result["diagnostic_totals"] == {"original": 891, "trial": 1400}, "diagnostics")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
