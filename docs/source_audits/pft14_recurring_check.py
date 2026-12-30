"""Check two matched C108 water events and all eight repeat-policy comparisons.

Python 3.11+. No JAX installation, simulation inputs or network required.
The stored operator responses and state reads are measurements. This checker
recomputes the two arithmetic paths and the downstream support decisions.
"""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ("AGB", "BGB", "GPP", "NPP")
YEARS = range(1961, 2011)
POSITIVE = "315.0-057.0"
EVENTS = {POSITIVE: 526510, "303.0-071.0": 789170}
HASHES = {
    "pft14_recurring_water.json": "35a2b8a52349dbc41cb7f2d4cba638906e82197afb0d6c8d0000edfd2a5aed84",
    "pft14_recurring_water.csv": "4e8c14900ce4ae4d9f720d90742c6b1e9fa7af265ee09e9754f05bf20acd7eb1",
    "pft14_site_dispositions.csv": "f1d2424cc68aa87d9e85836b91ccd97a1f998bac003c5a744ced5ecc0a74c0dd",
}


def require(ok, what):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {what}")


def load(name):
    text = (HERE / name).read_text(encoding="utf-8")
    require(hashlib.sha256(text.encode()).hexdigest() == HASHES[name], name)
    if name.endswith(".json"):
        return json.loads(text)
    return list(csv.DictReader(io.StringIO(text)))


def rn(q):
    """Round a rational number to binary64 with integer division and ties to even."""
    if not q:
        return 0.0
    n, d = abs(q.numerator), q.denominator
    e = n.bit_length() - d.bit_length()
    if n << max(0, -e) < d << max(0, e):
        e -= 1
    e = max(e - 52, -1074)
    base = d << max(0, e)
    m, rem = divmod(n << max(0, -e), base)
    if 2 * rem > base or (2 * rem == base and m % 2):
        m += 1
    value = math.ldexp(m if q > 0 else -m, e)
    require(abs(Q(value) - q) * 2 <= Q(math.ulp(value)), "rounding distance")
    return value


def redistribute(v, dz, mode):
    """Mineral tile 4, hydrol.f90 7666–7755. Volumes are twice the half-cell widths."""
    require(mode in ("C", "S") and len(v["mc"]) == len(dz) == 11, "profile")
    require(v["mask"] == v["njsc"] == 1 and v["mcr"] == 0.045, "tile")
    m = Q(v["mcr"])
    cells = v["mc"].copy()
    width = [rn(Q(a) + Q(b)) for a, b in zip(dz, [*dz[1:], 0.0], strict=True)]

    def remove(level, shortage, numerator, denominator):
        if mode == "C":
            # Rounded static weight. The following multiply and subtract share a rounding.
            weight = rn(Q(numerator) / Q(denominator))
            transfer = Q(shortage) * Q(weight)
        else:
            product = rn(Q(shortage) * Q(numerator))
            transfer = Q(rn(Q(product) / Q(denominator)))
        return rn(Q(level) - transfer)

    for stride, donors in ((1, range(10)), (-1, range(10, 0, -1))):
        for i in donors:
            j = i + stride
            deficit = max(rn(m - Q(cells[i])), 0.0)
            cells[i] = rn(Q(cells[i]) + Q(deficit))
            cells[j] = remove(cells[j], deficit, width[i], width[j])
    top = max(rn(m - Q(cells[0])), 0.0)
    cells[0] = rn(Q(cells[0]) + Q(top))
    cells = [remove(x, top, dz[1], 4000.0) for x in cells]
    return cells + [float(top > v["eps"]), top]


def support(v, dz, response, *, observed):
    """Evaluate layer integration and the old-root mask at the two unfrozen steps."""
    require(v["froz"] == [0.0] * 11 and v["eps"] == 1e-8, "unfrozen profile")
    require(v["pc"] == 0.8 and v["veg"] == 1.0 and response[11] == v["dry"] == 0, "wet tile")
    require(len(v["old"]) == 11 and v["old"][2] > 0, "eligible third layer")
    require(all(f > w for f, w in zip(v["smf_tmp"], v["smw_tmp"], strict=True)), "layer capacity")
    require(all(f > w for f, w in zip(v["smf"], v["smw"], strict=True)), "capacity")
    positive = []
    for i in range(11):
        layer = 0.0
        for j in (i - 1, i + 1):
            if 0 <= j < 11:
                layer += dz[max(i, j)] * (3.0 * response[i] + response[j]) / 8.0
        if observed and i == 2:
            require(layer == v["sm"][i], "measured layer 3 water")
            margin = Q(layer) - Q(v["smw_tmp"][i])
            require(margin in (0, Q(math.ulp(layer))), "layer 3 wilting margin")
        positive.append(i != 0 and v["old"][i] > 0 and layer > v["smw_tmp"][i])
    if not any(positive):
        return [x > 0 for x in v["old"]]
    return positive


def check_examples(data):
    dz = data["dz_mm"]
    pairs = {}
    for ex in data["examples"]:
        site, side, v = ex["site"], ex["held"], ex["input"]
        clock = EVENTS[site]
        require(side in ("F", "J") and (site, side) not in pairs, "pair")
        require(v["tick"] == ex["k"] == clock == ex["read_next"]["k"] - 1, "clock")
        written = ex["written"]
        for name in ("mc", "liquid", "root", "hum"):
            require(written[name] == ex["read_next"][name], f"next read of {name}")
        for mode in ("C", "S"):
            y = redistribute(v, dz, mode)
            require(y == ex[mode], f"{site} {side} {mode} water profile")
            observed = mode == {"F": "S", "J": "C"}[side]
            active = support(v, dz, y, observed=observed)
            require(active == [a > 0 for a in ex["root_" + mode]], "component root support")
            require((ex["hum_" + mode] > v["eps"]) == (written["hum"] > v["eps"]), "supply gate")
            pairs.setdefault((site, side), {})[mode] = active[2]
            if observed:
                require(y[:11] == written["mc"] == written["liquid"], "observed soil water")
                require(ex["root_" + mode] == written["root"], "observed root weights")
                require(ex["hum_" + mode] == written["hum"], "observed supply")
    expected = {
        (POSITIVE, "F"): {"C": False, "S": False},
        (POSITIVE, "J"): {"C": True, "S": False},
        ("303.0-071.0", "F"): {"C": True, "S": True},
        ("303.0-071.0", "J"): {"C": False, "S": False},
    }
    require(pairs == expected, "local versus inherited sensitivity")
    return pairs


def check_windows(sites):
    """Reconcile the two decompositions. Each partitions the same set of node differences."""
    changes = Counter()
    for site, w in sites.items():
        n = w["n"]
        require(n in (336, 1008) and w["common_fields"] in (15, 18), "sample window")
        require(w["F"]["different"] == w["J"]["different"], "paired nodes")
        for side in ("F", "J"):
            p = w[side]
            require(p["different"] == p["local_only"] + p["inherited_only"] + p["both"], "decomposition")
            require(p["n_changed_nodes"] == p["local_only"] + p["both"] + p["cancel"], "arithmetic effect")
            require(p["changed_dry"] == p["supply_gate"] == 0, "supply gate")
            require(p["immediate_support"] == int(site == POSITIVE and side == "J"), "layer change")
            if site != POSITIVE:
                changes[side] += p["step_with_changed_nodes"]
        if site != POSITIVE:
            changes.update(
                steps=n, different=w["J"]["different"], inherited=w["J"]["inherited_only"], both=w["J"]["both"]
            )
    require(dict(changes) == dict(F=84, J=97, steps=3024, different=29784, inherited=29336, both=448), "paired windows")
    return dict(changes)


def series(errors, scale):
    """The limit gives |reference| for each year, including years with a negative NPP."""
    bias = math.fsum(errors) / math.fsum(scale)
    nrmse = math.sqrt(math.fsum(x * x for x in errors) / math.fsum(x * x for x in scale))
    return int(abs(bias) <= 1e-3 and nrmse <= 1e-3), nrmse


def verify_annual(data, annual, prior):
    groups = defaultdict(dict)
    for r in annual:
        key = int(r["year"]), r["metric"]
        site = r["site"]
        require(key not in groups[site], "duplicate year or metric")
        a, b, limit = (float(r[k]) for k in ("C108_minus_F", "trial_minus_F", "limit"))
        require(all(map(math.isfinite, (a, b, limit))) and limit >= 1e-5, key)
        groups[site][key] = a, b, limit
    sites = data["sites"]
    require(groups.keys() == sites.keys() and len(groups) == 8, "eight sites")
    anchors = {r["site"]: r for r in prior if r["site"] in sites}
    total = Counter()
    for s, rows in groups.items():
        require(set(rows) == {(y, m) for y in YEARS for m in FIELDS}, "coverage")
        all_flags = []
        for column in (0, 1):
            all_flags.append({t for t, r in rows.items() if abs(r[column]) > r[2]})
        old, trial = all_flags
        r = sites[s]
        original = anchors[s]["C108_flags"]
        digits = "y" + "".join(
            format(sum(1 << i for i, field in enumerate(FIELDS) if (year, field) in old), "x") for year in YEARS
        )
        require(digits == original, f"{s} C108")
        first = ""
        if trial:
            start = min(y for y, m in trial)
            first = str(start) + " " + "/".join(m for m in FIELDS if (start, m) in trial)
        require(first == r["first"], "first policy discrepancy")
        counts = Counter(
            restored=len(old - trial), persistent=len(old & trial), new=len(trial - old), kept=200 - len(old | trial)
        )
        for i, name in enumerate(("old_series", "trial_series")):
            results = []
            for m in FIELDS:
                values = [rows[y, m][i] for y in YEARS]
                scale = [(rows[y, m][2] - 1e-5) * 1000.0 for y in YEARS]
                results.append(series(values, scale))
            counts[name] = sum(v for v, _ in results)
            if i:
                require(
                    math.isclose(max(v for _, v in results), r["series_max_nrmse"], rel_tol=2e-14, abs_tol=1e-18),
                    "nRMSE",
                )
        require(all(r[k] == v for k, v in counts.items()), f"{s} counts")
        if s == POSITIVE:
            require(len(old) == 79 and not trial and r["trial_series"] == 4, "known case")
        else:
            require(trial and anchors[s]["first_trial_out"][:4] > anchors[s]["first_year"], "cohort")
            total.update(counts)
    require(
        dict(total) == dict(restored=29, persistent=572, new=164, kept=635, old_series=6, trial_series=4),
        "seven-site totals",
    )
    return dict(total)


def main():
    data = load("pft14_recurring_water.json")
    pairs = check_examples(data)
    print("Paired windows excluding the control:", check_windows(data["sites"]))
    counts = verify_annual(data, load("pft14_recurring_water.csv"), load("pft14_site_dispositions.csv"))
    print("Layer 3 support by site, input and arithmetic:", pairs)
    print("Seven sites, 1961–2010:", counts)
    print("Known 315 comparison passed separately. No new whole-site explanation.")


if __name__ == "__main__":
    main()
