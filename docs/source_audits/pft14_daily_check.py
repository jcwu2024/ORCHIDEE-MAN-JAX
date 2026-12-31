"""Check PFT14 annual comparisons, carbon budgets and matched canopy days.

Run as a script with Python 3.11+. Uses the public tables and standard library.
Annual series are scored only when all 50 years of the trial are present.
"""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from pft14_recurring_check import FIELDS, load, require, series

HERE = Path(__file__).resolve().parent
HASHES = {
    "pft14_clock_grid.csv": "fc85ebd20e1843d373d2528692620d376691a389ff7ab4da248f1fcb20cbba87",
    "pft14_daily_branches.csv": "ba00407e168731fca18a40263a5cc43f1c13004d262ec6184a7c19276171a64e",
    "pft14_daily_branches.json": "adf0710c95eeb2c6c13f4c32e57cf372095891aa6a94ec7bb0e8ccd73c91d0a4",
    "pft14_canopy_pairs.csv": "1af3087c007df35ae2334e4323546f46609f397867979ef42c2fdb37c0f5a24e",
    "pft14_equal_supply.csv": "955ff21ef6aac997160076f7bc46e580344ebd8f8ccc91225100bda0c86bc92f",
}
# Final year, removed, persistent, new, original and trial complete series passing.
TRIALS = {
    "287.0-099.0": (2010, 82, 3, 0, 0, 4),
    "139.0-087.0": (2010, 62, 18, 0, 0, 3),
    "225.0-069.0": (2006, 1, 7, 4, None, None),
    "243.0-115.0": (2006, 123, 20, 4, None, None),
}


def read(name):
    text = (HERE / name).read_text(encoding="utf-8")
    require(hashlib.sha256(text.encode()).hexdigest() == HASHES[name], name)
    return json.loads(text) if name.endswith(".json") else list(csv.DictReader(io.StringIO(text)))


def close(x, y, what):
    require(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), what)


def annual(rows, sites):
    paired = defaultdict(dict)
    for r in rows:
        year, metric, site = int(r["year"]), r["metric"], r["site"]
        require(site in TRIALS and (year, metric) not in paired[site], "unknown site or duplicate")
        values = tuple(float(r[n]) for n in ("C108_minus_F", "trial_minus_F", "limit"))
        require(all(map(math.isfinite, values)) and values[2] >= 1e-5, "annual error or limit")
        paired[site][year, metric] = values
    require(paired.keys() == TRIALS.keys(), "annual sites")
    for site, obs in paired.items():
        end, *expected = TRIALS[site]
        years = range(1961, end + 1)
        require(set(obs) == {(y, m) for y in years for m in FIELDS}, "year and field coverage")
        old, new = ({key for key, v in obs.items() if abs(v[col]) > v[2]} for col in (0, 1))
        mask = sites[site]["C108_flags"]
        require(
            old == {(y, m) for y in years for j, m in enumerate(FIELDS) if int(mask[y - 1960], 16) & (1 << j)},
            "archived classification",
        )
        score = [len(old - new), len(old & new), len(new - old)]
        if end == 2010:
            require(all(metric in ("GPP", "NPP") for _, metric in new), "solar biomass residual")
            for col in (0, 1):
                passed = 0
                for m in FIELDS:
                    scale = [(obs[y, m][2] - 1e-5) * 1000 for y in years]
                    passed += series([obs[y, m][col] for y in years], scale)[0]
                score.append(passed)
        else:
            score.extend([None, None])
        require(score == expected, f"{site} counts")
    return paired


def npp(example, gpp):
    """Daily npp_calc with dt = 1, PFT present, no land-use change or cycle reset."""
    pool = list(example["pool"])
    part, allocation = example["maint"], example["alloc"]
    require(len(pool) == len(part) == len(allocation) == 12, "PFT14 pools")
    # Preserve the source accumulation order even where Python sum uses compensation.
    due = 0.0
    for m in part:
        due += m
    if gpp > 0:
        tax = min(due, 0.8 * gpp)
        available = gpp - tax
        if due > tax:
            for j in (0, 1, 2, 5, 6, 7, 8, 9):
                pool[j] -= (due - tax) * part[j] / due
    else:
        available = 0.0
        pool[7] = pool[7] + gpp - due
    leaf = pool[0] - example["pool"][0]
    growth = 0.0
    for p, fraction in zip(pool, allocation, strict=True):
        addition = fraction * available
        if addition > 0:
            growth += 0.28 * addition
            addition *= 0.72
        balance = p + addition
        if balance < 0:
            due -= 1e-8 - balance
    return [gpp - growth - due, due, growth], leaf


def examples(rows, paired):
    clocks = {("287.0-099.0", 1990): (93, 2), ("287.0-099.0", 1991): (102, 1), ("139.0-087.0", 1986): (297, 1)}
    for e in rows:
        key = e["site"], e["year"]
        require(clocks.pop(key, None) == (e["day"], e["positive_steps"]), "event")
        require(e["k"] == ((e["year"] - 1961) * 365 + e["day"]) * 48, "day-end clock")
        f, t = (e[p + "_daily_GPP_NPP_MR_GR"] for p in ("native", "trial"))
        require(f[0] > 0 and t[0] == 0, "GPP branch")
        for vector in (f, t):
            close(vector[0] - vector[2] - vector[3], vector[1], "NPP budget")
        original, leaf = npp(e, f[0])
        swapped, other_leaf = npp(e, t[0])
        require(original == f[1:] == e["kernel_F"] and swapped == e["kernel_T"], "component fluxes")
        require(leaf == e["native_charge_leaf"] < 0 and other_leaf == 0, "leaf deduction")
        require(abs(t[1] - swapped[0]) < 1e-10, "residual NPP at fixed inputs")
        v = e["deltas"]
        close(v["npp_sign"] + v["npp_else"], v["npp_signed"], "annual sum")
        if e["split_days"] == 1:
            close(v["npp_sign"], t[1] - f[1], "sole daily sign discrepancy")
        actual = paired[e["site"]][e["year"], "NPP"][1]
        close(v["npp_signed"] / 365 + v["npp_annual_F_offset"], actual, "annual reference offset")
    require(not clocks, "missing event")


def root_example(e):
    require((e["site"], e["year"], e["day"], e["exact_supply_steps"]) == ("301.0-079.0", 2008, 33, 48), "root day")
    for arm in ("F", "J"):
        p = e[arm]
        # Only the root allocation is negative. Carbon suffices to cover maintenance.
        demand = p["gpp"] - p["growth"] / 0.28 - p["alloc"]
        require(p["alloc"] < 0 and 0 < demand < 0.8 * p["gpp"], "root balance assumptions")
        close(demand, p["gpp"] - p["leaf"] / (0.195 * 0.72), "independent leaf balance")
        deficit = p["before"] + p["alloc"]
        require(deficit < 0, "negative pool")
        close(demand - (1e-8 - deficit), p["net"], "adjusted maintenance")
        close(p["gpp"] - p["growth"] - p["net"], p["npp"], "root day NPP")


def first_days(rows, sites):
    seen = set()
    counts = Counter()
    residual = []
    for r in rows:
        key = r["site"], int(r["year"])
        require(key not in seen and key[0] in sites and 1961 <= key[1] <= 2010, "site-year")
        seen.add(key)
        n, flip, days = (int(r[v]) for v in ("N_day", "switch_day", "flips"))
        require(0 <= n <= 365 and 0 <= flip <= 365 and 0 <= days <= 365 and bool(flip) == bool(days), "day index")
        require(days == sum(int(r[v]) for v in ("profile", "root_only", "composite")), "split classes")
        counts.update(days=days, steps=int(r["day_split_steps"]))
        diff, limit = float(r["annual_NPP"]), float(r["limit"])
        require(math.isfinite(diff) and math.isfinite(limit) and limit >= 1e-5, "annual NPP")
        outside = abs(diff) > limit
        require(outside == bool(int(sites[key[0]]["C108_flags"][key[1] - 1960], 16) & 8), "C108 NPP flag")
        after = abs(diff - float(r["fixed_effect_sum"]) / 365) > limit
        counts.update(out=int(outside), still=int(outside and after), new=int(not outside and after))
        if not n:
            require(not r["N"] and not flip, "subthreshold year")
            continue
        gf, gc, delta, maint, growth = (float(r[k]) for k in ("gF", "gC", "N", "MR", "GR"))
        close(gc - gf + maint + growth, delta, "observed first day")
        require(abs(delta) > 0.001, "first day magnitude")
        if n == flip:
            require((gf > 0) != (gc > 0) and not r["humid"], "first sign")
            counts["same_day"] += 1
        else:
            require(gf > 0 and gc > 0 and (not flip or n < flip), "both positive")
            counts["before" if flip else "no_split"] += 1
            counts["gross"] += int(abs(gc - gf) >= max(abs(maint), abs(growth)))
            counts["same_steps"] += int(int(r["step_sign"]) == 0)
            for v in ("humid", "column", "roots", "sw", "all_four"):
                counts[v] += int(abs(gc - gf - float(r[v])) <= 0.1 * abs(gc - gf))
            residual.append(abs(gc - gf - float(r["humid"])))
    require(len(rows) == 57 and len({s for s, _ in seen}) == 37, "panel")
    expected = dict(
        days=358,
        steps=970,
        out=36,
        still=27,
        new=1,
        same_day=10,
        before=23,
        no_split=11,
        gross=33,
        same_steps=27,
        humid=26,
        column=25,
        roots=1,
        sw=0,
        all_four=30,
    )
    require(dict(counts) == expected, "panel counts")
    close(math.fsum(residual), 0.00774615448572, "supply replay")
    result = [math.fsum(float(r[k]) for r in rows) for k in ("npp_L1", "npp_flip", "NPP_fixed_L1")]
    close(result[0], 310.435437082977, "total daily discrepancy")
    close(result[1], 171.345785202197, "daily sign discrepancies")
    close(result[2], 0.499496257987, "fixed-input residuals")
    return dict(counts)


def layers(r):
    """Potential C3 layer counts before the light and water tests."""
    levels = [12 * math.expm1(0.15 * j) / math.expm1(3) for j in range(20)]
    number = []
    for source, col in (("F", "layers_F"), ("J", "layers_J_projected")):
        lai = float(r["prior_LAI_" + source])
        close(lai, 0.0153 * float(r["leaf_" + source]), "PFT14 leaf area")
        count = sum(t <= lai for t in levels)
        require(count == int(r[col]) and min(abs(t - lai) for t in levels) > 1e-6, "layer count")
        number.append(count)
    d, y = int(r["day"]), int(r["year"])
    require(2 <= d <= 365 and int(r["first_step"]) == ((y - 1961) * 365 + d - 1) * 48 + 1, "clock")
    return number[0] != number[1]


def canopy(rows, panel):
    eligible = {k for k, v in panel.items() if int(v["N_day"]) and int(v["N_day"]) != int(v["switch_day"])}
    first, peak = {}, {}
    for r in rows:
        key = r["site"], int(r["year"])
        require(key in eligible and r["pick"] in ("first", "peak", "shared"), "NPP selection")
        changed = layers(r)
        require(int(r["layer_support_steps"]) == changed * int(r["both"]), "lit layers")
        require(float(r["GPP_L1"]) > 0 and 0 <= int(r["both"]) <= 48, "GPP step counts")
        if r["pick"] != "peak":
            require(key not in first and r["day"] == panel[key]["N_day"], "onset day")
            close(float(r["NPP"]), float(panel[key]["N"]), "onset NPP")
            first[key] = r
        if r["pick"] != "first":
            require(key not in peak, "duplicate peak")
            peak[key] = r
    require(eligible == first.keys() == peak.keys() and len(first) == 34, "paired selection")
    for key in eligible:
        require((first[key]["day"] == peak[key]["day"]) == (first[key] is peak[key]), "overlap")
        require(abs(float(peak[key]["NPP"])) >= abs(float(first[key]["NPP"])), "peak size")
    other = [r for r in peak.values() if r["pick"] == "peak"]
    require(len(other) == 32 and len({r["site"] for r in other}) == 26, "separate peak days")
    for group, expected in ((first.values(), (26, 30)), (other, (27, 31))):
        for column, n in zip(("humid_L1", "all_four_L1"), expected, strict=True):
            require(sum(float(r[column]) <= 0.1 * float(r["GPP_L1"]) for r in group) == n, column)
    crossing = [r for r in other if int(r["layer_support_steps"])]
    require(sum(int(r["layer_support_steps"]) for r in crossing) == 95, "projected steps")
    require(len(crossing) == len({r["site"] for r in crossing}) == 4, "projected sites")
    require(all(float(r["humid_L1"]) > 0.1 * float(r["GPP_L1"]) for r in crossing), "water alone")
    remaining = {(r["site"], r["year"], r["day"]) for r in other if float(r["pair_L1"]) > 0.1 * float(r["GPP_L1"])}
    require(remaining == {("081.0-113.0", "1972", "209")}, "peak outside screen")
    for group, expected in (
        (other, (3.977497926494, 1.820138045258, 0.034512233002)),
        (crossing, (1.836363093003, 1.799452985176, 0.013827172920)),
    ):
        for col, val in zip(("GPP_L1", "humid_L1", "pair_L1"), expected, strict=True):
            close(math.fsum(float(r[col]) for r in group), val, col)
    return {r["site"] for r in crossing}


def equal_supply(rows, panel, peak_sites):
    pairs = {(r["site"], int(r["year"]), int(r["day"])): r for r in rows}
    require(len(pairs) == len(rows) == 188, "supply pairs")
    effects = defaultdict(list)
    selected = []
    for (s, y, d), r in pairs.items():
        require((s, y) in panel and r["role"] in ("cross", "near"), "sample")
        match = pairs[s, y, int(r["pair"])]
        require(int(match["pair"]) == d and match["role"] != r["role"], "control date")
        require(layers(r) == (r["role"] == "cross") and 0 < int(r["both"]) <= 48, "layer pair")
        require(r["outside"] == r["flip_vs_native"] == r["branch_changed"] == "0", "native check")
        g, left = float(r["GPP_L1"]), float(r["lai_left_L1"])
        delta, predicted = float(r["actual"]), float(r["conditional"])
        require(g + 1e-12 >= abs(delta) and left + 1e-12 >= abs(delta - predicted), "signed and absolute sums")
        if r["role"] == "near":
            require(g == left and predicted == float(r["NPP_effect"]) == 0, "same layer")
            continue
        require(delta * predicted > 0, "sign of the projected LAI effect")
        selected.append(r)
        effects[s, y].append(float(r["NPP_effect"]))
    require(len(selected) == 94 and len(effects) == 14, "crossing days")
    omitted = peak_sites | {"183.0-097.0"}
    other = [r for r in selected if r["site"] not in omitted]
    for group, expected in (
        (selected, (94, 88, 48.943774074546, 1.366262130695)),
        (other, (40, 39, 17.099677738199, 0.193219699957)),
    ):
        n, target, before, after = expected
        require(
            len(group) == n and sum(float(r["lai_left_L1"]) <= 0.1 * float(r["GPP_L1"]) for r in group) == target,
            "LAI responses",
        )
        close(math.fsum(float(r["GPP_L1"]) for r in group), before, "observed GPP")
        close(math.fsum(float(r["lai_left_L1"]) for r in group), after, "residual GPP")
    close(math.fsum(abs(float(r["NPP_daily"])) for r in selected), 32.739768567138, "NPP discrepancy")
    close(
        math.fsum(abs(float(r["NPP_daily"]) - float(r["NPP_effect"])) for r in selected), 2.549694351248, "NPP residual"
    )
    remaining = 0
    for key, changes in effects.items():
        error, limit = (float(panel[key][col]) for col in ("annual_NPP", "limit"))
        require(abs(error) > limit, "initial annual NPP")
        remaining += abs(error - math.fsum(changes) / 365) > limit
    require(remaining == 9, "annual NPP after fixed component subtraction")


def recurrence(rows, sites):
    cases = {}
    counts = defaultdict(Counter)
    for r in rows:
        s, year, arm = r["site"], r["year"], r["arm"]
        require(s in sites and arm in {"I", "R"} and (s, arm) not in cases, "delayed site")
        require(year == int(sites[s]["first_trial_out"]) > int(sites[s]["first_year"]), "first delayed year")
        require(0 <= r["hidden"] <= r["common_days"] <= r["days"] <= 365, "shared days")
        cases[s, arm] = (year, r["common_days"], r["hidden"])
        after = abs(r["signed_annual"] - r["operator_sum"] / 365) > r["limit"]
        counts[arm].update(
            days=r["days"],
            common=r["common_days"],
            hidden=r["hidden"],
            failed=int(abs(r["signed_annual"]) > r["limit"]),
            left=int(after),
        )
    require(
        len(rows) == 14
        and {s: v for (s, a), v in cases.items() if a == "I"} == {s: v for (s, a), v in cases.items() if a == "R"},
        "matched years",
    )
    for arm, expected, prior, rem in (
        ("I", (54, 7, 2), 9.502811126978, 0.018995491029),
        ("R", (195, 6, 6), 22.163080550463, 7.628918922147),
    ):
        n, out, left = expected
        require(counts[arm] == Counter(days=n, common=32, hidden=16, failed=out, left=left), "recurrence")
        for k, number in (("split_N", prior), ("residual_on_split", rem)):
            close(math.fsum(r[k] for r in rows if r["arm"] == arm), number, k)


def main():
    sites = {r["site"]: r for r in load("pft14_site_dispositions.csv")}
    data = read("pft14_daily_branches.json")
    paired = annual(read("pft14_clock_grid.csv"), sites)
    examples(data["examples"], paired)
    root_example(data["root_example"])
    rows = read("pft14_daily_branches.csv")
    result = first_days(rows, sites)
    panel = {(r["site"], int(r["year"])): r for r in rows}
    peak_sites = canopy(read("pft14_canopy_pairs.csv"), panel)
    equal_supply(read("pft14_equal_supply.csv"), panel, peak_sites)
    recurrence(data["return_years"], sites)
    print("Annual comparisons:", len(paired), "sites,", sum(map(len, paired.values())), "paired values.")
    print("First daily discrepancies and fixed-input replays:", result)
    print("Three NPP examples, one root balance and seven recurrence pairs verified.")
    print("Canopy: 34 first days, 32 other peaks and 94 equal-supply date pairs verified.")
    print("No new complete explanation. Both hydraulic trials end in 2006.")


if __name__ == "__main__":
    main()
