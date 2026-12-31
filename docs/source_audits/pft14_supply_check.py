"""Rescore two 50-year pairs and check selected soil-water mechanisms.

Run with Python 3.11+. Inputs are public extracts of archived comparisons.
See pft14_physical_review.md for the scope of the observations and controls.
"""

import csv
import hashlib
import io
import json
import math
import struct
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from statistics import median

import pft14_recurring_check as recurring

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "profiles.json": "493d58efb908693997002927f83dc5506f2ebf52459f9d2f4614a999aa7952f1",
    "controls.json": "e6d792268c54b6c8ed8cc7732708ed8025dbe7c4462662dbcea56e70bd4516b3",
    "response.csv": "0c529d0cd2bb3df323c47cff1eab17397719d2e41eefc9bde800b6ebb1021beb",
    "gpp.csv": "201551294699997f9679bff34cd4f55bcfa234c1b53803bfc9c072271655cf71",
    "transfer.csv": "4738bb804afc81dcea525afcbcb9252decc88740efcc5bd21a3c51c6323660ef",
    "events.json": "cf4424bf86a427397a3446cf85b6ef46faf6f41b13080a117fd4b25881c6ea84",
    "pair.csv": "c146753092d67915b9a98f444db460509f92466fa9aebedfd16c7da10c9139c1",
    "path.csv": "6863a75282256745507f08d8e1090cd102c91c05a1312f1348e7fc36cba9e92a",
    "sites.csv": "6914c6784239f8a274b60f385de0b8bcea1563849d070809c306df08275aaefb",
    "short.csv": "e4ef5b0ee0cb5c0378df9c72c0706881311533773b8ca4230526e5c68ef16162",
    "trials.csv": "a12ad346d51b5d30bd7e8dc4af3660da5a4abc1fef4fc3292a79937e1bf06627",
}
ARMS = ("C108", "trial")
YEARS = recurring.YEARS
FIELDS = recurring.FIELDS
require = recurring.require


def load(key):
    text = (HERE / ("pft14_supply_" + key)).read_text(encoding="utf-8")
    require(hashlib.sha256(text.encode()).hexdigest() == DIGESTS[key], key)
    if key.endswith(".json"):
        return json.loads(text)
    return list(csv.DictReader(io.StringIO(text)))


def index(rows, key):
    table = {r[key]: r for r in rows}
    require(len(table) == len(rows), f"duplicate {key}")
    return table


def screen(sites):
    """Count events in the available windows. Empty time fields mean no match."""
    require(len(sites) == 24, "site roster")
    controls = {s for s, r in sites.items() if r["role"] == "explained_control"}
    require(controls == {"073.0-115.0", "315.0-057.0"}, "control roster")
    counts = Counter()
    for site, row in sites.items():
        start = (int(row["year"]) - 1961) * 17520
        require(int(row["first_k"]) == start + 49 and int(row["last_k"]) == start + 17520, site)
        require(int(row["steps"]) == 364 * 48 and int(row["matched_day_values"]) == 24 * 365, site)
        require(int(row["matched_states"]) == 369 and int(row["matched_blocks"]) == 52, site)
        require(row["uncertain_any"] == "0", site)
        if site in controls:
            require(int(row["active_changes"]) == int(site == recurring.POSITIVE), site)
            continue
        require(row["role"] == "open" and min(float(row[k]) for k in ("max_mc_open", "max_mcl_open")) > 0, site)
        times = [int(row[k]) for k in ("pre_first", "post_first") if row[k]]
        if times:
            first = int(row["first_shift"])
            require(first == min(times), site)
            require(first > max(int(row[k]) for k in ("main_in_1e9", "main_out_1e9", "first_expand")), site)
            counts["row_change"] += 1
        else:
            require(not row["first_shift"], site)
        if row["writer"]:
            require(int(row["reader"]) == int(row["writer"]) + 1, site)
            counts["supply_split"] += 1
            if row["column_k"]:
                require(int(row["column_k"]) < int(row["writer"]), site)
                counts[row["dominant"]] += 1
        if row["selected"]:
            require((int(row["selected"]) - start - 49) % 336 == 0, site)
            require(int(row["selected"]) < int(row["joint"]) <= int(row["first_marked_change"]), site)
            counts["eligible_" + row["group"]] += 1
        for key in (
            "steps",
            "S_steps",
            "S_cross_wilt",
            "S_old_wilt",
            "active_changes",
            "gate_changes",
            "docs_diff",
            "docs_nodes",
        ):
            counts[key] += int(row[key])
    return dict(counts)


def check_path(r, row):
    """Test a signed stock change and the bidirectional photosynthesis substitutions."""
    site = r["site"]
    q, w, t = (int(r[k]) for k in ("near", "writer", "reader"))
    require(row["year"] == r["year"] and int(row["column_k"]) == q < w == int(row["writer"]), site)
    require(w + 1 == t <= int(r["C3_first"]) == int(row["first_photo"]), site)
    prior, post = float(r["prior"]), float(r["post"])
    terms = (
        "minus_root",
        "minus_ae",
        "P",
        "surface_to_infil",
        "infiltration",
        "minus_drain",
        "remainder_check",
        "main_inventory",
        "phase_and_late",
        "smooth",
    )
    values = [float(r[k]) for k in terms]
    require(prior * post < 0 and abs(post) - abs(prior) > 1e-5, site)
    require(abs(values[0]) >= 0.8 * math.fsum(map(abs, values)), site)
    require(abs(post - prior - math.fsum(values)) < 1e-14, site)
    # The residual after the three surface and extraction terms is already in the sum.
    require(abs(float(r["leftover"]) - math.fsum(values[3:])) < 1e-14, site)
    require(min(float(r[k]) for k in ("F_humrel", "J_humrel")) > 1e-8, site)
    require((float(r["F_writer_out"]) > 1e-8) != (float(r["J_writer_out"]) > 1e-8), site)
    for side in ("F", "J"):
        require(r[side + "_writer_out"] == r[side + "_reader_h"], site)
    f, j, approx = (float(r[k]) for k in ("F", "J", "approx"))
    require(min(f, j) > 0 and f != j and r["layers_F"] == r["layers_J"], site)
    require(float(r["LAI_FJ"]) == float(r["LAI_JF_signed"]) == 0, site)

    def matches(group):
        residuals = [abs(float(r[group + k]) - ref) for k in ("_FJ", "_JF_signed") for ref in (approx, j - f)]
        return max(*residuals, abs(approx - (j - f))) <= 0.01 * abs(j - f)

    return dict(lead=t - q, H=matches("H"), HQ=matches("HQ"), immediate=t == int(r["C3_first"]))


def check_arithmetic(data):
    """Use the prior two-pass calculation and test a separate final debit."""
    dz = data["dz_mm"]
    base = dict(mask=1, njsc=1, mcr=data["residual"], eps=1e-8)
    examples = data["rewet_083_k830894"]
    observed = data["sites"]["083.0-117.0"]["events"]["830894"]
    for arm, r in examples.items():
        for mode in ("S", "C"):
            y = recurring.redistribute(dict(base, mc=r["before"]), dz, mode)
            require(y == r["after"] + [0.0, 0.0], (arm, mode))
        require(r["after"][:3] == observed[arm]["liquid"] and r["after"][1:] == [base["mcr"]] * 10, arm)
    dry = data["dry_163_k445953"]
    historical = recurring.redistribute(dict(base, mc=dry["before"]), dz, "C")
    require(historical[11:] == [1.0, dry["top"]] and historical[:11] != dry["observed"], "dry control")
    cells = dry["before"].copy()
    width = [a + b for a, b in zip(dz, [*dz[1:], 0.0], strict=True)]
    for step, nodes in ((1, range(10)), (-1, range(10, 0, -1))):
        for i in nodes:
            j = i + step
            u = max(0.0, base["mcr"] - cells[i])
            cells[i] += u
            cells[j] = recurring.rn(Q(cells[j]) - Q(u) * Q(width[i] / width[j]))
    top = base["mcr"] - cells[0]
    cells[0] += top
    debit = top * (dz[1] / 4000.0)
    require(top == dry["top"] and [x - debit for x in cells] == dry["observed"], "split final debit")
    require(dry["write"] == dry["next_read"] == 0, "dry read")


def check_supply(dz, event):
    """Unfrozen mineral profiles with only layer two eligible to supply water."""
    require(set(event) == {"C108", "F", "trial"}, "three measurements")
    for name, r in event.items():
        require(abs(r["root2"] - 1) < 2e-15 and r["dry"] in (0, 1), name)
        x, y, z = r["liquid"]
        layer = (dz[1] * (x + 3 * y) + dz[2] * (3 * y + z)) / 8
        require(abs(layer - r["water"]) <= 2 * math.ulp(r["water"]), name)
        span = r["capacity"] - r["wilt"]
        require(r["pcent"] > 0 and span > 0, name)

        def response(water, dry):
            wet = (water - r["wilt"]) / (r["pcent"] * span) * r["span"] / span
            return 0.0 if dry else max(0.0, min(1.0, wet))

        own = response(r["water"], r["dry"])
        require(abs(own - r["supply"]) <= 2e-15 and r["supply"] == r["read"], name)
        other = event["F" if name == "C108" else "C108"]
        cases = [(other, r), (r, other), (other, other)]
        require([response(a["water"], b["dry"]) for a, b in cases] == r["swap"], name)


def root_profile(r):
    """Exact rational evaluation for the measured linear, dynamic-root cases."""
    require(r["p"] == 0.8 and r["h"] == r["read"] > 1e-8, "water supply write and read")
    names = ("old", "sm", "wilt", "capacity", "roots")
    require(all(len(r[k]) == 11 for k in names), "soil profile")
    q = []
    for i, (old, water, wilt, capacity) in enumerate(zip(*(r[k] for k in names[:4]), strict=True)):
        require(capacity > wilt and old >= 0, "root operands")
        v = (Q(water) - Q(wilt)) / (Q(r["p"]) * (Q(capacity) - Q(wilt)))
        q.append(min(1, max(0, v)) if i and old else 0)
    total = sum(q, Q(0))
    require(total > 0, "positive moisture sum")
    for x, weight in zip(q, r["roots"], strict=True):
        require((x > 0) == (weight > 0) and abs(x / total - Q(weight)) < 2e-15, "normalized root fraction")
    h = sum(x * x for x in q) / total
    require(abs(h - Q(r["h"])) < 2e-15, "computed supply")
    return q, h


def check_profiles(data, sites):
    """Test the finite-change identity and sum the disjoint half-hour counts."""
    cases = data["examples"]
    require(set(cases) == {"251.0-111.0", "237.0-117.0"}, "opening sites")
    for site, rows in cases.items():
        k = int(sites[site]["first_k"]) - 48
        times = [("F", k), ("C108", k)]
        if site == "237.0-117.0":
            times.extend([("F", k + 11), ("F", k + 12)])
        require([(r["arm"], r["k"]) for r in rows] == times, "profile times")
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            require(all(a[m] == b[m] for m in ("wilt", "capacity")), "layer thresholds")
            require([v > 0 for v in a["old"]] == [v > 0 for v in b["old"]], "root support")
            x, h = root_profile(a)
            y, g = root_profile(b)
            terms = [(v - u) * (v + u - h) / sum(y, Q(0)) for u, v in zip(x, y, strict=True)]
            require(sum(terms) == g - h and sum(y) > sum(x), "finite change")
            if a["k"] == b["k"]:
                require(all(v >= u for u, v in zip(x, y, strict=True)) and g < h, "supply reversal")
                layer = 1 + terms.index(min(terms))
                require(layer == (4 if site == "251.0-111.0" else 7), "largest negative contribution")
            else:
                require(b["old"] == a["roots"] and g > h, "same-run comparison")
            print(site, a["k"], b["k"], "supply change", float(g - h))
    counts = index(data["counts"], "site")
    require(counts.keys() == sites.keys(), "supply population")
    for site, r in counts.items():
        hits = r["hi_J"] + r["hi_F"]
        require(r["year"] == int(sites[site]["year"]), "supply year")
        require(0 <= min(r["hi_J"], r["hi_F"]) and hits <= r["eligible"] <= r["available"] <= 17472, site)
        require(hits == r["before"] and r["switches"] == 0, "next-step effects")
        require(0 <= r["selected_gpp"] <= r["all_gpp"], "GPP absolute totals")
    for initial in (True, False):
        group = [r for s, r in counts.items() if (s in cases) == initial]
        print(
            "Initial sites" if initial else "Other sites",
            len(group),
            "with comparable steps",
            sum(r["eligible"] > 0 for r in group),
            "with a reversal",
            sum(r["before"] > 0 for r in group),
            "reversals",
            sum(r["before"] for r in group),
            "of",
            sum(r["eligible"] for r in group),
            "share of next-step absolute GPP differences",
            math.fsum(r["selected_gpp"] for r in group) / math.fsum(r["all_gpp"] for r in group),
        )


def check_rain(data):
    """Conditional check with no snowmelt or canopy overflow, using the next storage reading."""
    a = data["rain_317_k800545"]
    rain = a["rain_rate"] * a["dt"] * a["segments"] / a["wet_segments"]
    for name, r in a["rows"].items():
        v, q = r["cover"], r["next_store"]
        surface = (v * a["throughfall"] * rain + q) - q + (1.0 - v) * rain
        require(r["rain_mm"] == rain and r["surface"] == surface, name)
    f, w = a["rows"]["F"], a["rows"]["trial"]
    predicted = rain * (1.0 - a["throughfall"]) * (f["cover"] - w["cover"])
    require(0 < predicted and abs(w["surface"] - f["surface"] - predicted) < 1e-18, "canopy re-entry")


def is_digest(x):
    return len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def check_controls(site, data, row):
    r = data["sites"][site]
    cut = r["cut"]
    year, day, k = cut["year"], cut["day"], cut["k"]
    require(year == int(row["year"]) and (year - 1961) * 17520 + (day - 1) * 48 + 1 == k == int(row["selected"]), site)
    require(cut["roots"] == [0.0, 1.0] + [0.0] * 9 and cut["us"] == [0.0] * 11 and cut["supply"] == 0, "cut state")
    require(cut["native_sha256"] == row["native"] and r["validation"]["C108"]["observations"] == row["C108"], site)
    require(
        all(is_digest(cut[m]) for m in ("typed_previous", "previous_file", "native_sha256", "pair_source")),
        "source identity",
    )
    scaled = (cut["uniform_wc"]["F"] - cut["uniform_wc"]["C108"]) * math.fsum(data["dz_mm"])
    require(math.isclose(cut["depth_change_mm"], scaled, rel_tol=1e-14) and scaled < 0, "depth")
    control = r["validation"]["C108"]["typed_end"]
    require(len(control) == 2011 - year, "control years")
    for arm in ARMS:
        v = r["validation"][arm]
        days = 365 if arm == "C108" else day - 1
        require(
            v["matched_days"] == days and v["matched_steps"] == (days - 1) * 48 == 336 * v["matched_blocks"], "prefix"
        )
        expected = {m: 0 for m in ("total", "liquid", "roots", "us", "wrote_hum", "energy_return")}
        if arm == "trial":
            expected.update(total=11, liquid=11)
        require(v["carry_breaks"] == expected, "only changed water")
        require(all(is_digest(x) for x in v["typed_end"] + [v["observations"]]), "state digests")
        require(len(v["typed_end"]) == len(control) and len(set(v["typed_end"])) == len(control), "annual snapshots")
        require(
            [a == b for a, b in zip(v["typed_end"], control, strict=True)] == v["same_as_history"],
            "control correspondence",
        )
        c = r["process_counts"][arm]
        total = math.fsum(c[m] for m in ("gpp_sum", "minus_maintenance", "minus_growth"))
        require(abs(c["daily_npp_sum"] - total) < 1e-10 and c["daily_npp_L1"] >= abs(total) - 1e-10, "carbon budget")
    require(int(row["writer"]) in set(map(int, r["events"])), "supply event")
    for clock, event in r["events"].items():
        require(k < int(clock) < int(row["last_k"]), "write clock")
        check_supply(data["dz_mm"], event)


def check_response(site, r, receipt, rows, pairs):
    """Compare independent archived signatures, annual masks and paired daily residuals."""
    year = r["cut"]["year"]
    n = year - 1961
    days = [d for d in rows if d["site"] == site]
    require([int(d["day"]) for d in days] == list(range(1, 366)), "response days")
    require(len(set(receipt["fields"])) == 28 and sorted(receipt["fields"]) == receipt["fields"], "diagnostic fields")
    require(receipt["C108"][:n] == receipt["trial"][:n], "diagnostic prefix")
    require(r["validation"]["C108"]["typed_end"] == receipt["historical_end"], "historical states")
    totals = {}
    for arm in ARMS:
        flags = receipt[arm]
        require(
            len(flags) == len(YEARS) and all(len(v) == 7 and all(c in "0123456789abcdef" for c in v) for v in flags),
            site,
        )
        for row in pairs:
            if row["site"] != site:
                continue
            bits = int(flags[int(row["year"]) - 1961], 16)
            for name in FIELDS:
                ref = float(row[name + "_F"])
                exceeds = abs(float(row[name + "_" + arm]) - ref) > 2e-6 + 1e-7 * abs(ref)
                require(
                    exceeds == bool(bits & (1 << receipt["fields"].index(name + "_model"))), "annual diagnostic bit"
                )
        passed = 1400 - sum(int(m, 16).bit_count() for m in flags)
        require(passed == r["validation"][arm]["strict_pass"], "diagnostic count")
        counts = Counter()
        carbon = {k: [] for k in ("GPP", "NPP", "maintenance", "growth")}
        for i, d in enumerate(days, 1):
            require(int(d["k_last"]) == n * 17520 + 48 * i, "last source step")
            if i < r["cut"]["day"]:
                require(all(d[k] == d[k[:-5] + "_trial"] for k in d if k.endswith("_C108")), "daily prefix")
            for code in ("H", "G"):
                v = d[f"{code}_{arm}"]
                require((v == "") == (i == 1), "half-hour coverage")
                if v:
                    require(len(v) == 12 and all(c in "0123456789abcdef" for c in v), "half-hour mask")
                    counts[code] += int(v, 16).bit_count()
            val = d["day_switch_" + arm]
            require(val in ("0", "1"), "daily sign")
            counts["daily"] += int(val)
            for k in carbon:
                carbon[k].append(float(d[f"{k}_{arm}"]))
            gross, net, maint, growth = (x[-1] for x in carbon.values())
            require(abs(gross - maint - growth - net) < 2e-10, "daily balance")
        for clock, event in r["events"].items():
            day, bit = divmod(int(clock) - n * 17520, 48)
            disagreed = (event[arm]["read"] > 1e-8) != (event["F"]["read"] > 1e-8)
            require((int(days[day]["H_" + arm], 16) >> bit) & 1 == disagreed, "next supply bit")
        observed = r["process_counts"][arm]
        for tag, field in (("H", "supply"), ("G", "positive_gpp"), ("daily", "daily_sign")):
            require(counts[tag] == observed[field], "observed gate count")
        totals[arm] = {k: math.fsum(a) for k, a in carbon.items()}
        for k, name, sign in (
            ("GPP", "gpp_sum", 1),
            ("NPP", "daily_npp_sum", 1),
            ("maintenance", "minus_maintenance", -1),
            ("growth", "minus_growth", -1),
        ):
            require(abs(sign * totals[arm][k] - observed[name]) < 1e-10, "sum of daily residuals")
        absolute = math.fsum(map(abs, carbon["NPP"]))
        require(abs(absolute - observed["daily_npp_L1"]) < 1e-10, "daily NPP absolute sum")
        print(site, arm, "switches", dict(counts), "absolute NPP sum", absolute, "diagnostics", passed)
    (annual,) = (x for x in pairs if x["site"] == site and int(x["year"]) == year)
    for name in ("GPP", "NPP"):
        change = totals["trial"][name] - totals["C108"][name]
        model = float(annual[name + "_trial"]) - float(annual[name + "_C108"])
        require(abs(change - 365 * model) < 1e-9, "daily to annual change")


def end_stocks(r):
    """Compare net stock changes only between measured endpoints."""
    end = r["year_end"]
    first = r["cut"]["year"] - 1
    require(set(end) == {str(y) for y in range(first, 2011)}, "end years")
    out = {}
    for m in FIELDS[:2]:
        stock = {int(y): values[m] for y, values in end.items()}
        require(stock[first]["C108"] == stock[first]["trial"], "initial stock")
        valid = [y for y in sorted(stock) if stock[y]["F"] is not None]
        require(valid[0] == first and valid[-1] == 2010, "measured endpoints")

        def change(a, b):
            return {key: stock[b][key] - stock[a][key] for key in ("F", *ARMS)}

        yearly = {y: change(y - 1, y) for y in valid if y - 1 in valid}
        out[m] = dict(net=change(first, 2010), yearly=yearly)
    return out


def check_years(site, data, pairs, historic):
    """Recalculate annual and series decisions for each complete trajectory."""
    r = data["sites"][site]
    rows = index([row for row in pairs if row["site"] == site], "year")
    require(set(rows) == set(map(str, YEARS)), "50 years")
    failed = {arm: set() for arm in ARMS}
    passed = Counter()
    for metric in FIELDS:
        ref = [float(rows[str(y)][metric + "_F"]) for y in YEARS]
        scale = list(map(abs, ref))
        for arm in ARMS:
            errors = []
            for y, f in zip(YEARS, ref, strict=True):
                v = float(rows[str(y)][metric + "_" + arm])
                require(math.isfinite(f) and math.isfinite(v), "non-finite")
                if y < r["cut"]["year"]:
                    require(v == float(rows[str(y)][metric + "_C108"]), "shared prefix")
                e = v - f
                errors.append(e)
                if abs(e) > 1e-5 + 1e-3 * abs(f):
                    failed[arm].add((y, metric))
            gate, nrmse = recurring.series(errors, scale)
            bias = math.fsum(errors) / math.fsum(scale)
            expected = r["series"][arm][metric]
            require(
                gate == expected["passed"]
                and abs(nrmse - expected["nrmse"]) < 1e-15
                and abs(bias - expected["bias"]) < 1e-15,
                (site, arm, metric),
            )
            passed[arm] += gate
    old, new = failed["C108"], failed["trial"]
    digits = encode(old)
    require(digits == historic["C108_flags"] and len(old) == int(historic["original_out"]), "historical flags")
    require(passed["C108"] == int(historic["original_series_pass"]), "historical series")
    return dict(
        restored=len(old - new),
        persistent=len(old & new),
        added=sorted(new - old),
        kept=200 - len(old | new),
        trial_pass=200 - len(new),
        series=passed["trial"],
        trial_flags=encode(new),
    )


def encode(flags):
    return "y" + "".join(format(sum(1 << i for i, m in enumerate(FIELDS) if (y, m) in flags), "x") for y in YEARS)


def decode(text):
    require(len(text) == 51 and text[0] == "y" and all(c in "0123456789abcdef" for c in text[1:]), "year mask")
    return {(y, m) for y, c in zip(YEARS, text[1:], strict=True) for i, m in enumerate(FIELDS) if int(c, 16) & (1 << i)}


def check_trials(rows, historic, paired):
    """Recount status changes from annual masks. The sequence counts are reported observations."""
    seen, passed, pending, mixed, series_only = set(), set(), set(), set(), set()
    counts, timing, returns = Counter(), Counter(), Counter()
    delays, delayed_sites = [], set()
    new_trials = new_values = 0
    for row in rows:
        site, arm = row["site"], row["arm"]
        key = (site, arm)
        require(site in historic and key not in seen, key)
        seen.add(key)
        original = decode(historic[site]["C108_flags"])
        current = decode(row["trial_flags"])
        if arm == "A03-block":
            require(row["trial_flags"] == paired[site]["trial_flags"], key)
            require(int(row["series"]) == paired[site]["series"], key)
        restored, persistent, added = len(original - current), len(original & current), len(current - original)
        require((restored, persistent, added) == tuple(int(row[f]) for f in ("restored", "persistent", "new")), key)
        year = min((y for y, m in current), default=None)
        first = "" if not current else f"{year}:" + "/".join(m for m in FIELDS if (year, m) in current)
        require(first == row["first"] and 0 <= int(row["series"]) <= 4, key)
        onset = min(y for y, _ in original)
        require(onset == int(historic[site]["first_year"]), "original first year")
        timing["passed_original_year"] += int(all(y != onset for y, _ in current))
        if year is None:
            timing["all_years"] += 1
        elif year <= onset:
            timing["earlier" if year < onset else "same"] += 1
        else:
            delays.append(year - onset)
            delayed_sites.add(site)
            returns[first.split(":")[1]] += 1
            new_trials += int(added > 0)
            new_values += added
        if not current and row["series"] == "4":
            passed.add(key)
        if site == "083.0-117.0":
            continue
        pending.add(site)
        counts["trials"] += 1
        counts["fewer" if restored > added else "more" if restored < added else "same"] += 1
        if added:
            counts["new"] += 1
            if restored:
                counts["mixed"] += 1
                mixed.add(site)
        if current and row["series"] == "4":
            counts["series_only"] += 1
            series_only.add(site)
    require(len(seen) == 56 and passed == {("083.0-117.0", "A03-block")}, "complete trials")
    require((len(pending), len(mixed), len(series_only)) == (41, 28, 3), "unique sites")
    print(
        "All trials",
        len(seen),
        dict(timing),
        "later failures",
        dict(returns),
        "sites",
        len(delayed_sites),
        "delay in years (min/median/max)",
        (min(delays), median(delays), max(delays)),
        "with new failures",
        new_trials,
        "new values",
        new_values,
    )
    return dict(sites=len(pending), **counts)


def check_stopping_rule(rows, historic, paired):
    """Count model years to disprove each fixed rule, retaining every passing prefix."""
    # Y changes the clock for one year. D changes the profile on day two.
    short_rules = {
        ("Y", "287.0-099.0"): 1982,
        ("Y", "139.0-087.0"): 1986,
        ("D", "083.0-117.0"): 2008,
        ("D", "223.0-067.0"): 1992,
    }
    totals = Counter()
    for row in rows:
        site, family = row["site"], row["family"]
        old = historic[site]
        if family == "I":
            require(old["trial_flags"] == row["trial_flags"] and old["step"], site)
            start = 1961 + (int(old["step"]) - 1) // 17520
        elif family in ("T", "R", "K"):
            start = 1961
        elif family == "A03":
            start = paired[site]["cut"]["year"]
        else:
            require((family, site) in short_rules, "trial family")
            start = short_rules[family, site]
        failed = decode(row["trial_flags"])
        original = decode(old["C108_flags"])
        last = min((year for year, _ in failed), default=2010)
        require(start in YEARS and start <= min(last, int(old["first_year"])), "verified prefix")
        totals["years"] += 2011 - start
        totals["to_decision"] += last - start + 1
        totals["failed_at_start"] += int(bool(failed) and last == start)
        totals["after_first_failure"] += 2010 - last
        later = {item for item in failed if item[0] > last}
        totals["later_exceedances"] += len(later)
        totals["later_new"] += len(later - original)
    require(totals["years"] == totals["to_decision"] + totals["after_first_failure"], "year counts")
    return dict(totals)


def check_gpp(rows, sites, historic):
    """Close each GPP budget and test two static ways of counting switches."""
    data = index(rows, "site")
    require(data.keys() == sites.keys(), "GPP roster")
    bands = ("switch", "cross", "wet", "mod", "else")
    counts = Counter()
    outcomes = {"switch": Counter(), "pos": Counter()}
    for site, r in data.items():
        require(r["year"] == sites[site]["year"], site)
        n = {b: int(r[b + "_n"]) for b in bands}
        net = {b: float(r[b + "_sum"]) for b in bands}
        total = {b: float(r[b + "_abs"]) for b in bands}
        require(min(n.values()) >= 0 and sum(n.values()) == int(sites[site]["steps"]), site)
        for b in bands:
            require(abs(net[b]) <= total[b] + 1e-12 and (n[b] or total[b] == 0), site)
        f = float(r["F_paper"])
        annual = 365 * (float(r["J_annual"]) - f)
        limit = 365 * (1e-5 + 0.001 * abs(f))
        other = float(r["d1"]) + float(r["annual_offset"])
        require(abs(math.fsum(net.values()) + other - annual) < 1e-10, site)
        failed = abs(annual) > limit
        require(failed == ((int(r["year"]), "GPP") in decode(historic[site]["C108_flags"])), site)
        positive = math.fsum(total[b] for b in ("cross", "wet", "mod"))
        counts["both_positive_majority"] += 2 * positive > math.fsum(total.values())
        counts["switch_majority"] += 2 * total["switch"] > math.fsum(total.values())
        counts["nz"] += n["switch"]
        counts["failed"] += failed
        for key in ("pos_n", "negative_steps", "opposite_sign", "H_gate_n"):
            counts[key] += int(r[key])
        require(int(r["pos_n"]) - n["switch"] == int(r["opposite_sign"]), site)
        require(0 <= int(r["opposite_sign"]) <= int(r["negative_steps"]) <= n["else"], site)
        require(int(r["nz_outside_H"]) == 0 and int(r["pos_outside_H"]) == int(r["opposite_sign"]), site)
        require(n["switch"] <= int(r["H_gate_n"]) <= sum(n.values()), site)
        if failed:
            for rule, summary in outcomes.items():
                value = float(r[rule + "_sum"])
                for prefix, x in (("", value), ("adjusted_", value + other)):
                    label = "miss" if abs(x) <= limit else ("same" if x * annual > 0 else "reversed")
                    summary[prefix + label] += 1
    require(
        (counts["failed"], counts["both_positive_majority"], counts["switch_majority"]) == (13, 20, 4),
        "GPP sample",
    )
    require((counts["nz"], counts["pos_n"], counts["H_gate_n"]) == (1691, 1715, 3853), "switch counts")
    require((counts["negative_steps"], counts["opposite_sign"]) == (872, 24), "GPP signs")
    for rule, expected in (("switch", (9, 2, 2)), ("pos", (10, 1, 2))):
        for prefix in ("", "adjusted_"):
            require(tuple(outcomes[rule][prefix + k] for k in ("miss", "reversed", "same")) == expected, rule)
    return dict(counts), {k: dict(v) for k, v in outcomes.items()}


def check_exchanges(rows, label, band):
    """Weight locally reproduced differences by measured absolute GPP differences."""
    selected = []
    for row in rows:
        if not row[label + "_n"]:
            require(not any(v for k, v in row.items() if k.startswith(label + "_")), row["site"])
            continue
        n, hits = (int(row[label + k]) for k in ("_n", "_hits"))
        require(0 <= hits <= n <= int(row[band + "_n"]), row["site"])
        require(0 <= float(row[label + "_abs"]) <= float(row[band + "_abs"]) + 1e-12, row["site"])
        if label == "LAI":
            require(0 <= int(row["LAI_reverse"]) <= n - hits, row["site"])
        else:
            require(0 <= int(row["water_joint_hits"]) <= n, row["site"])
        selected.append(row)
    steps = sum(int(r[band + "_n"]) for r in selected)
    hits = sum(int(r[label + "_hits"]) for r in selected)
    eligible = sum(int(r[label + "_n"]) for r in selected)
    extra_key = "LAI_reverse" if label == "LAI" else "water_joint_hits"
    extra = sum(int(r[extra_key]) for r in selected)
    expected = (7, 3041, 3034, 1069, 308) if label == "LAI" else (6, 21489, 10911, 3045, 6839)
    require((len(selected), steps, eligible, hits, extra) == expected, label)

    def coverage(sample):
        matched = math.fsum(float(r[label + "_abs"]) for r in sample)
        return matched / math.fsum(float(r[band + "_abs"]) for r in sample)

    share = coverage(selected)
    require(round(100 * share, 2) == (33.78 if label == "LAI" else 83.55), label)
    result = {
        "sites": len(selected),
        "steps": steps,
        "eligible": eligible,
        "hits": hits,
        extra_key: extra,
        "absolute_share": share,
    }
    if label == "water":
        largest = max(selected, key=lambda r: float(r[band + "_abs"]))
        other = coverage([r for r in selected if r != largest])
        require(largest["site"] == "305.0-079.0" and round(100 * other, 2) == 63.30, label)
        result["excluding_largest"] = other
    return result


def rounding_cell(x):
    """Midpoints to adjacent positive binary32 numbers at an archived value."""
    require(0 < x <= 1, "physical multiplier")
    bits = struct.unpack(">I", struct.pack(">f", x))[0]

    def at(offset):
        return struct.unpack(">f", struct.pack(">I", bits + offset))[0]

    require(x == at(0), "stored binary32")
    return (at(-1) + x) / 2, (at(1) + x) / 2


def check_transfer(gpp, rows):
    """Test exchanges beyond the original samples and bound a direct scaling effect."""
    original = index(gpp, "site")
    data = index(rows, "site")
    require(data.keys() == original.keys(), "transfer roster")
    counts = Counter()
    worst = 0
    for site, d in data.items():
        r = original[site]
        require(d["year"] == r["year"], site)
        if r["LAI_n"] == "":
            n, hits, opposite = (int(d[k]) for k in ("extra_n", "extra_LAI_hits", "extra_LAI_reverse"))
            weight = float(d["extra_LAI_abs"])
            require(min(hits, opposite) >= 0 and hits + opposite <= n <= int(r["cross_n"]), site)
            require(0 <= weight <= float(r["cross_abs"]), site)
            counts.update(extra=1, nonempty=int(n > 0), cross=int(r["cross_n"]), LAI=hits, reversed=opposite)
        else:
            require(all(v == "" for k, v in d.items() if k.startswith("extra_")), site)
        if int(r["switch_n"]):
            n, hits, plus = (int(d[k]) for k in ("post_n", "post_HQV", "post_HQVI"))
            require(0 <= hits <= n == plus <= int(r["mod_n"]), site)
            group = "original" if r["water_n"] != "" else "other"
            counts[group] += n
            counts[group + "_miss"] += n - hits
            if site == "083.0-105.0":
                require(group == "other" and n - hits == 1894, site)
        else:
            require(all(v == "" for k, v in d.items() if k.startswith("post_")), site)
        n, q, v, qv, qvi = (int(d[k]) for k in ("wet_above", "wet_Q", "wet_V", "wet_QV", "wet_QVI"))
        require(0 <= min(q, v, qv) and max(q, v, qv) <= n == qvi <= int(r["wet_n"]), site)
        require(0 <= float(d["wet_QV_abs"]) <= float(d["wet_abs_above"]) <= float(r["wet_abs"]) + 1e-12, site)
        counts.update(wet=n, Q=q, V=v, QV=qv)
        # Keep incoming JAX assimilation, vegetation, day 1 and all feedback fixed.
        s, i = float(d["s_J"]), float(d["i_J"])
        require(0 < min(s, i) <= max(s, i) <= 1, site)
        a, b = rounding_cell(float(d["s_F32"])), rounding_cell(float(d["i_F32"]))
        counts.update(salt_out=int(not a[0] <= s <= a[1]), flood_out=int(not b[0] <= i <= b[1]))
        g = float(d["j2"])
        f = float(r["F_paper"])
        delta = 365 * (float(r["J_annual"]) - f)
        limit = 365 * (1e-5 + abs(f) * 0.001)
        bound = max(abs(g * (u / s * w / i - 1)) for u in a for w in b)
        require(bound < abs(abs(delta) - limit), site)
        worst = max(worst, bound / limit)
    remaining = [d for d in rows if d["extra_n"] != ""]
    lai = math.fsum(float(d["extra_LAI_abs"]) for d in remaining)
    lai /= math.fsum(float(original[d["site"]]["cross_abs"]) for d in remaining)
    humidity_capacity = math.fsum(float(d["wet_QV_abs"]) for d in rows)
    humidity_capacity /= math.fsum(float(d["wet_abs_above"]) for d in rows)
    require((round(lai * 100, 2), round(humidity_capacity * 100, 2)) == (5.26, 99.14), "weights")
    require(
        counts
        == Counter(
            extra=17,
            nonempty=5,
            cross=662,
            LAI=45,
            reversed=58,
            original=6399,
            original_miss=0,
            other=13749,
            other_miss=1913,
            wet=33000,
            Q=157,
            V=24295,
            QV=29796,
            salt_out=0,
            flood_out=6,
        ),
        "transfer",
    )
    require(0.01483 < worst < 0.01484, "multiplier sensitivity")
    return dict(counts), lai, humidity_capacity, worst


def check_short(rows, site):
    """Check the 57-day test independently of the complete annual comparisons."""
    require(int(site["selected"]) == 387169 and int(site["year"]) == 1983, "181 clock")
    require(len(rows) == 57, "181 extent")
    errors = {a: [] for a in ARMS}
    differences = Counter()
    for d, r in enumerate(rows, 1):
        require(int(r["day"]) == d and int(r["k_last"]) == (1983 - 1961) * 17520 + d * 48, "181 day")
        for arm in ("F", *ARMS):
            g, n, m, b = [float(r[f + "_" + arm]) for f in ("GPP", "NPP", "MAINT_RESP", "GROWTH_RESP")]
            require(abs(g - n - m - b) < 1e-10, "181 carbon")
            if arm == "F":
                continue
            if d < 37:
                require(
                    all(r[f + "_" + arm] == r[f + "_C108"] for f in ("GPP", "NPP", "MAINT_RESP", "GROWTH_RESP")),
                    "181 prefix",
                )
            errors[arm].append(n - float(r["NPP_F"]))
            for code in ("H", "G"):
                value = r[code + "_" + arm]
                require((value == "") == (d == 1), "181 unobserved first day")
                if value:
                    require(0 <= int(value) <= 48 and (d >= 37 or value == r[code + "_C108"]), "181 observations")
                    require(int(value) == (5 if d == 52 and arm == "C108" else 0), "181 switch date")
                    differences[code, arm] += int(value)
    require(all(differences[c, "C108"] == 5 and differences[c, "trial"] == 0 for c in ("H", "G")), "181 flips")
    sums = {a: (math.fsum(map(abs, e)), math.fsum(e)) for a, e in errors.items()}
    print("181.0-097.0 daily NPP differences on days 51 and 52", {a: e[50:52] for a, e in errors.items()})
    require(sums["trial"][0] < sums["C108"][0] and abs(sums["trial"][1]) > abs(sums["C108"][1]), "181 cancellation")
    return sums


def main():
    data = load("events.json")
    rows = index(load("sites.csv"), "site")
    paths = index(load("path.csv"), "site")
    pairs = load("pair.csv")
    historic = index(recurring.load("pft14_site_dispositions.csv"), "site")
    require(
        len(pairs) == 100 and {r["site"] for r in pairs} == set(data["sites"]) == {"083.0-117.0", "317.0-077.0"}, "pair"
    )
    require(
        data["revision"] == "6a006d79808fc4a14f967239fd4938bc7e5ecbfe"
        and data["physics_tree"] == "551ac6878b271fa4df1863bf7274e0a889b303d1",
        "C108 identity",
    )
    print("22 cases", screen(rows))
    check_profiles(load("profiles.json"), rows)
    gpp = load("gpp.csv")
    print("GPP budgets", check_gpp(gpp, rows, historic))
    print("Local water exchange", check_exchanges(gpp, "water", "mod"))
    print("Local LAI exchange", check_exchanges(gpp, "LAI", "cross"))
    print("Other cases, wet steps and direct multiplier scaling", check_transfer(gpp, load("transfer.csv")))
    tests = [check_path(r, rows[s]) for s, r in paths.items()]
    print("Extraction reversals", len(tests), {k: sum(t[k] for t in tests) for k in ("H", "HQ", "immediate")})
    check_arithmetic(data)
    check_rain(data)
    scores = {}
    controls, daily = load("controls.json"), load("response.csv")
    require(controls.keys() == data["sites"].keys() and len(daily) == 730, "paired response")
    for site, r in data["sites"].items():
        check_controls(site, data, rows[site])
        check_response(site, r, controls[site], daily, pairs)
        scores[site] = check_years(site, data, pairs, historic[site])
        print(site, scores[site])
        net = end_stocks(r)
        for m, v in net.items():
            print(m, "measured annual changes", len(v["yearly"]), "net", v["net"])
    print(
        "181.0-097.0 absolute sum and signed sum of 57 NPP differences",
        check_short(load("short.csv"), rows["181.0-097.0"]),
    )
    trials = load("trials.csv")
    print("Unresolved sites with full trials", check_trials(trials, historic, scores))
    print("Annual exclusion test, trial-years", check_stopping_rule(trials, historic, data["sites"]))


if __name__ == "__main__":
    main()
