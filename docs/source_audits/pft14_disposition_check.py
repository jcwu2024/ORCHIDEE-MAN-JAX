"""Verify annual dispositions and rescore 50-year series without model inputs.

Run this file from the command line with Python 3.11+. The masks record the
original annual decisions. Only the 315 example also publishes the individual
residuals, inputs to the rounding comparison and diagnostic counts.
"""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pft14_315_check as example

HERE = Path(__file__).resolve().parent
FIELDS = example.FIELDS
YEARS = example.YEARS
EXAMPLE = "315.0-057.0"
DIGESTS = {
    "pft14_site_dispositions.csv": "f1d2424cc68aa87d9e85836b91ccd97a1f998bac003c5a744ced5ecc0a74c0dd",
    "pft14_series_scores.csv": "1a5e5673b41f7f56380147c9173ac6359f8d46b4bc5d0d125063e59b10ccfb73",
}
CONTROLS = {
    "none": {"no-score"},
    "new": {"paired", "paired-recheck", "prior-control"},
    "previous": {"prior-platforms", "partial"},
}


def require(ok, where):
    if not ok:
        raise ValueError(f"Invalid audit data at {where}")


def records(path, expected):
    text = path.read_text(encoding="utf-8")  # portable across LF and CRLF checkouts
    require(hashlib.sha256(text.encode()).hexdigest() == expected, path.name)
    return list(csv.DictReader(io.StringIO(text)))


def flags(text):
    require(re.fullmatch(r"y[0-9a-f-]{50}", text), "annual flags")
    return {
        (year, metric)
        for year, digit in zip(YEARS, text[1:], strict=True)
        if digit != "-"
        for i, metric in enumerate(FIELDS)
        if int(digit, 16) & (1 << i)
    }


def series_scores(rows):
    scores = defaultdict(dict)
    for row in rows:
        key = row["site"], row["run"]
        field = row["metric"]
        require(field in FIELDS and field not in scores[key], (key, field))
        terms = [float(row[k]) for k in ("error_sum", "ref_L1", "error_squares", "ref_squares")]
        diff, scale, square, base = terms
        require(all(map(math.isfinite, terms)) and min(scale, base) > 0 and square >= 0, key)
        require(diff**2 <= 50 * square * (1 + 1e-14) and base <= scale**2 <= 50 * base * (1 + 1e-14), key)
        bias, nrmse = diff / scale, math.sqrt(square / base)
        scores[key][field] = (scale, base, bias, nrmse)
    for (site, run), data in scores.items():
        require(set(data) == set(FIELDS) and run in {"C108", "trial"}, (site, run))
        for field in FIELDS:
            require(data[field][:2] == scores.get((site, "C108"), {}).get(field, ())[:2], (site, run, field))
    return dict(scores)


def passes(data):
    return sum(max(abs(bias), nrmse) <= 0.001 for _, _, bias, nrmse in data.values())


def check_example(row, scores):
    record = json.loads((HERE / "pft14_315_event.json").read_text(encoding="utf-8"))
    example.event(record)
    require(row["site"] == record["site"] and int(row["step"]) == record["reader"], EXAMPLE)
    with (HERE / "pft14_315_deltas.csv").open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    results = example.annual(data, record["reference_norms"])
    for run in ("C108", "trial"):
        misses = {(int(r["year"]), r["metric"]) for r in data if abs(float(r[run + "_minus_F"])) > float(r["limit"])}
        require(misses == flags(row[run + "_flags"]), (EXAMPLE, run))
        for metric, (scale, base, bias, nrmse) in scores[EXAMPLE, run].items():
            norm = record["reference_norms"][metric]
            require((scale, base) == (norm["abs_sum"], norm["squares"]), metric)
            result = results["series"][metric][run]
            require((bias, nrmse) == (result["bias"], result["nrmse"]), (EXAMPLE, run, metric))


def check_site(row, scores):
    site = row["site"]
    require(re.fullmatch(r"[0-9]{3}\.0-[0-9]{3}\.0", site), site)
    group = row["comparison"]
    require(row["control"] in CONTROLS.get(group, ()), site)
    require(re.fullmatch(r"[0-9a-f]{64}", row["receipt_sha256"]), site)
    old = flags(row["C108_flags"])
    require("-" not in row["C108_flags"] and len(old) == int(row["original_out"]) > 0, site)
    first = min(old)[0]
    require(first == int(row["first_year"]), site)
    require("/".join(m for m in FIELDS if (first, m) in old) == row["first_fields"], site)
    require(passes(scores[site, "C108"]) == int(row["original_series_pass"]), site)
    require(row["classification"] == ("explained" if site == EXAMPLE else "open"), site)
    fields = ("recovered", "persistent", "new", "kept")
    if group == "none":
        blank = (*fields, "trial_flags", "changed", "step", "trial_record_sha256", "series_pass", "first_trial_out")
        require(all(not row[k] for k in blank) and int(row["untested"]) == len(old) and row["scored"] == "0", site)
        return Counter()
    require(re.fullmatch(r"[0-9a-f]{64}", row["trial_record_sha256"]), site)
    require(row["changed"] in {"water", "dry", "root", "node"} and 0 < int(row["step"]) <= 876000, site)
    event_year = 1961 + (int(row["step"]) - 1) // 17520
    if group == "new":
        require((row["control"] == "paired-recheck") == (row["changed"] == "root"), site)
        require((row["control"] == "prior-control") == (site == "193.0-079.0"), site)
    trial = flags(row["trial_flags"])
    covered = {y for y, f in zip(YEARS, row["trial_flags"][1:], strict=True) if f != "-"}
    if row["control"] == "partial":
        require(site == "085.0-105.0" and covered == set(range(2004, 2010)), site)
    else:
        require(covered == set(YEARS), site)
    both = {key for key in old if key[0] in covered}
    require(all(y >= event_year for y, _ in both ^ trial), (site, "pre-event"))
    n = 4 * len(covered)
    require(int(row["scored"]) == n and int(row["untested"]) == len(old - both), site)
    totals = (len(both - trial), len(both & trial), len(trial - both), n - len(both | trial))
    require(tuple(int(row[k]) for k in fields) == totals, (site, fields))
    require(row["first_trial_out"] == (str(min(trial)[0]) if trial else ""), site)
    require(row["series_pass"] == (str(passes(scores[site, "trial"])) if n == 200 else ""), site)
    return Counter(dict(zip(fields, totals, strict=True)))


def verify(rows, series):
    scores = series_scores(series)
    sites = {r["site"]: r for r in rows}
    require(len(sites) == len(rows) == 60 and EXAMPLE in sites, "site identities")
    expected = {(site, "C108") for site in sites} | {(s, "trial") for s, r in sites.items() if r["scored"] == "200"}
    require(set(scores) == expected and len(series) == 404, "complete series")
    check_example(sites[EXAMPLE], scores)
    result = Counter()
    for row in rows:
        counts = check_site(row, scores)
        if row["comparison"] == "new":
            result.update(counts)
    cohort = [r for r in rows if r["comparison"] == "new"]
    passes_after = [r for r in cohort if not r["first_trial_out"] and r["series_pass"] == "4"]
    require([r["site"] for r in passes_after] == [EXAMPLE], "annual and series decisions")
    require(len(cohort) == 38 and sum(result.values()) == 7600, "new trials")
    onset = Counter()
    for row in cohort:
        if not row["first_trial_out"]:
            onset["none"] += 1
            continue
        years = int(row["first_trial_out"]) - int(row["first_year"])
        onset["earlier" if years < 0 else "later" if years > 0 else "same"] += 1
    return {
        "sites": len(rows),
        "original_out_of_12000": sum(int(r["original_out"]) for r in rows),
        "control": Counter(r["control"] for r in rows),
        "series_recomputed": len(series),
        "new_trials": {
            "sites": len(cohort),
            "first_annual_failure": onset,
            "annual": result,
            "series_before": sum(int(r["original_series_pass"]) for r in cohort),
            "series_after": sum(int(r["series_pass"]) for r in cohort),
            "fully_explained": [r["site"] for r in passes_after],
        },
    }


if __name__ == "__main__":
    print(json.dumps(verify(*(records(HERE / name, pin) for name, pin in DIGESTS.items())), indent=2))
