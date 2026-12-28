"""Post-process the physical census into decision and impact tables, without model integration.

Keep exact gates separate from magnitude displays. Historical C108 comparisons
are confined to training and development roles. The same-station full-JAX
subset is observational and must not be extrapolated to missing sites.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import certify, evidence, ledger, oracle, outliers, synthesis
from . import inventory as inv


def extent(y, authority):
    """Annual means, in the same order and with the same absolute + relative rule as the signed report."""
    x = np.asarray(y, dtype=float)
    f = np.asarray(authority, dtype=float)
    score = oracle.original_score(x, f)
    delta = x - f
    tol = 1e-5 + 1e-3 * abs(f)
    failed = abs(delta) > tol
    verify(int(failed.sum()) == 200 - score["annual"], "annual count")
    touched = failed.any(1)
    years = np.flatnonzero(touched)
    j, k = np.unravel_index(np.argmax(abs(delta) / tol), delta.shape)
    names = oracle.FIELDS
    return dict(
        passed=score["passed"],
        annual=score["annual"],
        series=score["series"],
        years_failed=int(touched.sum()),
        first=score["first"],
        first_fields=" ".join(np.array(names)[failed[years[0]]]) if len(years) else "",
        last=int(1961 + years[-1]) if len(years) else None,
        last15_years=int(touched[35:].sum()),
        above_2010=bool(touched[-1]),
        worst_year=int(1961 + j),
        worst_field=names[k],
        worst_ratio=float(abs(delta[j, k]) / tol[j, k]),
        worst_observed=float(x[j, k]),
        worst_reference=float(f[j, k]),
        limit=float(tol[j, k]),
    )


def stations(data, role):
    slabs = defaultdict(list)
    for y in certify.table(gzip.decompress(data)):
        verify(y["role"] == role, "isolation")
        slabs[y["site"]].append(y)
    return slabs


def annual_check(s, record, slab):
    verify([int(y["year"]) for y in slab] == list(oracle.YEARS), "chronology")
    rows = []

    def means(p):
        return [[y[p + "_mean_" + field] for field in oracle.FIELDS] for y in slab]

    target = means("paper")
    for tag, rule in (("compact", "paper_annual"), ("full", "paper_full_annual"), ("C108", "paper_C108")):
        source = means(tag)
        present = bool(source[0][0])
        verify(
            present == bool(record[rule]) and all(bool(x) == present for y in source for x in y), "coverage " + s + tag
        )
        if not present:
            continue
        verify(tag == "compact" or record["role"] != "test", "restricted historical source")
        rec = extent(source, target)
        verify(str(rec["passed"]) == record[rule], "annual source check " + s + tag)
        rows.append(dict(site=s, role=record["role"], model=tag, usda=record["usda"], **rec))
    return rows


def operating(r):
    if r["status"] not in certify.TYPES:
        return "pending"
    if r["status"] != "completed":
        return "full_fallback" if r["paper_full_annual"] == "True" else "isolate"
    if r["needs_driver_resolution"] == "True":
        return "resolve_inputs"
    if r["paper_annual"] == "False":
        return "review_annual"
    if r["simultaneous_strict"] == "True" and r["paper_full_annual"] == "True":
        return "strict_research"
    if r["simultaneous_d7"] == "True" and r["paper_full_annual"] == "True":
        return "D7_research"
    if r["full_fields"] == "0":
        return "annual_only"
    if r["use"] == "paper_and_partial":
        return "annual_and_six"
    return "compare_conflict"


def route(r):
    """No substitution, training authorization or automatic fallback."""
    action = operating(r)
    if r["full_fields"] == "0":
        need = "missing_current_full"
    elif r["full_fields"] == "6":
        need = "complete_ten_fields"
    elif r["needs_driver_resolution"] == "True":
        need = "align_driver_first"
    elif r["paper_full_annual"] == "False":
        need = "full_fortran_conflict"
    else:
        need = "full_available"
    return dict(
        site=r["site"],
        role=r["role"],
        action=action,
        ancillary_input_review=r.get("cross_platform_review"),
        reference=need,
        half_hour_certificate=False,
        old_reader=r["reader_evidence"],
        batch_eligible=False,
        prior_site_label=r["old_train"],
        status=r["status"],
        event=r["first_reason"],
        paper=r["paper_annual"],
        native_paper=r["paper_full_annual"],
        raw_numeric=r["pairs"],
        matched=r["simultaneous_strict"],
        sign_gpp=r["sign_flips"],
        d7=r["simultaneous_d7"],
        end_delta_AGB=r.get("paper_end_delta_AGB"),
        end_delta_BGB=r.get("paper_end_delta_BGB"),
        flags=" ".join(outliers.flag(r)),
    )


def adverse(r):
    """Magnitude flags are descriptive. Keep every signed change, including near-zero sign changes."""
    if r["integrated"] != "True":
        return []
    output = []
    keys = (
        ("paper", "end", "paper_end_delta_"),
        ("paper", "growth2010", "paper_increment2010_delta_"),
        ("full", "end", "current_end_"),
        ("full", "net15", "current_net15_"),
        ("full", "peak_annual", "current_peak_inc_"),
        ("full", "growth2010", "current_inc2010_"),
        ("full", "peak_5y", "current_growth5_peak_"),
        ("full", "net49", "current_net49_"),
        ("C108", "end", "old_end_"),
        ("C108", "net15", "old_net15_"),
        ("C108", "peak_annual", "old_peak_inc_"),
    )
    for ref, measurement, pre in keys:
        for k in synthesis.STOCK:
            if not r.get(pre + k):
                continue
            flip = ""
            if ref == "paper" and measurement == "growth2010":
                flip = r["paper_growth_sign_flipped_" + k]
            if ref == "full" and measurement == "net15":
                flip = r["current_net15_flipped_" + k]
            x = float(r[pre + k])
            if abs(x) <= 1 and flip != "True":
                continue
            output.append(
                dict(
                    site=r["site"],
                    role=r["role"],
                    usda=r["usda"],
                    reference=ref,
                    metric=measurement,
                    stock=k,
                    value=x,
                    absolute=abs(x),
                    exceeds_1=abs(x) > 1,
                    exceeds_5=abs(x) > 5,
                    exceeds_10=abs(x) > 10,
                    sign_change=flip,
                    paper=r["paper_annual"],
                    action=operating(r),
                )
            )
    return output


def group_stats(rows, annual):
    done = [r for r in rows if r["integrated"] == "True"]
    prev = [s for s in done if s["paper_C108"]]
    fails = [r for r in done if r["paper_annual"] == "False"]
    causes = Counter(r["first_reason"] for r in rows if r["first_reason"])
    result = outliers.estimate(rows)
    result.update(
        old_available=len(prev),
        old_only_fail=sum(s["paper_C108"] == "False" and s["paper_annual"] == "True" for s in prev),
        new_only_fail=sum(s["paper_C108"] == "True" and s["paper_annual"] == "False" for s in prev),
        both_fail=sum(s["paper_C108"] == s["paper_annual"] == "False" for s in prev),
        within_1961_95=sum(
            annual[r["site"]]["first"] is not None and annual[r["site"]]["first"] <= 1995 for r in fails
        ),
        any_last15=sum(annual[r["site"]]["last15_years"] > 0 for r in fails),
        points_failed=sum(200 - int(r["paper_points"]) for r in fails),
        series_failed=sum(4 - int(r["paper_series"]) for r in fails),
        annual_only_missed=sum(int(r["paper_series"]) == 4 for r in fails),
        end_gt5=sum(any(abs(float(r["paper_end_delta_" + k])) > 5 for k in synthesis.STOCK) for r in done),
        end_gt10=sum(any(abs(float(r["paper_end_delta_" + k])) > 10 for k in synthesis.STOCK) for r in done),
        full_ready_if_stopped=sum(operating(r) == "full_fallback" for r in rows),
        other_exit=sum(r["status"] == "physical_exit" for r in rows)
        - sum(causes[k] for k in ("leaf_floor", "soil_at_or_below_zero", "soil_balance")),
    )
    return result


def stratify(rows, annual):
    """Prespecified display bands only, no selection, interpolation or fitting."""
    groups = {
        "all": lambda r: "all",
        "usda": lambda r: r["usda"],
        "isolation": lambda r: r["role"],
        "abs_latitude": lambda r: (
            "0-9" if abs(int(r["latitude"])) < 10 else "10-19" if abs(int(r["latitude"])) < 20 else "20+"
        ),
        "longitude": lambda r: str((int(r["longitude"]) + 180) // 60 * 60 - 180),
        "rain_annual_mm": lambda r: (
            str(int(float(r["rain_mm_yr"]) // 500) * 500) if float(r["rain_mm_yr"]) < 3000 else "3000+"
        ),
        "rollup_texture": lambda r: "1/2" if r["usda"] in ("1", "2") else "other",
        "research": operating,
        "history": lambda r: r["old_train"] or None,
        "gpp": lambda r: ("negative" if int(r["neg"]) else "nonnegative") if r["neg"] else None,
        "no_daylight_supply": dry_band,
        "texture_and_supply": lambda r: (r["usda"] + "/" + dry_band(r)) if r["dry_days"] else None,
        "thermal_band": lambda r: r["warm_or_transition"] or None,
        "jan_checks": lambda r: (r["platforms"] + "/" + r["same_jan_forcing"]) if r["full_strict"] else None,
    }
    for name, extract in groups.items():
        sets = defaultdict(list)
        for r in rows:
            value = extract(r)
            if value is not None:
                sets[value].append(r)
        for key, subset in sorted(sets.items()):
            yield dict(group=name, level=key, **group_stats(subset, annual))


def dry_band(r):
    if not r["dry_days"]:
        return None
    x = int(r["dry_days"])
    return (
        "0" if x == 0 else "1-365" if x <= 365 else "366-1825" if x <= 1825 else "1826-3650" if x <= 3650 else "3651+"
    )


def pair_sets(batch, by):
    d = batch / "review/pairs-02"
    log = json.loads(inv.pinned(d / "events.json", certify.MATCHED))
    p = certify.table(inv.pinned(d / "paired.tsv", log["files"]["paired.tsv"]))
    verify(len(p) == 58 and all(by[t["site"]]["pairs"] == t["paired"] for t in p), "pair map")
    groups = defaultdict(list)
    for t in p:
        r = by[t["site"]]
        if t["n"] == "6":
            groups["six_only"].append(t)
            continue
        verify(t["n"] == "10" and bool(r["full_strict"]), "ten fields")
        groups["all_ten"].append(t)
        groups["aligned" if r["same_input_pair"] == "True" else "first_day_diff"].append(t)
        if r["cross_platform_review"] == "True":
            groups["other_input_archive_available"].append(t)
        else:
            groups["same_OS_or_reused_weather"].append(t)
        if r["compact_host"] == r["full_host"]:
            groups["same_OS"].append(t)
        else:
            groups["cross_OS"].append(t)
        if r["same_input_pair"] == "True":
            groups["aligned_" + t["paired"]].append(t)
        groups["platform_" + r["platforms"]].append(t)
    metrics = []
    for key, subset in groups.items():
        x = [by[t["site"]] for t in subset]
        ten = key != "six_only"

        def add(k):
            return sum(int(t[k]) for t in subset)

        def cross(t):
            return any(
                int(t[k]) for k in ("dec_at_handoff", "jan_at_handoff", "phase_dec_at_handoff", "phase_jan_at_handoff")
            )

        metrics.append(
            dict(
                cohort=key,
                stations=len(x),
                exposure_days=len(x) * 18250,
                annual_ends=len(x) * 50,
                compared_increments_per_organ=len(x) * 49,
                output_strict=sum(r["full_strict"] == "True" for r in x) if ten else None,
                inputs_and_strict=sum(r["simultaneous_strict"] == "True" for r in x) if ten else None,
                inputs_and_d7=sum(r["simultaneous_d7"] == "True" for r in x) if ten else None,
                daily_pass=sum(r["daily_ok"] == "True" for r in x),
                error_days=add("lost_gate"),
                state_values=add("samples"),
                state_excess=add("beyond"),
                boundary_pass=sum(t["beyond"] == "0" for t in subset),
                handoff_fail=sum(cross(t) for t in subset) if ten else None,
                sign_days=add("sign"),
                zero_mismatches=add("zero"),
                zero_and_maintenance=add("zero_maintenance"),
                trials_zero=add("zero_compact_only"),
                references_zero=add("zero_full_only"),
                stations_with_zero_events=sum(int(t["zero"]) > 0 for t in subset),
                daily_before_first_zero=sum(
                    int(t["first_daily"]) < int(t["first_zero"]) for t in subset if t["first_zero"]
                ),
                compact_v_paper=sum(r["paper_annual"] == "True" for r in x),
                full_v_paper=sum(r["paper_full_annual"] == "True" for r in x),
                **{
                    k: sum(int(r[k]) for r in x)
                    for k in (
                        "daily_over_GPP",
                        "daily_over_NPP",
                        "current_annual_flips_AGB",
                        "current_annual_flips_BGB",
                    )
                },
                **{
                    k: sum(r[k] == "True" for r in x)
                    for k in ("current_net15_flipped_AGB", "current_net15_flipped_BGB")
                },
            )
        )
    return metrics


def run(batch, source, dest):
    h = json.loads((source / "summary.json").read_bytes())
    raw = inv.pinned(source / "stations-669.tsv", h["files"]["stations-669.tsv"])
    by = certify.keyed(certify.table(raw))
    verify(h["plan"] == inv.PLAN and not (h["train"] or h["release"]) and len(by) == 669, "scope")
    sites = list(by.values())
    recap = []
    seen = set()
    for role in ledger.ROLES:
        path = role + "-years.tsv.gz"
        for s, chunk in stations(inv.pinned(source / path, h["files"][path]), role).items():
            verify(s not in seen and role == by[s]["role"], "wrong role")
            seen.add(s)
            recap.extend(annual_check(s, by[s], chunk))
    verify(seen == by.keys(), "all sites")
    comps = certify.keyed([x for x in recap if x["model"] == "compact"])
    groups = list(stratify(sites, comps))
    table = [route(r) for r in sites]
    pole = [x for r in sites for x in adverse(r)]
    pairs = pair_sets(batch, by)
    events = [s for s in comps.values() if not s["passed"]]
    available = [r for r in sites if r["integrated"] == "True"]
    counts = Counter(t["action"] for t in table)
    dynamic = Counter((r["first_reason"] or "unresolved") for r in sites if r["status"] == "physical_exit")
    verify(
        len(comps) == h["decisions"]["paper_compared"]
        and sum(t["model"] == "full" for t in recap) == 65
        and sum(t["model"] == "C108" for t in recap) == 519,
        "sources",
    )
    decisions = dict(
        action=dict(counts),
        hands_off=sum(x["role"] == "test" for x in table),
        reference=dict(Counter(t["reference"] for t in table)),
        failures=dict(dynamic),
        first_field=dict(Counter(x["first_fields"] or "series_only" for x in events)),
        worst_field=dict(Counter(x["worst_field"] for x in events)),
        failed_sites=len(events),
        total_annual_years=50 * len(comps),
        failed_years=sum(r["years_failed"] for r in events),
        first_year=synthesis.quantiles([x["first"] for x in events if x["first"]]),
        by_year_differences=synthesis.quantiles([x["years_failed"] for x in events]),
        totals=groups[0],
        directions={},
        sizes={},
    )
    for k in synthesis.STOCK:
        flip = [r for r in available if r["paper_growth_sign_flipped_" + k] == "True"]
        decisions["directions"][k] = dict(
            n=len(flip),
            sites=[r["site"] for r in flip],
            largest_change=max((abs(float(r["paper_increment2010_delta_" + k])) for r in flip), default=None),
        )
    for ref, metric in sorted({(x["reference"], x["metric"]) for x in pole}):
        t = [r for r in pole if (r["reference"], r["metric"]) == (ref, metric)]
        decisions["sizes"][ref + "_" + metric] = {
            str(limit): len({r["site"] for r in t if r["absolute"] > limit}) for limit in (1, 5, 10)
        }
    dest.mkdir(exist_ok=True)
    files = {}
    for name, data in (
        ("annual-errors", recap),
        ("strata", groups),
        ("routes-669", table),
        ("effects-ranked", sorted(pole, key=lambda x: (x["reference"], x["metric"], -x["absolute"]))),
        ("pair-cohorts", pairs),
    ):
        files[name] = evidence.write_once(dest / (name + ".tsv"), ledger.table(data))
    log = dict(
        plan=inv.PLAN,
        paired=certify.MATCHED,
        source=sha(raw),
        final=h["final"],
        files=files,
        registration=False,
        training=False,
        metrics=decisions,
    )
    print(evidence.write_once(dest / "findings.json", ledger.dump(log)))
    print(counts, decisions["worst_field"], decisions["sizes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "source", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.batch, a.source, a.dest)
