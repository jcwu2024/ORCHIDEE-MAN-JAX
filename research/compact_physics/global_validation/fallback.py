"""Characterize gaps using only the independent physical tables.

The equal-station mean is descriptive, not an estimate of carbon over an
area. Leave gaps blank and keep timing of annual evidence explicit. No
inference about a subannual GPP sign follows from the sign of a mean.
"""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean, median

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import certify, evidence, inspection, ledger, oracle, synthesis
from . import inventory as inv


def later_years(slab, event):
    """Omit the entire event year, even if the event was on January 1."""
    verify([int(t["year"]) for t in slab] == list(oracle.YEARS) and event in oracle.YEARS, "incident date")
    years = {int(t["year"]): float(t["paper_mean_GPP"]) for t in slab if int(t["year"]) > event}
    verify(all(map(isfinite, years.values())), "non-finite GPP")
    pos = [y for y, v in years.items() if v > 0]
    return dict(
        later_years=len(years),
        first_positive_annual_GPP=min(pos, default=None),
        years_positive=len(pos) if years else None,
        years_negative=sum(v < 0 for v in years.values()) if years else None,
        highest_later_annual_GPP=max(years.values(), default=None),
        all_later_means_zero=all(x == 0 for x in years.values()) if years else None,
    )


def site(r, slab):
    s = r["site"]
    verify(
        len(slab) == 50
        and all(t["site"] == s and t["role"] == r["role"] and int(t["year"]) == y for y, t in zip(oracle.YEARS, slab)),
        "scope",
    )
    completed = r["status"] == "completed"
    stopped = r["status"] in ("physical_exit", "forcing_excluded")
    mean_changes = {}
    x = dict(
        site=s,
        role=r["role"],
        usda=r["usda"],
        status=r["status"],
        reason=r["first_reason"],
        observed=r["observed"],
        year=r["first_year"],
        day=r["first_day"],
        first_possible=r["from_k"],
        last_possible=r["to_k"],
        paper=r["paper_annual"],
        action=inspection.operating(r),
        full_fields=int(r["full_fields"]),
        full_v_paper=r["paper_full_annual"],
        full_positive_days_including_event=r["reference_remaining_positive_days"],
        raw_snow=bool(r["first_snow"]) and int(r["first_snow"]) > 0,
        raw_cold=bool(r["first_air"]) and int(r["first_air"]) > 0,
    )
    if stopped:
        verify(r["first_year"] and r["first_reason"], "missing event")
        x.update(later_years(slab, int(r["first_year"])))
    for k in synthesis.STOCK:
        f = float(slab[-1]["paper_end_" + k])
        x["paper_end_" + k] = f
        x["paper_increment_" + k] = float(slab[-1]["paper_growth_" + k])
        verify(isfinite(f), "end")
        if completed:
            v = float(slab[-1]["compact_end_" + k])
            verify(v == float(r["end_" + k]) and v - f == float(r["paper_end_delta_" + k]), "signed end")
            x["compact_end_" + k] = v
            # This is deliberately a comparison of changes in annual MEANS, not year-end growth.
            for start in (1961, 1995):
                i = start - 1961
                diffs = {
                    p: float(slab[-1][p + "_mean_" + k]) - float(slab[i][p + "_mean_" + k])
                    for p in ("compact", "paper")
                }
                stem = f"mean_change_{start}_2010_{k}"
                mean_changes[stem + "_paper"] = diffs["paper"]
                mean_changes[stem + "_compact"] = diffs["compact"]
                mean_changes[stem + "_delta"] = diffs["compact"] - diffs["paper"]
                mean_changes[stem + "_opposite"] = diffs["compact"] * diffs["paper"] < 0
    x["paper_mean_GPP_2010"] = float(slab[-1]["paper_mean_GPP"])
    x["paper_mean_NPP_2010"] = float(slab[-1]["paper_mean_NPP"])
    if completed:
        verify(bool(r["paper_annual"]), "missing gate")
        x.update(mean_changes)
    return x


def contrasts(label, group, population):
    verify(group and population, "empty cohort")
    row = dict(
        cohort=label,
        n=len(group),
        fraction=len(group) / len(population),
        no_current_full=sum(i["full_fields"] == 0 for i in group),
        paper_qualified_fallback=sum(i["action"] == "full_fallback" for i in group),
        later_observed=sum(bool(i.get("later_years")) for i in group),
        with_positive_annual_GPP=sum(bool(i.get("years_positive")) for i in group),
        only_zero_annual_GPP=sum(i.get("all_later_means_zero") is True for i in group),
        later_station_years=sum(i.get("later_years", 0) for i in group),
        later_positive_station_years=sum(i.get("years_positive") or 0 for i in group),
    )
    for k in synthesis.STOCK:
        f = [i["paper_end_" + k] for i in group]
        ref = fmean(i["paper_end_" + k] for i in population)
        row["paper_mean_" + k] = fmean(f)
        row["paper_median_" + k] = median(f)
        row["paper_max_" + k] = max(f)
        row["composition_shift_" + k] = fmean(f) - ref
        row["paper_share_" + k] = fmean(f) * len(f) / (ref * len(population)) if ref else None
        if all(i["status"] == "completed" for i in group):
            c = [i["compact_end_" + k] for i in group]
            row["compact_mean_" + k] = fmean(c)
            row["paired_difference_" + k] = fmean(a - b for a, b in zip(c, f))
            row["paired_mae_" + k] = fmean(abs(a - b) for a, b in zip(c, f))
            row["unmatched_difference_" + k] = fmean(c) - ref
            verify(
                abs(row["composition_shift_" + k] + row["paired_difference_" + k] - row["unmatched_difference_" + k])
                < 1e-10,
                "mean identity",
            )
    return row


def report(items):
    groups = defaultdict(list)
    for i in items:
        groups["population"].append(i)
        groups["status/" + i["status"]].append(i)
        if i["status"] == "completed":
            groups["annual/" + i["paper"]].append(i)
        elif i["status"] in ("physical_exit", "forcing_excluded"):
            groups["stopped"].append(i)
            reason = "snow_input" if i["status"] == "forcing_excluded" else i["reason"]
            verify(reason != "snow_input" or i["raw_snow"], "unscreened")
            groups["stop/" + reason].append(i)
    return [contrasts(name, group, items) for name, group in sorted(groups.items())]


def run(directory):
    manifest = json.loads((directory / "summary.json").read_bytes())
    verify(manifest["plan"] == inv.PLAN and not (manifest["train"] or manifest["release"]), "scope")

    def read(name):
        return inv.pinned(directory / name, manifest["files"][name])

    raw = read("stations-669.tsv")
    stations = certify.keyed(certify.table(raw))
    items = []
    for role in ledger.ROLES:
        for s, slab in inspection.stations(read(role + "-years.tsv.gz"), role).items():
            items.append(site(stations[s], slab))
    verify(len(items) == 669 and certify.keyed(items).keys() == stations.keys(), "union")
    items.sort(key=lambda i: i["site"])
    stops = [i for i in items if "later_years" in i]
    verify(
        len(stops) == sum(manifest["decisions"]["status"].get(k, 0) for k in ("forcing_excluded", "physical_exit")),
        "exit counts",
    )
    rows = report(items)
    changes = {}
    for k in synthesis.STOCK:
        for start in (1961, 1995):
            p = f"mean_change_{start}_2010_{k}"
            active = [i for i in items if p + "_delta" in i]
            worst = max(active, key=lambda i: abs(i[p + "_delta"]))
            changes[p] = dict(
                n=len(active),
                opposite=sum(i[p + "_opposite"] for i in active),
                max_abs_at=worst["site"],
                signed=worst[p + "_delta"],
                above_one=sum(abs(i[p + "_delta"]) > 1 for i in active),
            )
    files = {
        name: evidence.write_once(directory / (name + ".tsv"), ledger.table(values))
        for name, values in (("coverage-effects", rows), ("exit-context", stops), ("paper-context-669", items))
    }
    meta = dict(
        plan=inv.PLAN,
        parent=sha(raw),
        final=manifest["final"],
        training=False,
        release=False,
        annual_mean_change=changes,
        files=files,
    )
    print(evidence.write_once(directory / "coverage-effects.json", ledger.dump(meta)))
    for r in rows:
        print(
            r["cohort"],
            r["n"],
            r["later_observed"],
            r["with_positive_annual_GPP"],
            r["only_zero_annual_GPP"],
            r["paper_mean_AGB"],
            r["paper_mean_BGB"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
