"""Separate spatial composition, endpoint error and independent annual-state error.

1, 5 and 10 Mg dry mass/ha are descriptive reporting scales inherited
from the previous site census. They are not new accuracy criteria.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import baseline, inventory
from ..renewal import records
from . import decisions, metrics, verification
from .metrics import flag
from .route_audit import write_table


def stock_error(kind, stock, data, paper):
    """Use the full paper population for composition and paired sites for model error."""
    x, y = data.T
    delta = x - y
    return dict(
        group=kind,
        field=stock,
        reference_all=np.mean(paper),
        reference_here=y.mean(),
        composition=y.mean() - np.mean(paper),
        candidate=x.mean(),
        difference_all=x.mean() - np.mean(paper),
        **metrics.stats(delta),
        over1=int((abs(delta) > 1).sum()),
        over5=int((abs(delta) > 5).sum()),
        over10=int((abs(delta) > 10).sum()),
        opposite=int(np.count_nonzero(x * y < 0)),
        different_sign=int(np.count_nonzero(np.sign(x) != np.sign(y))),
    )


def endpoint(r, official):
    verify(official.shape == (2, 2) and np.isfinite(official).all(), "two paper endpoints")
    item = dict(
        site=r["site"],
        role=r["role"],
        paper=flag(r["paper"]),
        water=flag(r["strict_water"]),
        C108=flag(r["C108"]),
        first=r["first"],
        fields=r["first_fields"],
    )
    for i, f in enumerate(metrics.STOCK):
        ref = official[:, i]
        for kind, candidate, truth in (
            ("end", float(r[f + "_2010"]), ref[1]),
            ("g1", float(r[f + "_gain1"]), ref[1] - ref[0]),
        ):
            delta = candidate - truth
            verify(delta == float(r[f"paper_{kind}_{f}_final"]), "changed endpoint")
            item.update({f"{kind}_{f}_delta": delta, f"{kind}_{f}_paper": truth, f"{kind}_{f}": candidate})
    item["peak_end"] = max(abs(item["end_" + f + "_delta"]) for f in metrics.STOCK)
    item["peak_g1"] = max(abs(item["g1_" + f + "_delta"]) for f in metrics.STOCK)
    item["opposite"] = any(item["g1_" + f] * item["g1_" + f + "_paper"] < 0 for f in metrics.STOCK)
    item["marker"] = item["peak_end"] > 1 or item["peak_g1"] > 1 or item["opposite"]
    return item


def cohorts(rows, old, book):
    groups = defaultdict(list)
    for r in rows:
        key = r["site"]
        for k, include in dict(
            finished=True,
            paper=r["paper"],
            not_paper=not r["paper"],
            water=r["water"],
            paper_water=r["paper"] and r["water"],
            warn=not r["water"],
            old_complete=flag(old[key]["integrated"]),
            old_pass=old[key]["paper_annual"] == "True",
            old_exit=not flag(old[key]["integrated"]),
            compact_only=r["paper"] and not r["C108"],
            C108_only=r["C108"] and not r["paper"],
            neither=not r["C108"] and not r["paper"],
        ).items():
            if include:
                groups[k].append(r)
    series = np.stack([s[2] for s in book.values()])
    for name, group in groups.items():
        common = dict(
            any_end1=sum(r["peak_end"] > 1 for r in group),
            any_end5=sum(r["peak_end"] > 5 for r in group),
            any_end10=sum(r["peak_end"] > 10 for r in group),
            any_growth1=sum(r["peak_g1"] > 1 for r in group),
            any_opposite=sum(r["opposite"] for r in group),
            any_marker=sum(r["marker"] for r in group),
        )
        for i, f in enumerate(metrics.STOCK):
            for kind in ("end", "g1"):
                base = series[:, 1, i] if kind == "end" else series[:, 1, i] - series[:, 0, i]
                tag = kind + "_" + f
                values = np.array([(r[tag], r[tag + "_paper"]) for r in group])
                yield dict(**stock_error(name, tag, values, base), **common)


def boundary(pair):
    """Only state tolerances at the last and next *day* of the 1995/96 handoff. Root masks are separate."""
    s = pair["states"]
    beyond = {}
    for r in s["failed"]:
        key = r["year"], r["when"]
        verify(key not in beyond and key[1] in ("step", "jan", "dec"), "duplicate boundary")
        beyond[key] = sum(t["beyond"] for t in r["fields"].values())
    verify(sum(beyond.values()) == s["over"] and s["values"] == 47113, "boundary counts")
    a, b = beyond.get((1995, "dec"), 0), beyond.get((1996, "jan"), 0)
    return dict(
        site=pair["site"],
        role=pair["role"],
        platform=pair["platform"],
        first_weather=not pair["first_weather_differences"],
        matched=pair["matched"],
        daily=pair["checks"]["daily"],
        dec1995=a,
        jan1996=b,
        overlap=bool(a or b),
        all_time_over=s["over"],
        states_ok=pair["checks"]["annual"],
        root_mask_changes=s["mask"],
        zero_mismatch=pair["daily"]["zero_mismatch"],
    )


def annual(rows):
    """Aggregate actual years with one or more point exceedances, not sequence failures."""
    output = defaultdict(list)
    for r in rows:
        output[r["site"]].append(r)
    for site, obs in output.items():
        verify([int(x["year"]) for x in obs] == list(range(1961, 2011)), "annual order")
        years = [int(r["year"]) for r in obs if not all(flag(r[f + "_within"]) for f in metrics.METRICS)]
        ratios = np.array(
            [
                [abs(float(r[f + "_delta"])) / (1e-5 + 1e-3 * abs(float(r[f + "_paper"]))) for f in metrics.METRICS]
                for r in obs
            ]
        )
        i, j = np.unravel_index(ratios.argmax(), ratios.shape)
        yield (
            site,
            dict(
                n_years=len(years),
                last=years[-1] if years else None,
                last15=sum(y > 1995 for y in years),
                peak_ratio=ratios[i, j],
                peak_year=1961 + i,
                peak_field=metrics.METRICS[j],
            ),
        )


def run(check, pin, dest):
    ix = records.data(check / "index.json", pin)
    verify(ix["producer"] == verification.PRODUCER and not ix["release"] and ix["plan"] == inventory.PLAN, "version")
    base = check.parent.parent / "20261228-compact-669"
    book = baseline.oracles(base)
    old, _ = decisions.previous(base / "review/final")
    groups = {}
    rows = []
    for role in metrics.N:
        table, pairs = metrics.read(check / role, ix["groups"][role], role)
        verify(len(table["sites"]) == metrics.N[role], "group coverage")
        when = dict(annual(table["annual"]))
        physical = []
        for r in table["sites"]:
            k = r["site"]
            verify(book[k][0] == role and book[k][3] == flag(r["C108"]), "oracle identity")
            if flag(r["complete"]):
                q = dict(endpoint(r, book[k][2]), **when[k])
                verify(bool(q["n_years"]) == bool(q["first"]), "first exceedance")
                physical.append(q)
        if physical:
            groups[role] = physical
            rows.extend(physical)
        linked = [boundary(v) for v in pairs.values() if v["columns"] == 10]
        if linked:
            groups["handoff-" + role] = linked
    verify(len(rows) == len({r["site"] for r in rows}), "duplicate endpoints")
    groups["coverage"] = list(cohorts(rows, old, book))
    dest.mkdir()
    files = {k: dict(rows=len(v), sha=write_table(dest / (k + ".tsv"), v)) for k, v in groups.items()}
    return records.write(
        dest / "index.json",
        records.encode(
            dict(files=files, verification=pin, oracle=ix["annual"], producer=ix["producer"], release=False)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("check", type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(run(args.check.resolve(), args.pin, args.out.resolve()))
