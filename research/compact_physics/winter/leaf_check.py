"""Offline 249 boundary attribution. Never an integration or restart producer."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import Records, require
from . import annual, chain, longterm, paired, review, windows
from .records import WINTER, digest

PAIRED = "00f6c4aec9dc03dfeb8ab9c2750ae3dd8e2d7ad98021592ab8adacb4d6258895"
STOCK = "column.plant.carbon"
WATER = "column.fast.soil.soil."
NAMES = [*paired.PARTS, "tree_years", *(f"age_{i}_days" for i in range(1, 5)), *(f"fraction_{i}" for i in range(1, 5))]


def canopy(ages, fractions, optimum):
    """Fortran stomate_vmax.f90 341–354, *after* the class migration."""
    relative = ages / 730.0
    up = 0.3 + 0.7 * relative / 0.03
    down = 1.0 - 0.7 * (relative - 0.5) / 0.5
    efficiency = np.maximum(0.3, np.minimum(1.0, np.minimum(up, down)))
    return float((optimum * efficiency * fractions).sum())


def inspect(state, optimum):
    a = state[STOCK]
    require(a.shape == (21,) and np.isfinite(a).all(), "PFT14 boundary")
    ages = a[13:17]
    frac = a[17:]
    require((ages >= 0).all() and (frac >= 0).all() and abs(frac.sum() - 1) < 1e-8, "age classes")
    potential = canopy(ages, frac, optimum)
    residual = abs(potential - float(state["column.plant.vcmax"]))
    lai = float(state["column.plant.lai"])
    require(residual < 1e-10 and abs(a[0] * 0.0153 - lai) < 1e-10, "wrong canopy")
    relative = ages / 730.0
    branches = np.select([relative < 0.03, relative <= 0.5, relative < 1.0], [0, 1, 2], default=3)
    roots, us = (state[WATER + k] for k in ("roots", "us"))
    supply = float(state["column.fast.humrel"])
    require(roots.shape == us.shape == (11,) and abs(us.sum() - supply) < 1e-8, "root supply")
    return dict(
        k=int(state["column.clock"]),
        nodes=",".join(str(i + 1) for i in np.flatnonzero(roots > 0)),
        humrel=supply,
        altmax_m=float(np.ravel(state["altmax"])[1]),
        vcmax=float(state["column.plant.vcmax"]),
        lai=lai,
        branch="".join(map(str, branches)),
        vmax_audit_gap=residual,
    )


def local(a, b, optimum):
    """Vmax readout with fixed a fractions. No state mutation or trajectory splicing."""
    base = canopy(a[13:17], a[17:], optimum)

    def replace(v):
        ages = a[13:17].copy()
        ages[: len(v)] = v
        return canopy(ages, a[17:], optimum)

    require(replace(a[13:15]) == base == replace(a[13:17]), "identity")
    full = canopy(b[13:17], b[17:], optimum)
    return dict(
        age12_only=replace(b[13:15]) - base,
        ages_only=replace(b[13:17]) - base,
        fractions_after_ages=full - replace(b[13:17]),
        total=full - base,
    )


def endpoints(d):
    result = {}
    for j, last in enumerate(d["dec"]):
        for slot, state in (("first", annual.row(d["dawn"], j)), ("last", last)):
            result[1961 + j, slot] = dict(state, altmax=state["active.altmax"])
    return result


def source(run, audit):
    """Only the original two approved 249 stock archives, using authenticated year packets."""
    records = {}

    def observe(data, path, row, _):
        year = row["year"]
        for slot, key in (("first", "day1"), ("last", "final")):
            pin = row["first_sha" if slot == "first" else "final"]
            require(audit["annual_hashes"][str(year) + "-" + key] == pin, "year pin")
            state = annual.packet(data, path, row, key)
            records[year, slot] = chain.fields(state)

    m = run.meta["input"]
    data = run.archive
    if run.arm == "tail-natural":
        windows.nominal(data, run.decks[1], m["effective"], m["weather"], observer=observe)
    else:
        require(run.arm == "tail-plus", "unbound condition")
        selected = data.run(annual.ORIGINAL, annual.RESPONSE)
        windows.selected(data, selected, run.decks[1], m["weather"], observer=observe)
    return records


def compare(label, ref, out, optimum):
    expected = {(year, kind) for year in range(1961, 2011) for kind in ("first", "last")}
    require(ref.keys() == out.keys() == expected, "endpoint coverage")
    samples, extra = [], []
    for year, kind in sorted(ref):
        a, b = ref[year, kind], out[year, kind]
        v, w = inspect(a, optimum), inspect(b, optimum)
        k = (year - 1961) * 17520 + (48 if kind == "first" else 17520)
        require(v["k"] == w["k"] == k, "nonmatching source clock")
        common = dict(case=label, year=year, end=kind, clock=k)
        limit = 1e-8 + 1e-10 * abs(a[STOCK])
        delta = b[STOCK] - a[STOCK]
        bad = np.flatnonzero(abs(delta) > limit)
        for i in bad:
            extra.append(
                dict(
                    **common,
                    slot=int(i),
                    name=NAMES[i],
                    full=a[STOCK][i],
                    compact=b[STOCK][i],
                    error=delta[i],
                    limit=limit[i],
                )
            )
        samples.append(
            dict(
                **common,
                **{"full_" + key: x for key, x in v.items() if key != "k"},
                **{"compact_" + key: x for key, x in w.items() if key != "k"},
                **local(a[STOCK], b[STOCK], optimum),
                reverse_age12_only=local(b[STOCK], a[STOCK], optimum)["age12_only"],
                beyond=len(bad),
                peak_age_days=max(abs(delta[13:17])),
                peak_stock_gC_m2=max(abs(delta[:12])),
            )
        )
    return samples, extra


def examine(archive, *, observe=None):
    require(archive.folder == paired.ROOT, "untrusted records")
    old = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(old) == paired.OLD, "prefix manifest")
    index = json.loads(old)
    report = json.loads(archive.read(WINTER / "review-01/report.json", paired.REPORT))
    cold = json.loads(archive.read(WINTER / "paired-01/report.json", PAIRED))
    require(not cold["release"] and not report["release"], "research only")
    root, log, _ = paired.load_progress(archive, cold["evidence"], index)
    target = {}
    for year in range(1961, 2011):
        p = archive.packet(root / f"y-{year}.npz", log["years"][str(year)]["file"])
        for kind in ("first", "last"):
            prefix = kind + "."
            target[year, kind] = {k.removeprefix(prefix): v for k, v in p.items() if k.startswith(prefix)}
    labels = ("cross", "natural", "plus")
    names = [n for key in labels for n in (index["arms"][key]["case"], index["tails"][key])]
    names.extend(["response-sun-natural", "response-sun-plus"])
    runs = review.load(archive, dict(index, runs={k: index["runs"][k] for k in names}))
    cases, failures, overview = [], [], {}
    scores = report["contrasts"]["long"]
    for key in labels:
        tail = runs[index["tails"][key]]
        arm = runs[index["arms"][key]["case"]]
        data, _ = longterm.integrity(arm, tail)
        optimum = tail.meta["input"]["executed"]["VCMAX25"]
        require(arm.site == windows.SITE and optimum == 55.9375 * (1.1 if key == "plus" else 1), "site / Vcmax25")
        ref = target if key == "cross" else source(tail, scores[key]["native"])
        variants = {key: endpoints(data)}
        if key != "cross":
            aligned = runs["response-sun-" + key]
            require(aligned.meta["input"]["executed"] == tail.meta["input"]["executed"], "different parameters")
            last = aligned.read("years")
            variants["sun-" + key] = endpoints(
                dict(dawn=aligned.read("dawn"), dec=[longterm.endpoint(last, y) for y in range(1961, 2011)])
            )
        for name, values in variants.items():
            rows, out = compare(name, ref, values, optimum)
            if name == "cross":
                bad = {(r["year"], r["role"]): r["fields"] for r in cold["cold"]["failed"]}
            else:
                bad = {
                    (y, "first" if t == "january" else "last"): fields
                    for y, t, group, fields in scores[name]["native"]["failed_fields"]
                    if group == "column"
                }
            expected = {k: v[STOCK]["beyond"] for k, v in bad.items() if STOCK in v}
            observed = {(r["year"], r["end"]): r["beyond"] for r in rows if r["beyond"]}
            require(observed == expected, "not the original failures")
            if observe is not None:
                observe(name, ref, values)
            cases.extend(rows)
            failures.extend(out)
            overview[name] = dict(
                pairs=len(rows),
                over_plant=len(out),
                over_ages=sum(13 <= v["slot"] < 17 for v in out),
                other_column_values=sum(m["beyond"] for f in bad.values() for k, m in f.items() if k != STOCK),
                branches=sum(r["full_branch"] != r["compact_branch"] for r in rows),
                roots=sum(r["full_nodes"] != r["compact_nodes"] for r in rows),
                peak_age12_effect=max(max(abs(r[k]) for k in ("age12_only", "reverse_age12_only")) for r in rows),
                peak_vcmax=max(abs(r["full_vcmax"] - r["compact_vcmax"]) for r in rows),
                peak_age_days=max(r["peak_age_days"] for r in rows),
                peak_supply=max(abs(r["full_humrel"] - r["compact_humrel"]) for r in rows),
                peak_depth=max(abs(r["full_altmax_m"] - r["compact_altmax_m"]) for r in rows),
                reconstruction=max(max(r["compact_vmax_audit_gap"], r["full_vmax_audit_gap"]) for r in rows),
            )
    return (
        dict(
            paired=PAIRED,
            review=paired.REPORT,
            comparisons=overview,
            release=False,
            scope="Only the retained first-day and last-day exits. Initial/final weather and parameters follow paired-01 & review-01. No actual pre-turnover ages.",
            branch="0 rising, 1 plateau, 2 falling, 3 minimum. One digit per class in source order.",
            changes="Offline Vmax readout in micromol m-2 s-1. Full to Compact, fractions fixed before replacing ages. Reverse holds Compact fractions.",
        ),
        cases,
        failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    info, rows, selected = examine(Records(args.compact_outputs.resolve(strict=True)))
    report = review.encode(info)
    if args.write:
        require(re.fullmatch("leaf-[0-9]{2}", args.write), "folder")
        folder = paired.ROOT / WINTER / args.write
        require(folder.resolve() == folder and folder.parent.is_dir(), "target")
        folder.mkdir()
        with (folder / "report.json").open("xb") as f:
            f.write(report)
        for name, values in (("endpoints", rows), ("failed", selected)):
            with (folder / (name + ".tsv")).open("x", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(values[0]), delimiter="\t", lineterminator="\n")
                w.writeheader()
                w.writerows(values)
    print(digest(report), info["comparisons"], "release=False")


if __name__ == "__main__":
    main()
