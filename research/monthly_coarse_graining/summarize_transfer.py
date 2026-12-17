"""Separate historical-proxy contrasts from agreement with the paper's GPP means."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .audit_v6 import SITES, digest, require, write_csv
from .root_screen import YEARS
from .root_transfer import matched

CASES = ("hold", "month_mean", "daily", "flat", "block", "day_switch", "switch", "switch_flat")


def group_stats(months, label):
    """Pool before division, keeping zero-output periods in the numerator."""
    y = months["actual"]
    denom = y.sum()
    require(denom > 0, label)
    base = abs(months["daily"] - y)
    for state, ix in (
        ("all", np.ones(len(y), bool)),
        ("layer2", months["shallow"] == 1),
        ("other", months["shallow"] == 0),
    ):
        total = y[ix].sum()
        for name in CASES:
            d = months[name][ix] - y[ix]
            yield dict(
                panel=label,
                state=state,
                case=name,
                months=ix.sum(),
                gpp=total,
                gpp_share_pct=100 * total / denom,
                error_share_pct=100 * base[ix].sum() / base.sum() if base.sum() else None,
                monthly_pct=100 * abs(d).sum() / total if total else None,
                bias_pct=100 * d.sum() / total if total else None,
                daily_pct=100 * months[name + "_abs"][ix].sum() / total if total else None,
            )


def annual(months, paper, sources):
    for i, info in enumerate(sources):
        a = months[12 * i : 12 * (i + 1)]
        site, year = info["site"], info["year"]
        np.testing.assert_array_equal(a["month"], np.arange(1, 13))
        require(np.all(a["site"] == site) and np.all(a["year"] == year), "manifest alignment")
        mean = a["actual"].sum() / 365
        ref = paper[site, year]
        yield dict(
            site=site,
            year=year,
            shallow=a["year_shallow"][0],
            v6=mean,
            paper=ref,
            gap=mean - ref,
            passed=int(abs(mean - ref) <= 1e-5 + 1e-3 * abs(ref)),
            invalid=a["invalid"].sum(),
            invalid_gpp=a["invalid_gpp"].sum(),
            proxy_violation=info["max_mass_violation"],
            q_gap=info["checks"]["qsurf_end"],
            daily=abs(a["daily"] - a["actual"]).sum(),
            switch=abs(a["switch"] - a["actual"]).sum(),
        )


def run(args):
    base = args.input
    panel = base / "snapshots/states.csv"
    path = base / "pairs/months.csv"
    runfile = base / "pairs/run.json"
    info = json.loads(runfile.read_bytes())
    require(digest(panel.read_bytes()) == info["panel_sha256"], "panel sha")
    with panel.open(encoding="utf8") as f:
        screen = list(csv.DictReader(f))
    shallow = np.array([int(r["single"]) == 2 for r in screen]).reshape(535, 3)
    for i in range(535):
        block = screen[3 * i : 3 * i + 3]
        require(len({r["site"] for r in block}) == 1 and tuple(int(r["year"]) for r in block) == YEARS, "screen")
    expected = [(site, y) for site, a, b in matched(screen, SITES) for y in (a, b)]
    require(expected == [(r["site"], r["year"]) for r in info["sources"]], "paired selection")
    with args.paper.open(encoding="utf8") as f:
        paper = {(r["site"], int(r["year"])): float(r["GPP"]) for r in csv.DictReader(f)}
    m = np.genfromtxt(path, names=True, delimiter=",", encoding="utf8", dtype=None)
    require(len(m) == len(expected) * 12, "months")
    years = list(annual(m, paper, info["sources"]))
    valid = np.array([r["passed"] for r in years], bool)
    pairs = valid.reshape(-1, 2).all(1)
    diffs = np.array([r["switch"] - r["daily"] for r in years]).reshape(-1, 2).sum(1)
    records = []
    for i, (site, a, b) in enumerate(matched(screen, SITES)):
        records.append(dict(site=site, layer2_year=a, other_year=b, both_pass=int(pairs[i]), change=diffs[i]))
    scores = []
    summary = dict(
        sha={str(p): digest(p.read_bytes()) for p in (panel, path, runfile, args.paper)},
        layer2_year_end=dict(zip(map(str, YEARS), shallow.sum(0).tolist(), strict=True)),
        any_layer2=int(shallow.any(1).sum()),
        always_layer2=int(shallow.all(1).sum()),
        years=len(years),
        zero=sum(int(r["v6"] == 0) for r in years),
        passed=int(valid.sum()),
        incompatible=int(m["invalid"].sum()),
        incompatible_gpp=float(m["invalid_gpp"].sum()),
        q_over_1em10=sum(r["q_gap"] > 1e-10 for r in years),
        q_over_1em3=sum(r["q_gap"] > 1e-3 for r in years),
    )
    for label, ix in (("all", np.ones(len(valid), bool)), ("year_pass", valid), ("pair_pass", pairs.repeat(2))):
        scores.extend(group_stats(m[ix.repeat(12)], label))
        if label != "year_pass":
            d = diffs[ix[::2]]
            summary[label] = dict(
                sites=len(d),
                better=int((d < -1e-8).sum()),
                worse=int((d > 1e-8).sum()),
                tied=int((abs(d) <= 1e-8).sum()),
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "years.csv", years)
    write_csv(args.output / "sites.csv", records)
    write_csv(args.output / "scores.csv", scores)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print({k: v for k, v in summary.items() if k != "sha"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "paper", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
