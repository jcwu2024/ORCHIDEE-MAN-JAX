"""Independent cross-check on published, clock-verified native reconstructions.

Keep these 1961–2008 Fortran reconstructions apart from the original two
restart years. Never infer a missing endpoint from a mean, bound or journal.
No access to native dumps, held roles or any network targets is needed.
"""

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import certify, evidence, inspection, ledger, synthesis
from . import inventory as inv

SCREEN = Path("outputs/reviews/main-physics-20261228/unresolved-68-and-reference/screen/verified-rebuilt-endpoints.csv")
PIN = "c591ea39dda081ebc5449a69655e4787bd55628bb82066dc12efb71f0cd7dbd0"
HORIZONS = (1, 5, 15, 49)


def rebuilt(records, allowed):
    points = {}
    for r in records:
        s = r["site"]
        verify(s in allowed and allowed[s] in ("train", "dev"), "unauthorized")
        y, k = int(r["year"]), r["metric"]
        key = s, y, k
        verify(1961 <= y <= 2008 and k in synthesis.STOCK and key not in points, "reconstruction key")
        f, j = float(r["F_observed"]), float(r["J"])
        verify(
            isfinite(f)
            and isfinite(j)
            and float(r["F_lo"]) <= f <= float(r["F_hi"])
            and j - f == float(r["delta"])
            and r["source"],
            "reconstruction values",
        )
        points[key] = dict(value=f, c108=j, source=r["source"])
    verify(
        {(s, y) for s, y, k in points if k == "AGB"} == {(s, y) for s, y, k in points if k == "BGB"},
        "incomplete organ pair",
    )
    return points


def endpoints(r, slab, measured):
    s = r["site"]
    verify(r["role"] in ("train", "dev") and len(slab) == 50, "role or shape")
    sites = {}
    for i, t in enumerate(slab):
        year = i + 1961
        verify(
            int(t["year"]) == year and int(t["clock"]) == (i + 1) * 17520 and t["site"] == s and t["role"] == r["role"],
            "clock",
        )
        if year < 2009 and (s, year, "AGB") not in measured:
            continue
        for k in synthesis.STOCK:
            key = s, year, k
            historic = float(t["C108_end_" + k])
            if year < 2009:
                x = measured[key]
                verify(x["c108"] == historic and not t["paper_end_" + k], "historical control")
                f = x["value"]
                origin = x["source"]
                tag = "reconstructed"
            else:
                f = float(t["paper_end_" + k])
                origin = "oracles/verified.json"
                tag = "original"
            z = dict(
                site=s,
                role=r["role"],
                year=year,
                k=int(t["clock"]),
                stock=k,
                origin=tag,
                source=origin,
                reference=f,
                C108=historic,
                C108_delta=historic - f,
                status=r["status"],
                annual_gate=r["paper_annual"],
            )
            for p, condition in (("compact", r["integrated"] == "True"), ("full", bool(r["full_source"]))):
                a = t[p + "_end_" + k]
                verify(bool(a) == condition, "missing stock")
                z[p] = float(a) if a else None
                z[p + "_delta"] = float(a) - f if a else None
            sites[year, k] = z
    return sites


def growth(points):
    out = []
    for (y, k), t in sorted(points.items()):
        for length in HORIZONS:
            if (y - length, k) not in points:
                continue
            b = points[y - length, k]
            verify((b["site"], b["stock"], b["year"]) == (t["site"], k, y - length), "different endpoints")
            origin = b["origin"] + "-" + t["origin"]
            ref = t["reference"] - b["reference"]
            z = dict(
                site=t["site"],
                role=t["role"],
                status=t["status"],
                stock=k,
                years=length,
                start=y - length,
                stop=y,
                origin=origin,
                reference=ref,
                annual_gate=t["annual_gate"],
            )
            for name in ("C108", "compact", "full"):
                verify((b[name] is None) == (t[name] is None), "missing endpoint")
                if b[name] is None:
                    continue
                value = t[name] - b[name]
                z[name] = value
                z[name + "_delta"] = value - ref
                z[name + "_opposite"] = value * ref < 0
                verify(abs((t[name + "_delta"] - b[name + "_delta"]) - z[name + "_delta"]) < 1e-10, "net identity")
            out.append(z)
    return out


def describe(rows):
    result = []
    for years in HORIZONS:
        for k in synthesis.STOCK:
            subset = [r for r in rows if r["stock"] == k and r["years"] == years and "compact" in r]
            for label in sorted({"all"} | {r["origin"] for r in subset}):
                group = [r for r in subset if r["origin"] == label or label == "all"]
                if not group:
                    continue
                worst = max(group, key=lambda r: abs(r["compact_delta"]))
                result.append(
                    dict(
                        stock=k,
                        origin=label,
                        years=years,
                        sites=len({r["site"] for r in group}),
                        intervals=len(group),
                        opposite=sum(r["compact_opposite"] for r in group),
                        above_1=sum(abs(r["compact_delta"]) > 1 for r in group),
                        max_at=worst["site"],
                        max_to=worst["stop"],
                        peak_signed=worst["compact_delta"],
                        max_ref=worst["reference"],
                        max_trial=worst["compact"],
                        include_full=sum("full" in r for r in group),
                    )
                )
    return result


def run(root, directory):
    manifest = json.loads((directory / "summary.json").read_bytes())
    verify(manifest["plan"] == inv.PLAN and not (manifest["train"] or manifest["release"]), "scope")

    def read(name):
        return inv.pinned(directory / name, manifest["files"][name])

    raw = read("stations-669.tsv")
    by = certify.keyed(certify.table(raw))
    data = inv.pinned(root / SCREEN, PIN)
    anchor = rebuilt(csv.DictReader(data.decode("utf-8-sig").splitlines()), {s: r["role"] for s, r in by.items()})
    keys = {s for s, _, _ in anchor}
    verify(
        len(anchor) == 610 and len(keys) == 20 and Counter(by[s]["role"] for s in keys) == {"train": 18, "dev": 2},
        "anchor count",
    )
    annual = []
    rates = []
    for role in ("train", "dev"):
        for s, slab in inspection.stations(read(role + "-years.tsv.gz"), role).items():
            if s not in keys:
                continue
            points = endpoints(by[s], slab, anchor)
            annual.extend(points.values())
            rates.extend(growth(points))
    verify(len(annual) == 690 and sum(x["origin"] == "original-original" for x in rates) == 40, "endpoint union")
    summary = describe(rates)
    files = {
        k: evidence.write_once(directory / (k + ".tsv"), ledger.table(rows))
        for k, rows in (("rebuilt-ends", annual), ("rebuilt-net", rates), ("rebuilt-windows", summary))
    }
    q = dict(
        input=PIN,
        source=SCREEN.as_posix(),
        plan=inv.PLAN,
        parent=sha(raw),
        final=manifest["final"],
        sites=len(keys),
        status=dict(Counter(by[s]["status"] for s in keys)),
        rebuilt_years=len(anchor) // 2,
        paired_rebuilt_years=sum(r["origin"] == "reconstructed" and r["compact"] is not None for r in annual) // 2,
        files=files,
        training=False,
        release=False,
    )
    print(evidence.write_once(directory / "rebuilt.json", ledger.dump(q)), q["status"], q["paired_rebuilt_years"])
    print(*[i for i in summary if i["origin"] == "all"], sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    run(a.root, a.directory)
