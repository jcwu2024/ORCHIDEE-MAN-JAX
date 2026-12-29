"""Offline D13 reader. Display the frozen site summaries, never re-run a forecast or select a checkpoint."""

import argparse
import json
from pathlib import Path

from . import replicate_tables as tb
from .delivery_capture import verify
from .succession_viewer import CHANGE, DISPLAY, SITE, select

SCOPES = ("long43", "initF3", "initCurve", "pair")


def collect(doc, rows):
    panels = {}
    comparisons = set()
    stations = {}
    for r in rows["stations"]:
        key = "/".join((r["reference"], r["mode"], r["model"]))
        sites = stations.setdefault(key, {})
        verify(r["site"] not in sites, "duplicate station")
        sites[r["site"]] = select(r, SITE)
    verify(all(set(v) == set(tb.data.plan.DEV) for v in stations.values()), "station rows")
    for r in rows["changes"]:
        scope = r["scope"]
        verify(scope in SCOPES, "invalid view")
        pair = r["before"] + "_to_" + r["after"]
        comparisons.add((scope, pair))
        key = "/".join((r["reference"], r["mode"], "both" if int(r["both"]) else "own", scope))
        if scope == "pair":
            key += "/" + pair
        p = doc["panels"][key]
        panel = panels.setdefault(key, dict(models={}, changes={}, common=p["common"]))
        verify(len(panel["common"]) == int(r["n"]), "scope size")
        changes = panel["changes"].setdefault(pair, {})
        verify(r["metric"] not in changes, "metric duplicate")
        changes[r["metric"]] = select(r, CHANGE)
    for r in rows["metrics"]:
        scope = r["scope"]
        if scope not in SCOPES:
            continue
        key = "/".join((r["reference"], r["mode"], "both" if int(r["both"]) else "own", scope))
        if scope == "pair":
            order = [r["model"], r["against"]]
            names = [key + "/" + "_to_".join(seq) for seq in (order, order[::-1])]
            (key,) = [k for k in names if k in panels]
        v = panels[key]
        verify(r["model"] not in v["models"] and len(v["common"]) == int(r["n"]), "ambiguous mean")
        v["models"][r["model"]] = select(r, DISPLAY)
    for key, r in panels.items():
        verify(set(r["models"]) == set(doc["panels"][key]["models"]), "endpoint missing")
        for pair, d in r["changes"].items():
            verify(set(pair.split("_to_")) <= r["models"].keys() and set(d) == set(tb.score.ERRORS), "incomplete pair")
    expected = len(comparisons) * len(tb.REFS) * len(tb.GATES) * 2
    verify(sum(len(p["changes"]) for p in panels.values()) == expected, "view count")
    return dict(panels=panels, stations=stations, choices=sorted(comparisons), watch=tb.WATCH)


def run(summary, out):
    doc, rows = tb.read_summary(summary, "metrics", "changes", "stations")
    verify(not doc["partial"], "requires all results")
    payload = collect(doc, rows)
    payload.update(
        receipt=tb.pool.digest(summary / "summary.json"),
        jobs=sorted({j for p in doc["packages"].values() for j in p["jobs"]}),
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    marker = "__D13_DATA__"
    verify(template.count(marker) == 1, "template")
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    with out.open("x", encoding="utf8", newline="\n") as f:
        f.write(template.replace(marker, raw))
    print(len(payload["choices"]), len(payload["panels"]), out.stat().st_size, tb.pool.digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.summary, a.out)
