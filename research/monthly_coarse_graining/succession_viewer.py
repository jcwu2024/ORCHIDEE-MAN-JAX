"""Build a portable read-only view of the compute node's paired tables. No model or local scoring."""

import argparse
import json
from pathlib import Path

from . import succession_release as release
from .delivery_capture import verify

SCOPES = ("pair", "D11", "F2", "F3")
ABS = release.measures.ERRORS
FIELDS = release.measures.FIELDS
DISPLAY = ("success", *FIELDS, *("median_" + field for field in FIELDS))
CHANGE = (
    "delta",
    "median",
    "improved",
    "tied",
    "worse",
    "top_site",
    "drop_top_delta",
    "drop_min_delta",
    "drop_max_delta",
    "share261",
    "drop261_delta",
)
SITE = ("soil", "block", "rejection", "first_clock", "missing", *FIELDS)


def key(row):
    base = row["scope"]
    if base.startswith("pair"):
        base += "/" + row["before"] + "_to_" + row["after"]
    return "/".join((base, row["reference"], row["mode"]))


def select(row, keys):
    return {k: row[k] for k in keys if row[k] != ""}


def collect(panels, records):
    """Bind displayed numbers to the official panel, not to any filter over the station list."""
    data = {}
    for p, panel in panels.items():
        if p.split("/")[0].removesuffix("-cross") in SCOPES:
            data[p] = dict(sites=panel["common"], refs=panel["refs"], models={}, changes={})
    for row in records["metrics"]:
        if (p := key(row)) in data:
            item = data[p]
            verify(row["model"] not in item["models"] and int(row["common"]) == len(item["sites"]), "metric scope")
            item["models"][row["model"]] = select(row, DISPLAY)
    choices = set()
    for row in records["changes"]:
        if (p := key(row)) in data:
            item = data[p]
            pair = row["before"] + "_to_" + row["after"]
            changes = item["changes"].setdefault(pair, {})
            verify(row["metric"] not in changes and int(row["common"]) == len(item["sites"]), "paired scope")
            changes[row["metric"]] = select(row, CHANGE)
            choices.add((row["scope"].removesuffix("-cross"), pair))
    for scope, pair in choices:
        before, after = pair.split("_to_")
        for mode in release.MODES:
            for ref in release.REFS:
                for suffix in ("", "-cross"):
                    p = scope + suffix + ("/" + pair if scope == "pair" else "") + "/" + ref + "/" + mode
                    item = data[p]
                    verify(
                        set(item["models"]) == set(panels[p]["names"])
                        and {before, after} <= set(item["models"])
                        and set(item["changes"][pair]) == set(ABS),
                        "incomplete display",
                    )
    stations = {}
    for row in records["stations"]:
        name = "/".join((row["reference"], row["mode"], row["model"]))
        sub = stations.setdefault(name, {})
        verify(row["site"] not in sub, "station duplicate")
        sub[row["site"]] = select(row, SITE)
    verify(all(set(v) == set(release.data.plan.DEV) for v in stations.values()), "development group")
    return dict(panels=data, choices=sorted(choices), stations=stations)


def render(box, dest):
    score, records = release.read(box)
    release.denominators(records, score["panels"])
    payload = collect(score["panels"], records)
    payload["score"] = release.pool.digest(box / "run.json")
    payload["job"] = score["runtime"]["job"]
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    marker = "__D12_DATA__"
    verify(template.count(marker) == 1, "template")
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    with dest.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(template.replace(marker, text))
    print(len(payload["choices"]), len(payload["panels"]), release.pool.digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.scores, args.out)
