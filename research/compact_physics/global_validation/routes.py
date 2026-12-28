"""A census of raw physical inputs. D9 roles select storage locations only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import verify

from . import inventory as inv


def when(k):
    if k is None:
        return {}
    verify(1 <= k <= 876000, "clock")
    y, r = divmod(k - 1, 17520)
    d, t = divmod(r, 48)
    return dict(year=1961 + y, day=d + 1, step=t + 1, clock=k)


def route(row, f):
    if "paper" not in row:
        return "input_issue"
    if "first_snow" in f or "first_air" in f:
        verify(not row["reuse"], "unexpected static event in reuse set")
        return "forcing_excluded"
    return "reuse" if row["reuse"] else "new"


def census(plan, weather):
    verify(set(plan["sites"]) == set(weather) and plan["candidate"] == inv.RC, "screen")
    rows = {}
    for s, row in plan["sites"].items():
        f = weather[s]
        a = row.get("paper", {})
        b = row.get("reuse") or {}
        c = row.get("reference") or {}
        kind = route(row, f)
        triggers = {k: f[k] for k in ("first_snow", "first_air") if k in f}
        first = min(triggers.values(), default=None)
        rows[s] = dict(
            site=s,
            role=row["isolation"],
            longitude=row["longitude"],
            latitude=row["latitude"],
            usda=row["njsc"],
            route=kind,
            history=b.get("campaign"),
            platform=b.get("host"),
            history_strict=b.get("passed"),
            full_source=c.get("full_source"),
            full_host=c.get("platform"),
            full_scientific_check=c.get("full_scientific_check"),
            raw_min_K=f["min_raw_K"],
            raw_mean_K=f["mean_raw_K"],
            rain_mm_yr=f["rain_mm_yr"],
            snow_mm_yr=f["snow_mm_yr"],
            first_snow=f.get("first_snow"),
            first_air=f.get("first_air"),
            entry_reason="+".join(k for k, v in triggers.items() if v == first),
            **{"entry_" + k: when(first).get(k) for k in ("year", "day", "step", "clock")},
            deck=a.get("deck"),
            paper_used=a.get("used_sha"),
            reference=c.get("full_pin"),
            history_pin=b.get("pin"),
            params=a.get("parameter_readback"),
            arjv=a.get("arjv"),
        )
    verify(Counter(r["route"] for r in rows.values()) == dict(reuse=21, new=602, forcing_excluded=46), "frozen roster")
    return rows


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def preview(batch):
    p = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    f = json.loads(inv.pinned(batch / "review/screen-01.json", inv.SCREEN))
    data = list(census(p, f).values())
    table(batch / "review/entry-669.tsv", data)
    for category in ("role", "usda", "full_host"):
        print(category, Counter((r[category], r["route"]) for r in data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    preview(p.parse_args().batch)
