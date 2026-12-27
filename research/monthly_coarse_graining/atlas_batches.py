"""Finite queues for D9. These group tasks by cost and origin, never repartition the spatial split."""

import argparse
from collections import Counter
from pathlib import Path

from . import atlas_archive as archive
from . import atlas_data as data
from . import atlas_fleet as fleet
from . import atlas_plan as plan
from . import atlas_remote as remote
from .delivery_capture import verify


def groups(root):
    b, rest, dev = fleet.recipe(root)
    pilot = ["287.0-087.0", "283.0-089.0"]
    new = [s for s in rest if s not in pilot]
    first = [s for s in remote.TRAIN if s in new]
    new = first + [s for s in new if s not in first]
    verify(len(new) == 291 and len(set(new)) == 291, "remaining scope")
    groups = {
        "pilot": pilot,
        "b01": b[:24],
        "b02": b[24:39],
        "b03": b[39:],
        "v01": dev[:12],
        "v02": dev[12:32],
        "v03": dev[32:52],
        "v04": dev[52:],
    }
    # A compact success occupies about 220 MiB with all integrity files; 16 is under 4 GiB.
    for i, start in enumerate(range(0, len(new), 16), 1):
        groups[f"t{i:02}"] = new[start : start + 16]
    names = [x for g in groups.values() for x in g]
    verify(len(names) == len(set(names)) == 422 and set(names) == set(b + rest + dev), "disjoint scope")
    for name, g in groups.items():
        verify(all((s in plan.DEV) == name.startswith("v") for s in g), "role")
    return groups


def finished(home, s):
    folder = home / "sites" / s
    for stage in fleet.STAGES:
        f = folder / (stage + "-01")
        if (f / "failure.json").is_file():
            return "failed-" + stage
        if not (f / "complete.json").is_file():
            return "pending-" + stage if f.exists() else "waiting-" + stage
        if stage == "physical" and s in plan.DEV:
            return "reference"
    return "index"


def run(a):
    data.active(a.root)
    mapping = groups(a.root)
    home = a.root / data.OUT
    if not a.batch:
        verify(not a.cpu and not a.archive, "batch required")
        for name, group in mapping.items():
            print(name, len(group), dict(Counter(finished(home, s) for s in group)))
        return
    verify(len(set(a.batch)) == len(a.batch) and all(b in mapping for b in a.batch), "batch code")
    a.site = [s for name in a.batch for s in mapping[name]]
    if a.archive:
        verify(not a.cpu and len(a.batch) == 1 and a.batch[0] != "pilot", "archive closed batches only")
        for s in a.site:
            status = finished(home, s)
            verify(status in ("index", "reference") or status.startswith("failed-"), "unfinished " + s)
        archive.publish(a.root, a.batch[0], [f"sites/{s}" for s in a.site])
    elif a.cpu:
        verify(a.cache, "compilation cache")
        print("batches", a.batch, len(a.site), flush=True)
        fleet.run(a)
    else:
        for s in a.site:
            print(s, plan.SITES[s], finished(home, s))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--batch", nargs="+")
    p.add_argument("--cpu", type=int, nargs="+")
    p.add_argument("--archive", action="store_true")
    run(p.parse_args())
