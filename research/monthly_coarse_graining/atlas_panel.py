"""Freeze a rolling D9 panel from released training data only. No read of model scores."""

import argparse
from collections import Counter
from pathlib import Path

from . import atlas_data as data
from . import atlas_plan as plan
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def decisions(root):
    control, excluded, passing = {}, {}, {}
    for path in sorted((root / data.OUT / "assess").glob("*/complete.json")):
        r, token = store.sealed(path.parent)
        s, cls = r["site"], r["njsc"]
        verify(
            s in plan.TRAIN
            and s not in control
            and cls == plan.SITES[s]
            and r["protocol"] == plan.PROTOCOL
            and r["physics"] == plan.meta.TREE
            and r["through"] == 2010,
            "ambiguous or mismatched reassessment",
        )
        control[s] = dict(permit_dir=path.parent.name, permit=token)
        if r["method_pass"]:
            passing.setdefault(cls, control[s])
        else:
            excluded[s] = "failed nominal comparison"
    return control, excluded, passing


def assemble(root, exclude):
    data.active(root)
    control, excluded, passing = decisions(root)
    evidence, counts, selected = {}, Counter(), {}
    if exclude:
        plan.fit_only(list(exclude))
    for s in sorted(plan.TRAIN):
        if s in exclude:
            excluded[s] = exclude[s]
        elif s in {*plan.meta.LATE, *plan.meta.KNOWN, plan.meta.COLD}:
            excluded[s] = "known quarantined"
        elif not (root / data.OUT / "sites" / s / "index-01/complete.json").is_file():
            excluded[s] = "no sealed index"
        if s in excluded:
            continue
        r, token = data.index(root, s)
        cls = plan.SITES[s]
        verify(r["eligible"] and r["njsc"] == cls and r["split"] == plan.SPLIT_SHA, "training eligibility")
        item = dict(index="index-01", pin=token, batch=r["batch"])
        if cls in (1, 4):
            if cls not in passing:
                excluded[s] = "awaiting representative"
                continue
            item.update(passing[cls])
        selected[s] = item
        evidence[s] = r["category"]
        counts[cls] += 1
    verify(set(selected).isdisjoint(excluded) and set(selected) | set(excluded) == set(plan.TRAIN), "accounting")
    plan.fit_only(list(selected))
    return dict(
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        split=plan.SPLIT_SHA,
        sites=selected,
        excluded=excluded,
        evidence=evidence,
        assess=control,
        soil=dict(counts),
        reason=dict(Counter(excluded.values())),
    )


def freeze(root, label, exclude):
    data.active(root)
    verify(label.isascii() and label.replace("-", "").isalnum(), "panel name")
    path = root / data.OUT / "panels" / (label + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    verify(not path.exists(), "occupied")
    report = assemble(root, exclude)
    write(path, report)
    print(path, plan.meta.sha(path.read_bytes()), len(report["sites"]), report["soil"], report["reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--quarantine", nargs=2, action="append", default=[], metavar=("SITE", "EVIDENCE"))
    a = parser.parse_args()
    verify(all(reason.strip() for _, reason in a.quarantine), "evidence required")
    freeze(a.root, a.label, dict(a.quarantine))
