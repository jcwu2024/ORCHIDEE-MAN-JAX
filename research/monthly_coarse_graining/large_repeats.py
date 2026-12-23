"""Descriptive D3 diagnostics from matched first and last training visits, without another forward pass."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import large_results as res
from . import large_training_report as report
from .delivery_capture import verify


def paired_updates(history, phase):
    """Each repeated (station, arm) counts once within a station. A loss precedes the step's update."""
    joint = phase == "joint"
    verify(phase in report.plan.PASSES and history, "unexpected phase")
    columns = ["water", *report.AUX]
    if joint:
        columns += ["carbon", *report.MAIN]
    groups = {}
    for i, row in enumerate(history, 1):
        _, site, arm = row["key"]
        t = np.asarray(row["terms"])
        verify(row["step"] == i and t.shape == (15 if joint else 10,) and np.isfinite(t).all(), "invalid history")
        measures = [np.mean(t[-10:]), *t[-10:]]
        if joint:
            measures.extend([np.mean(t[:5]), *t[:5]])
        groups.setdefault(site, {}).setdefault(arm, []).append(measures)
    pairs = []
    count = 0
    for per_site in groups.values():
        matches = [[seq[0], seq[-1]] for seq in per_site.values() if len(seq) > 1]
        if matches:
            pairs.append(np.mean(matches, axis=0))
            count += len(matches)
    verify(len(pairs) > 1, "insufficient paired sites")
    for name, (before, after) in zip(columns, np.asarray(pairs).T, strict=True):
        delta = after - before
        other = [np.delete(delta, j).mean() for j in range(len(pairs))]
        yield dict(
            phase=phase,
            measure=name,
            eligible_sites=len(groups),
            paired_sites=len(pairs),
            paired_arms=count,
            first=float(before.mean()),
            last=float(after.mean()),
            improved=int((delta < 0).sum()),
            median_delta=float(np.median(delta)),
            loo_min=float(min(other)),
            loo_max=float(max(other)),
        )


def render(root):
    manifest = json.loads((res.bulk.HERE / "LARGE_MANIFEST.json").read_bytes())
    verify(not manifest["absent"] and manifest["contract"] == report.run.contract(root), "D3 release")
    ds = report.run.data.Dataset(root, "P3", manifest["release"])
    summaries = []
    for key in res.MODELS[1:]:
        cohort, model = key.split("-")
        training = manifest["models"][key]["training"]
        verify(training["release"] == manifest["release"], "different training samples")
        for phase in report.plan.PASSES:
            proof = training[phase]
            folder = report.run.successful(root, cohort, model, phase)
            record, _ = report.store.sealed(folder, proof["report"])
            verify(record["last"]["history"] == proof["history"], "wrong fit")
            history = report.ck.history(folder, record["completed"], proof["history"])
            report.validate(history, ds.roster, phase)
            summaries.extend(dict(model=key, **r) for r in paired_updates(history, phase))
    return {"LARGE_REPEATS.tsv": res._table(summaries)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    tables = render(args.root)
    res.files.output(res.bulk.HERE, tables, create=args.create)
    print("Reconciled within-sample training visits", res.sha(tables["LARGE_REPEATS.tsv"].encode("utf8")))
