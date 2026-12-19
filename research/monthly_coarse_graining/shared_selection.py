"""Seal validation winner and declared benchmark(s) before a spatial test."""

import argparse
import json
from pathlib import Path

from . import shared_assess as assess
from . import shared_data as data
from . import shared_score as metrics
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts


def read(folder):
    raw = (folder / "run.json").read_bytes()
    receipt = json.loads((folder / "complete.json").read_bytes())
    report = json.loads(raw)
    verify(receipt["run"] == sha(raw) and receipt["group"] == "validation", "verified validation reports only")
    cohort, key = report["roster"], report["candidate"]
    verify(cohort["selection"] == data.SELECTION and cohort["group"] == "validation", "validation selection")
    verify([r["site"] for r in cohort["rows"]] == list(report["sites"]), "evaluation rows")
    verify(key["protocol"] == assess.protocol() and key["source"] == scripts(tuple(key["source"])), "evaluator changed")
    verify(report["summary"] == metrics.summary(report["sites"]), "inconsistent scores")
    return report, dict(folder=str(folder.resolve()), sha=sha(raw), candidate=key)


def freeze(reports, benchmarks):
    result = metrics.compare(reports)
    verify(set(benchmarks) <= set(reports), "benchmark absent from registration")
    names = list(dict.fromkeys([result["winner"], *benchmarks]))
    keys = [reports[k]["candidate"] for k in names]
    verify(len({json.dumps(k, sort_keys=True) for k in keys}) == len(keys), "duplicate weight identities")
    return dict(
        selection=data.SELECTION,
        protocol=assess.protocol(),
        decision=result,
        names=names,
        authorized=keys,
        script=scripts(("shared_selection",)),
    )


def run(args):
    reports, sources = {}, {}
    for item in args.candidate:
        name, folder = item.split("=", 1)
        verify(name and name not in reports, "candidate names must be unique")
        reports[name], sources[name] = read(Path(folder))
    output = freeze(reports, args.benchmark)
    output["validation"] = sources
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "frozen.json", output)
    print("winner", output["decision"]["winner"], "plan", sha((args.output / "frozen.json").read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", action="append", required=True, help="name=validation_directory in registered order")
    p.add_argument("--benchmark", action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
