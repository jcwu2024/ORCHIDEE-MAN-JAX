"""Evaluate a single shared model on a fixed partition, forecasting before scoring.

Training scores are diagnostics only. Test scoring requires the fingerprint
of a model selected from complete validation reports by shared_selection.
The partition digest covers the complete admission history, including failures.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_assess as assess
from . import daily_fit as fit
from . import daily_run as forward
from . import shared_data as data
from . import shared_score as metrics
from .compact_run import OBS
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = (
    package.SOURCES
    + forward.SOURCES
    + (
        "compact_run",
        "compact_score",
        "daily_assess",
        "daily_labels",
        "daily_joint",
        "archive_panel",
        "compact_sites",
        "panel_labels",
        "shared_data",
        "shared_score",
        "shared_assess",
    )
)
PROTOCOL = Path(__file__).with_name("SHARED_PROTOCOL.md")


def protocol():
    return sha(PROTOCOL.read_bytes())


def provenance(folder, step, roster):
    raw = (folder / "run.json").read_bytes()
    meta = json.loads(raw)
    complete = json.loads((folder / "complete.json").read_bytes())
    verify(complete["run"] == sha(raw) and complete["updates"] == meta["completed"], "unfinished training")
    verify(meta["roster"] == roster and roster["group"] == "train", "pretraining cohort")
    selected = meta["completed"] if step is None else step
    verify(0 < selected <= meta["completed"], "training step")
    ck = meta["checkpoints"][str(selected)]
    return dict(report=sha(raw), step=selected, weights=ck["sha"], network=meta["network"])


class Daily:
    name = "daily"
    sources = SOURCES

    def __init__(self, folder, ck):
        self.p, self.norm, loaded = fit.load_fit(folder, ck["step"])
        verify(loaded == ck, "weight provenance")
        self.cache = {}

    def __call__(self, case, params):
        import jax

        from . import daily_reduced as model

        initial = model.begin(self.p, case.state)
        inputs = jax.block_until_ready(jax.device_put((case.site, initial, params, case.days, self.p, self.norm)))
        (end, daily), times = forward.simulated(inputs, 1095, 1, self.cache)
        fields = package.flatten(daily)
        return end, fields, dict(**forward.audit(fields, jax.device_get(initial), end), **times)


def fingerprint(backend, fit_info, physical_tree, source):
    return dict(backend=backend, fit=fit_info, physics=physical_tree, source=source, protocol=protocol())


def guard(group, key, freeze):
    if group != "test":
        verify(freeze is None, "freeze only for spatial test")
        return None
    verify(freeze is not None, "test requires a frozen choice")
    raw = freeze.read_bytes()
    plan = json.loads(raw)
    verify(plan["selection"] == data.SELECTION and plan["protocol"] == protocol(), "test plan changed")
    verify(key in plan["authorized"], "unregistered candidate")
    return sha(raw)


def evaluate(folder, row, case, predictor, dest):
    """Run every arm independently, retaining errors even for partially valid sites."""
    from jax.experimental.checkify import JaxRuntimeError

    dest.mkdir()
    arms = {}
    predicted = {}
    for name in row["arms"]:
        params = case.params * np.asarray(ARMS[name])
        try:
            end, fields, audit = predictor(case, params)
        except (JaxRuntimeError, FloatingPointError) as exc:
            arms[name] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
            continue
        digest = package.save_npz(dest / f"{name}.npz", fields)
        final = package.save_npz(dest / f"{name}-end.npz", package.flatten(dict(column=end)))
        predicted[name] = fields["obs"]
        arms[name] = dict(status="ok", daily=digest, final=final, parameters=params.tolist(), **audit)
    entry = dict(status="ok" if len(predicted) == len(row["arms"]) else "model_failed", arms=arms)
    physical = {}
    for name, prediction in predicted.items():
        _, z = data.reference(folder, row, case, name)
        physical[name] = z["obs"]
        arms[name]["diagnostics"] = assess.scores(z["obs"], prediction, (1095,))
        del z
    if entry["status"] == "ok":
        entry["score"] = metrics.score(physical, predicted)
    return entry


def run(args, backend=Daily):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(not args.prefix or args.group == "train", "prefix only for training diagnostics")
    training = data.roster(args.panel, "train", args.prefix)
    ck = provenance(args.fit, args.step, training)
    record = dict(**identity(args), runtime=ident, obs=OBS, sites={}, fit_path=str(args.fit.resolve()))
    key = fingerprint(backend.name, ck, record["physics"], scripts(backend.sources))
    record.update(candidate=key, freeze=guard(args.group, key, args.freeze))
    predictor = backend(args.fit, ck)
    cohort = training if args.group == "train" else data.roster(args.panel, args.group)
    record.update(roster=cohort)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for row in cohort["rows"]:
        code = row["site"]
        if row["status"] == "admitted":
            case = data.load_case(args.panel, ident, record["physics"], row)
            entry = evaluate(args.panel, row, case, predictor, dest / code)
        else:
            entry = dict(status="physical_" + row["status"], reason=row["reason"])
        record["sites"][code] = entry
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(dest / "run.json", record)
        score = entry.get("score", {})
        print(code, entry["status"], score.get("A"), score.get("D"), flush=True)
    verify(key["source"] == scripts(backend.sources) and key["protocol"] == protocol(), "evaluator changed")
    record["summary"] = metrics.summary(record["sites"])
    write(dest / "run.json", record)
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), group=args.group))
    print(record["summary"], flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--group", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cpu", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
