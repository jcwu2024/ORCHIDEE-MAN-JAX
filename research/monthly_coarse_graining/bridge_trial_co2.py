"""Registered M48 trial forecasts on the frozen B23 three-concentration diagnostic grid."""

import argparse
import os
import re
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

from . import bridge_enrich_reference as teacher
from . import bridge_enrich_response as forecast
from . import bridge_trial_process as process
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import digest

BASE, SEEDS = process.BASE, process.SEEDS
OLD = ("joint", "enrich")
NEW = ("high8", "high20", "blend20", "joint20")
PLAN = Path(__file__).with_name("BRIDGE_COVERAGE_PROTOCOL.md")
PLAN_SHA = "d84b5f27b3b52179550076724b1f23a60ab709320a5080f6fb4f5b1a588d5170"
LONG_DIAGNOSTIC = "025.0-109.0"
COVERAGE_SITES = tuple(
    (
        "307.0-099.0 255.0-101.0 231.0-075.0 273.0-101.0 301.0-085.0 103.0-113.0 "
        "295.0-083.0 327.0-085.0 289.0-087.0 023.0-111.0 223.0-089.0 311.0-077.0 "
        "325.0-081.0 333.0-065.0 307.0-097.0 173.0-095.0 315.0-079.0 281.0-103.0 "
        "295.0-085.0 101.0-097.0 227.0-077.0 105.0-113.0 249.0-111.0 143.0-077.0"
    ).split()
)


def location(root, name, seed):
    verify(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) is not None and seed in SEEDS, "registered CO2 model and seed"
    )
    return Path(root) / BASE / name / "co2" / str(seed)


def source_ids():
    # Registry additions are handled by the per-model accepted proof, not a registry-wide hash.
    return forecast.source_ids("joint") | scripts(("bridge_trial_process", "bridge_trial_co2"))


def diagnostic_scope(name, meta, ck, context):
    years = meta["contract"]["years"]
    groups = context["groups"]
    ordered = groups["long"] + groups["short"]
    diagnostic = set(ordered)
    nlong = sum(n == 24 for n in years.values())
    verify(
        ck["step"] == meta["completed"] == 232
        and len(diagnostic) == 20
        and set(groups["long"]) == set(context["data"].extended)
        and LONG_DIAGNOSTIC in groups["short"]
        and diagnostic <= set(years)
        and all(years[s] == 24 for s in groups["long"]),
        "frozen B23 six-year CO2 diagnostic stations",
    )
    verify(
        {s for s in groups["short"] if years[s] == 24} == ({LONG_DIAGNOSTIC} if nlong == 20 else set()),
        "025 original CO2 training window in the twenty-long-site model",
    )
    contract = meta["contract"]
    rotated = contract.get("rotated_sites", [])
    if name in ("high8", "high20", "blend20"):
        verify(
            meta["objective"] == "joint"
            and meta["phase"] == name
            and contract["protocol"] == PLAN_SHA
            and tuple(rotated) == COVERAGE_SITES
            and set(rotated) <= set(context["fit_sites"])
            and all(years[s] == 6 for s in rotated),
            "B27 fixed 24-station concentration coverage",
        )
    if name in ("high8", "joint", "enrich"):
        verify(nlong == 8, "eight-long-site registered model")
    if name in ("high20", "blend20", "joint20"):
        verify(nlong == 20, "twenty-long-site registered model")
    verify(not set(rotated) & diagnostic, "diagnostic stations have no newly enriched CO2 training labels")
    return {s: years[s] for s in ordered}


def accepted_model(root, name, seed, ident, context):
    model = process.accepted_model(root, name, seed, ident, context["data"])
    _, meta, ck, _ = model
    diagnostic_scope(name, meta, ck, context)
    return model


def fit_fields(name, seed, model, context):
    _, meta, ck, _ = model
    return dict(
        **process.fit_fields(name, seed, model),
        kind=name,
        diagnostic_training_windows=diagnostic_scope(name, meta, ck, context),
        co2_training_sites=meta["contract"].get("rotated_sites", []),
    )


def check_record(record, name, seed, ident, context, model):
    fields = fit_fields(name, seed, model, context)
    verify(
        all(record[k] == v for k, v in fields.items())
        and record["plan"] == sha(PLAN) == PLAN_SHA
        and record["reference_plan"] == forecast.protocol_digest()
        and record["source"] == source_ids()
        and record["runtime"] == ident
        and record["environment"] == ENV
        and record["physics"] == model[1]["physics"]
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["group"] == "train"
        and record["parameters"] == model[1]["parameters"]
        and record["parameter_names"] == list(forecast.PARAMS)
        and record["channels"] == list(forecast.OBS)
        and record["factors"] == list(forecast.FACTORS)
        and record["years"] == list(forecast.YEARS),
        "registered trial CO2 forecast and source identity",
    )
    forecast.check_scope(record, context)


def sealed(root, name, seed, ident, context=None):
    """Recheck a new forecast against its specific registered model and the immutable B23 teacher."""
    verify(name not in OLD, "legacy joint/enrich CO2 forecasts use their B23 seal")
    root = Path(root).resolve()
    folder = location(root, name, seed)
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    context = forecast.load_inputs(root, ident) if context is None else context
    model = accepted_model(root, name, seed, ident, context)
    check_record(record, name, seed, ident, context, model)
    verify(
        not (folder / "failure.json").exists()
        and seal == forecast.seal(name, seed, seal["run"])
        and record["summary"] == forecast.summary(record)
        and record["storage"] == forecast.storage(folder)
        and all(record[k] == v for k, v in forecast.seed_assess.fingerprints(model[2], record["physics"]).items()),
        "complete trial CO2 prediction and original entry points",
    )
    return record, seal["run"]


def run(args):
    start, wall = process_time(), perf_counter()
    verify(
        args.name not in OLD
        and args.output.resolve() == location(args.root, args.name, args.seed).resolve()
        and not args.output.exists()
        and sha(PLAN) == PLAN_SHA,
        "fresh registered CO2 forecast, older B23 already available",
    )
    proc, ident, worktree = forecast.b16.environment(args)
    root = args.root.resolve()
    context = forecast.load_inputs(root, ident)
    context["data"].cache_size = 1
    model = accepted_model(root, args.name, args.seed, ident, context)
    fit, meta, ck, _ = model
    record = dict(
        **identity(args),
        **fit_fields(args.name, args.seed, model, context),
        format=1,
        group="train",
        runtime=ident,
        worktree=worktree,
        environment=ENV,
        source=source_ids(),
        plan=PLAN_SHA,
        reference_plan=forecast.protocol_digest(),
        inputs=context["proof"],
        b18=context["b18"],
        groups=context["groups"],
        factors=list(forecast.FACTORS),
        years=list(forecast.YEARS),
        parameter_names=list(forecast.PARAMS),
        channels=list(forecast.OBS),
        sites={},
        builds={},
        **forecast.seed_assess.fingerprints(ck, meta["physics"]),
    )
    predictors = forecast.seed_assess.predictors(fit, meta, ck, record["builds"])
    verify(set(predictors) == set(forecast.BACKENDS), "both strict and signed CO2 predictors")
    args.output.mkdir(parents=True, exist_ok=False)
    current = None

    def measure():
        memory = proc.memory_info()
        record.update(
            cpu_s=process_time() - start,
            wall_s=perf_counter() - wall,
            peak_mib=memory.peak_wset / 2**20,
            peak_private_mib=memory.peak_pagefile / 2**20,
        )
        verify(proc.cpu_affinity() == [args.cpu] and record["peak_mib"] < 3072, "trial CO2 single CPU forecast")

    try:
        write(args.output / "run.json", record)
        for group, members in context["groups"].items():
            for site in members:
                current = site
                record["sites"][site] = forecast.record_site(
                    args, context, group, site, predictors, teacher.changed_days
                )
                measure()
                write(args.output / "run.json", record)
        current = None
        final = forecast.load_inputs(root, ident)
        again = accepted_model(root, args.name, args.seed, ident, final)
        check_record(record, args.name, args.seed, ident, final, again)
        record.update(summary=forecast.summary(record), storage=forecast.storage(args.output))
        measure()
        write(args.output / "run.json", record)
        stamp = digest(args.output / "run.json")
        write(args.output / "complete.json", forecast.seal(args.name, args.seed, stamp))
        print("complete", args.name, args.seed, stamp, flush=True)
        return record
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(site=current, reason=repr(exc), cpu_s=process_time() - start, wall_s=perf_counter() - wall),
        )
        raise


if __name__ == "__main__":
    run(args)
