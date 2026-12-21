"""Bind the 24 continuation points to the published six-year comparison."""

import argparse
import csv
import json
import os
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import (
    capacity_fit,
    scale_base_fit,
    seed_fit,
    seed_summary,
    shared_fit,
    training_catalog,
    weak_directions,
    window_fit,
)
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BATCH_PROTOCOL.md")
PLAN_SHA = "0ab42da6c2d1148e03f2c4a2f8d67db9da1671ad700fd14f7d8a6dd5d867b708"
REFERENCE = "1c8f2558c06aa449f6df7d3d3e69fa3eec6f6e019761960b2d1f80aca124d639"
LONG_REFERENCE = {
    "m48": "144c5e1c638ca248d28f360e2937c49d458746feaeae3dcbd436159284b7e5d7",
    "m96": "a1f2c5f3b575f8c2791961623a3ce1b2228e29e6e623dab23dde1bfb0294ca26",
    "attention": "a1f2ae80e56405238bfc63443919e9349bd1a7ce2ad8f569444489ff1a930ab1",
    "timescale": "9764bedb160152529be486c319639365d2b3b8a56288bb4428418a93c304029f",
}
BASE = window_fit.BASE / "batch_581e58bf"
SOURCES = tuple(dict.fromkeys(seed_fit.SOURCES + ("seed_summary", "batch_parents")))
SEEDS = (17, 43, 71)
GRID = tuple(product(seed_fit.COUNTS, seed_fit.SITES, SEEDS))


def check_runtime(args, ids):
    verify(
        sha(PLAN.read_bytes()) == PLAN_SHA
        and ids["physics"] == replay.PHYSICS
        and args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
        and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
        and all(os.getenv(k) == v for k, v in replay.ENV.items()),
        "protocol, physical tree, checkout or runtime",
    )


def schedule(sites, seed, epochs):
    verify(len(sites) in seed_fit.SITES.values() and seed in SEEDS and epochs in (10, 15), "joint plan")
    tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), epochs, seed, 2))
    expected = Counter(product(sites, training_catalog.ARMS))
    per = (len(expected) + 1) // 2
    verify(len(tasks) == epochs * per and len(set(sites)) == len(sites), "joint step budget")
    for i in range(epochs):
        epoch = tasks[i * per : (i + 1) * per]
        verify(
            all(e == i + 1 for e, _ in epoch)
            and [len(keys) for _, keys in epoch] == [2] * (per - 1) + [len(expected) % 2 or 2]
            and Counter(k for _, keys in epoch for k in keys) == expected,
            "missing, duplicated or regrouped examples",
        )
    return tasks


def digest(tasks):
    return sha(json.dumps(tasks).encode())


def definition(root, task, mode):
    if task == "core29":
        verify(mode == "short", "core window")
        return capacity_fit.original(root, mode)
    verify(task == "expanded" and mode in ("short", "extended"), "cohort")
    return scale_base_fit.definition(root, task, mode)


def archived(root, family, task, seed, *, extended=False):
    verify((family, task, seed) in GRID and (not extended or (seed == 17 and task == "expanded")), "archive key")
    old, report = weak_directions.complete_report(root / seed_fit.BASE / "summary")
    verify(report == REFERENCE and old["scope"] == "all", "registered results")
    paths = seed_summary.locations(root, family, task, seed)
    if extended:
        paths.update({name: paths[name].parent / "extended" for name in ("fit", "validation", "long")})
    path = paths["fit"]
    joint, actual = weak_directions.complete_report(path)
    expected = LONG_REFERENCE[family] if extended else old["proof"][str(path)]
    verify(
        actual == expected
        and not (path / "failure.json").exists()
        and replay.read(path / "complete.json") == dict(run=actual, updates=joint["completed"])
        and joint["starting"]["report"] == old["proof"][str(paths["pre"])]
        and joint["network"] == seed_fit.configuration("core29", "short", family, seed)
        and joint["mode"] == ("extended" if extended else "short")
        and joint["parameters"] == seed_fit.COUNTS[family]
        and joint["physics"] == replay.PHYSICS
        and joint["completed"] == capacity_fit.STEPS[task][1]
        and joint["batch"] == 2
        and joint["epochs"] == 10
        and joint["rate"] == 0.00025,
        "original joint fit",
    )
    return paths, joint, actual


def restore(folder, record, step):
    import jax

    entry = record["checkpoints"][str(step)]
    verify((entry["file"], entry["optimizer"]) == window_fit.ck_files(step), "checkpoint names")
    p, norm = seed_fit.restore(folder / entry["file"], entry["sha"], record["network"])
    init, _ = shared_fit.optimizer(record["rate"])
    state = shared_fit.load_tree(folder / entry["optimizer"], entry["optimizer_sha"], init(p))
    verify(
        int(state[1][0].count) == step
        and sum(x.size for x in jax.tree.leaves(p))
        == seed_fit.COUNTS[record["network"].get("variant", "m96" if record["network"]["memory"] == 96 else "m48")]
        and all(np.all(v >= 0) for v in jax.tree.leaves(state[1][0].nu)),
        "optimizer count, network size or negative second moment",
    )
    return p, norm, state


def check_case(root, family, task, seed, spec, ident, scales, inits):
    paths, joint, report = archived(root, family, task, seed)
    pre, parent = weak_directions.complete_report(paths["pre"])
    sites = list(spec["contract"]["years"])
    verify(
        joint["roster"] == pre["roster"] == spec["roster"]
        and list(joint["contract"]["years"].items()) == list(spec["contract"]["years"].items())
        and joint["contract"]["catalog"] == window_fit.CATALOG
        and joint["contract"].get("inputs", spec["contract"]["inputs"]) == spec["contract"]["inputs"]
        and joint["runtime"] == pre["runtime"] == ident
        and joint["arms"] == spec["arms"] == list(training_catalog.ARMS)
        and pre["network"] == joint["network"]
        and pre["physics"] == joint["physics"]
        and pre["rate"] == 0.002
        and pre["epochs"] == 20
        and pre["batch"] == 2
        and not (paths["pre"] / "failure.json").exists()
        and replay.read(paths["pre"] / "complete.json") == dict(run=parent, updates=pre["completed"])
        and joint["starting"]
        == dict(
            report=parent,
            step=pre["completed"],
            weights=pre["checkpoints"][str(pre["completed"])]["sha"],
            network=pre["network"],
        )
        and joint["starting"]["weights"] == joint["checkpoints"]["0"]["sha"],
        "training inputs, environment or pretraining chain changed",
    )
    for r in (pre, joint):
        verify(r["source"] == scripts(tuple(r["source"])), "changed historical training source")
    long_plan = schedule(sites, seed, 15)
    short = schedule(sites, seed, 10)
    verify(short == long_plan[: len(short)] and joint["contract"]["schedule"] == digest(short), "prefix changed")
    pre_check = seed_summary.training_stream(pre, sites, task, "pre", seed)
    fit_check = seed_summary.training_stream(joint, sites, task, "short", seed)
    for name, r in (("pre", pre), ("fit", joint)):
        for step in (0, r["completed"]):
            params, scale, state = restore(paths[name], r, step)
            n = seed_summary.exact(scales, task, scale)
            if not step:
                import jax

                verify(all(not np.any(x) for x in jax.tree.leaves(state)), "nonempty initial Adam")
                if name == "pre":
                    seed_summary.exact(inits, (family, seed), params)
    ck = joint["checkpoints"][str(joint["completed"])]
    return dict(
        family=family,
        task=task,
        seed=seed,
        stations=len(sites),
        parameters=joint["parameters"],
        scale_values=n,
        pre_steps=pre_check["steps"],
        starting_step=fit_check["steps"],
        additional_steps=len(long_plan) - len(short),
        additional_examples=sum(len(k) for _, k in long_plan[len(short) :]),
        short_order=digest(short),
        full_order=digest(long_plan),
        pre=parent,
        joint=report,
        weights=ck["sha"],
        optimizer=ck["optimizer_sha"],
    )


def verify_audit(folder):
    r, digest_ = weak_directions.complete_report(folder)
    verify(
        r["protocol"] == sha(PLAN.read_bytes()) == PLAN_SHA
        and r["reference"] == REFERENCE
        and r["physics"] == replay.PHYSICS
        and r["source"] == scripts(SOURCES)
        and replay.read(folder / "complete.json") == dict(run=digest_, cases=sha((folder / "cases.tsv").read_bytes()))
        and [(v["family"], v["task"], v["seed"]) for v in r["cases"]] == list(GRID)
        and sum(v["additional_steps"] for v in r["cases"]) == 13080
        and sum(v["additional_examples"] for v in r["cases"]) == 26100,
        "unverified continuation cohort",
    )
    return r, digest_


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    check_runtime(args, ids)
    specs = {task: definition(args.root, task, "short")[0] for task in seed_fit.SITES}
    results, scales, inits = [], {}, {}
    for family, task, seed in GRID:
        row = check_case(args.root, family, task, seed, specs[task], ident, scales, inits)
        results.append(row)
        print(family, task, seed, row["starting_step"], row["additional_steps"], flush=True)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "cases.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    record = dict(
        **ids,
        source=scripts(SOURCES),
        runtime=ident,
        protocol=PLAN_SHA,
        reference=REFERENCE,
        cases=results,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    write(
        dest / "complete.json",
        dict(run=sha((dest / "run.json").read_bytes()), cases=sha((dest / "cases.tsv").read_bytes())),
    )
    print(verify_audit(dest)[1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
