"""Repeat B3 on each full B5 fit, reusing the original tracing and reduction paths."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

from . import bridge_read as read
from . import bridge_trace as trace
from . import bridge_train as fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(trace.SOURCES + fit.SOURCES + ("bridge_read", "bridge_metrics", "bridge_fit_process")))
TABLES = ("targets", "layers", "supply", "periods", "response", "scores", "failures")
B3 = "4447e52e024d3415ca64730f33ecd0c5e78ab86d1fe59b4f577ea0647db937ca"


def weights(args, ident, data):
    if args.objective == "control":
        return trace.weights(args.root, ident, data, "extended", args.seed)
    folder = args.root / fit.BASE / "fit" / args.objective / str(args.seed)
    meta = fit.verify_fit(args.root, folder)
    ck = trace.shared_assess.provenance(folder, 1450, meta["roster"])
    verify(
        meta["objective"] == args.objective
        and meta["contract"]["seed"] == args.seed
        and meta["runtime"] == ident
        and meta["contract"]["years"] == {s: 24 if s in data.extended else 6 for s in data.rows},
        "B5 forecast scope",
    )
    p, norm, _ = trace.batch_parents.restore(folder, meta, ck["step"])
    return p, norm, dict(**ck, folder=folder.relative_to(args.root).as_posix(), start=meta["starting"])


def replay_control(args, ident, data, current, tables):
    """Check all B3 arrays and scores from one station with the old weights."""
    import numpy as np

    original = args.root / fit.BASE / "trace/extended" / str(args.seed)
    old, digest = read.trace_receipt(original, ident, data, "extended", args.seed, False)
    site = trace.REFERENCE
    ticket = read_json(original / site / "site.json", old["receipts"][site])
    verify(old["checkpoint"] == current["checkpoint"], "B3 weights")
    twin = read_json(args.output / site / "site.json", current["receipts"][site])
    total, nelem = 0, 0
    for arm in read.ARMS:
        prefix = Path(site) / (arm + ".npz")
        y = trace.package.read_npz(original / prefix, ticket["arms"][arm]["sha"])
        x = trace.package.read_npz(args.output / prefix, twin["arms"][arm]["sha"])
        verify(set(y) == set(x), "control fields")
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
            total += 1
            nelem += x[k].size
    reference = {k: [] for k in TABLES}
    read.site_rows(site, data, {("control", args.seed): (original, old)}, reference)
    verify(tables == reference, "B3 metrics differ")
    return dict(report=digest, arrays=total, elements=nelem, rows=sum(map(len, tables.values())))


def control_receipt(root, seed):
    folder = root / fit.BASE / "process/control" / str(seed)
    receipt, digest = sealed(folder, "control", seed)
    check = receipt["comparison"]
    verify(
        receipt["checkpoint"]["report"] == trace.REPORTS["extended", seed]
        and receipt["sites"] == [trace.REFERENCE]
        and all(check[k] > 0 for k in ("arrays", "elements", "rows")),
        "process control",
    )
    return digest


def sealed(folder, label, seed):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        r["mode"] == label
        and r["seed"] == seed
        and r["protocol"] == sha(fit.PLAN) == fit.PLAN_SHA
        and r["physics"] == fit.replay.PHYSICS
        and r["source"] == scripts(SOURCES)
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == seal["sites"]
        and len(r["sites"]) == (1 if label == "control" else 58)
        and r["files"]["supply"]["count"] + r["files"]["failures"]["count"] == 5 * len(r["sites"])
        and set(r["files"]) == set(TABLES),
        "incomplete process evidence",
    )
    for name, proof in r["files"].items():
        verify(sha(folder / (name + ".tsv")) == proof["sha"], "process score tables changed")
    return r, seal["run"]


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    control = args.objective == "control"
    verify(sha(fit.PLAN) == fit.PLAN_SHA and sha(trace.PLAN) == trace.PLAN_SHA, "protocol")
    proof = None if control else control_receipt(args.root, args.seed)
    data = trace.inputs(args.root, ident)
    p, norm, ck = weights(args, ident, data)
    sites = [trace.REFERENCE] + ([] if control else [s for s in data.rows if s != trace.REFERENCE])
    r = dict(
        **ids,
        protocol=fit.PLAN_SHA,
        source=scripts(SOURCES),
        runtime=ident,
        mode=args.objective,
        seed=args.seed,
        checkpoint=ck,
        control=proof,
        selection=data.evidence,
        sites=sites,
        builds={},
        receipts={},
    )
    compiler = trace.signed_audit.Compiler(r["builds"])
    tables = {name: [] for name in TABLES}
    args.output.mkdir(parents=True, exist_ok=False)
    for i, site in enumerate(sites, start=1):
        target = args.output / site
        trace.site_trace(data, site, compiler, p, norm, target)
        r["receipts"][site] = sha(target / "site.json")
        read.site_rows(site, data, {(args.objective, args.seed): (args.output, r)}, tables)
        r.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(r["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "resource bound")
        write(args.output / "run.json", r)
        if i % 5 == 0 or i == len(sites):
            print(args.objective, args.seed, i, round(r["cpu_s"], 2), flush=True)
    if control:
        r["comparison"] = replay_control(args, ident, data, r, tables)
        print(r["comparison"], flush=True)
    verify(len(tables["supply"]) + len(tables["failures"]) == 5 * len(sites), "missing forecast attempts")
    r["files"] = {k: read.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
    verify(
        sha(args.root / ck["folder"] / "run.json") == ck["report"]
        and scripts(SOURCES) == r["source"]
        and sha(fit.PLAN) == fit.PLAN_SHA,
        "changed during run",
    )
    r.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), sites=len(sites)))
    print("complete", sealed(args.output, args.objective, args.seed)[1], flush=True)


if __name__ == "__main__":
    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--objective", choices=(*fit.MODES, "control"), required=True)
    cli.add_argument("--seed", type=int, choices=fit.SEEDS, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    options = cli.parse_args()
    psutil.Process().cpu_affinity([options.cpu])
    os.environ.update(fit.replay.ENV)
    run(options)
