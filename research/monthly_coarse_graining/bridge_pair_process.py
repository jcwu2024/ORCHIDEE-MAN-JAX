"""B10 training-only autonomous signed forecasts, using B3's six-year readout."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

OBJECTIVES = ("grouped", "base", "response", "joint")
SEEDS = (43, 71)
UPDATES = 232
PLAN = Path(__file__).with_name("BRIDGE_PAIR_PROTOCOL.md")
PLAN_SHA = "454f46e4dea451d60706d7f0dbc017c7e04f98f51606d375780b36b4a15e4793"


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--objective", choices=OBJECTIVES, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
from . import bridge_fit_process as b5
from . import bridge_read as read
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = b5.fit.BASE / "pair"
TABLES = b5.TABLES
SOURCES = tuple(dict.fromkeys(b5.SOURCES + ("bridge_pair_objective", "bridge_pair_fit", "bridge_pair_process")))


def original_start(root, seed):
    folder = b5.fit.historical(root, seed)
    old = read_json(folder / "run.json", trace.REPORTS["extended", seed])
    check = trace.shared_assess.provenance(folder, 1450, old["roster"])
    verify(check["report"] == trace.REPORTS["extended", seed], "historical checkpoint")
    return dict(**check, folder=folder.relative_to(root).as_posix())


def check_fit(meta, objective, seed, ident, data, start):
    verify(
        objective in OBJECTIVES
        and seed in SEEDS
        and meta["objective"] == objective
        and meta["contract"]["seed"] == seed
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["variant"] == "m48"
        and meta["runtime"] == ident
        and meta["physics"] == trace.replay.PHYSICS
        and meta["completed"] == UPDATES
        and meta["rate"] == 0.0001
        and meta["contract"]["protocol"] == PLAN_SHA
        and meta["contract"]["years"] == {s: 24 if s in data.extended else 6 for s in data.rows}
        and meta["network"] == start["network"]
        and meta["starting"] == start,
        "B10 forecast training scope or continuation",
    )


def weights(args, ident, data):
    from . import bridge_pair_fit as fit

    folder = args.root / BASE / "fit" / args.objective / str(args.seed)
    meta = fit.verify_fit(args.root, folder)
    start = original_start(args.root, args.seed)
    check_fit(meta, args.objective, args.seed, ident, data, start)
    ck = trace.shared_assess.provenance(folder, UPDATES, meta["roster"])
    p, norm, _ = trace.batch_parents.restore(folder, meta, ck["step"])
    verify(ck["network"] == start["network"], "changed M48 architecture")
    return p, norm, dict(**ck, folder=folder.relative_to(args.root).as_posix(), start=start)


def sealed(folder, label, seed):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        label in OBJECTIVES
        and seed in SEEDS
        and (r["mode"], r["seed"]) == (label, seed)
        and r["protocol"] == sha(PLAN) == PLAN_SHA
        and r["physics"] == trace.replay.PHYSICS
        and r["source"] == scripts(SOURCES)
        and r["checkpoint"]["step"] == UPDATES
        and r["checkpoint"]["start"]["report"] == trace.REPORTS["extended", seed]
        and r["sites"] == list(r["receipts"])
        and len(set(r["sites"])) == seal["sites"] == 58
        and r["files"]["supply"]["count"] + r["files"]["failures"]["count"] == 5 * len(r["sites"])
        and set(r["files"]) == set(TABLES),
        "incomplete B10 signed forecast evidence",
    )
    for name, proof in r["files"].items():
        verify(sha(folder / (name + ".tsv")) == proof["sha"], "changed process metric")
    return r, seal["run"]


def check_registration(args):
    verify(
        sha(PLAN) == PLAN_SHA
        and sha(trace.PLAN) == trace.PLAN_SHA
        and args.output.resolve() == (args.root / BASE / "process" / args.objective / str(args.seed)).resolve(),
        "registered B10 process output",
    )


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    check_registration(args)
    control = b5.control_receipt(args.root, args.seed)
    data = trace.inputs(args.root, ident)
    p, norm, ck = weights(args, ident, data)
    sites = [trace.REFERENCE] + [s for s in data.rows if s != trace.REFERENCE]
    r = dict(
        **ids,
        protocol=PLAN_SHA,
        source=scripts(SOURCES),
        runtime=ident,
        mode=args.objective,
        seed=args.seed,
        checkpoint=ck,
        control=control,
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
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        verify(r["peak_mib"] < 3072 and proc.cpu_affinity() == [args.cpu], "local process resource bound")
        write(args.output / "run.json", r)
        if i % 5 == 0 or i == len(sites):
            print(args.objective, args.seed, i, round(r["cpu_s"], 2), flush=True)
    verify(len(tables["supply"]) + len(tables["failures"]) == 5 * len(sites), "missing forecast attempts")
    r["files"] = {k: read.save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
    verify(
        sha(args.root / ck["folder"] / "run.json") == ck["report"]
        and scripts(SOURCES) == r["source"]
        and sha(PLAN) == PLAN_SHA,
        "forecast source or weights changed",
    )
    r.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), sites=len(sites)))
    print("complete", sealed(args.output, args.objective, args.seed)[1], flush=True)


if __name__ == "__main__":
    run(cli)
