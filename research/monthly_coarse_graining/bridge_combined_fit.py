"""B25. Same paired five-arm training on the twenty-long-site B15a catalog."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_expand_fit as expand
from . import bridge_pair_fit as pair
from . import shared_fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_COMBINED_PROTOCOL.md")
PLAN_SHA = "1de5adbde6e5ac6a917f614227b7d39c70e371fd977de84897eba301c75a71ba"
BASE = pair.old.BASE / "combined"
MODES = {"joint20": "joint", "grouped20": "grouped"}
SEEDS = pair.SEEDS
RELEASES = {
    "expand": {
        43: "d06bc361044b6fa3fbf311174110eb6d47ce2f2369a3ee7128799542d5827382",
        71: "e9cd7b35b6d9d529aacae3986ff98edcf3527127f699ea92a96415f9f2948b2d",
    },
    "joint": {
        43: "4d1b69616ddf40d7a1ddc1d31a791778ad7bd10edea99b37abf71d5f06394b35",
        71: "0bd4b7c6c2670f5780138c26db45648e0751880764b79e466e47e089a3483758",
    },
    "grouped": {
        43: "17f3bd9d6c314dc6e0267f89af17a80b42fb8c5cbdb409ae0c25e7b7d86eb029",
        71: "4b7690d1dff1e05f0d558025a5add084833a83c5624719a896db42bb90fd0e03",
    },
}
SOURCES = tuple(dict.fromkeys((*expand.SOURCES, *pair.SOURCES, "bridge_combined_fit")))


def location(root, name, seed):
    verify(name in (*MODES, "control") and seed in SEEDS, "B25 registered name and seed")
    return Path(root) / BASE / name / str(seed)


def options():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--name", choices=(*MODES, "control"), required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(pair.replay.ENV)
    return args


def exposure(short, years, tasks, seed):
    """Check the entire site order, original eight and extra twelve windows."""
    verify(
        len(years) == len(short) == 58
        and list(short) == list(years)
        and tasks == pair.obj.schedule(short, seed)
        and len(tasks) == 232
        and sum(years[s] for _, keys in tasks for s, _ in keys) == 14160,
        "B25 schedule and arm-years",
    )
    groups = {(6, 6): "short", (24, 24): "original", (6, 24): "added"}
    names = [groups.get((short[k], years[k])) for k in years]
    verify(
        names.count("short") == 38 and names.count("original") == 8 and names.count("added") == 12,
        "B25 original and new long admission",
    )
    samples = {}
    for _, keys in tasks:
        site = keys[0][0]
        samples.setdefault(groups[short[site], years[site]], site)
    return samples


def validate_controls(rows, sites, years):
    verify(set(rows) == set(sites) == {"short", "original", "added"}, "B25 control grid")
    for group, row in rows.items():
        verify(
            row["site"] == sites[group]
            and row["years"] == years[sites[group]]
            and [t["arm"] for t in row["arms"]] == list(pair.obj.ARMS)
            and set(row["paired_errors"]) == {"A", "B", "D", "scales", "smooth", "adjoint", "same_forecast", "loss"}
            and np.isfinite(row["cotangent_norm"])
            and row["cotangent_norm"] > 0,
            "B25 real five-arm controls",
        )
        diffs = [row["adam"], row["gradient"], row["base_repeat"], *row["paired_errors"].values()]
        diffs.extend(t[k] for t in row["arms"] for k in ("daily", "stats", "parts", "loss", "gradient"))
        verify(all(0 <= v <= 1e-8 for v in diffs), "B25 real objective or gradient discrepancy")


def control_digest(root, seed, inputs, sources):
    folder = location(root, "control", seed)
    digest = sha(folder / "run.json")
    proof = read_json(folder / "run.json", digest)
    verify(
        read_json(folder / "complete.json") == dict(run=digest)
        and not (folder / "failure.json").exists()
        and proof["control"] is True
        and proof["contract"]["seed"] == seed
        and proof["contract"]["protocol"] == PLAN_SHA
        and proof["sources_checked"] == inputs
        and proof["source"] == sources
        and proof["starting"] == inputs["start"]
        and proof["physics"] == pair.replay.PHYSICS
        and proof["runtime"] == inputs["runtime"]
        and set(proof["builds"]) == {"6", "24"},
        "B25 sealed real control required",
    )
    validate_controls(proof["checks"], inputs["samples"], inputs["years"])
    return digest


def definition(root, seed, name):
    verify(name in (*MODES, "control") and seed in SEEDS and sha(PLAN) == PLAN_SHA, "B25 protocol")
    root = Path(root)
    parent_path = expand.folder(root, "fit", seed)
    spec, schedule, inputs, _, historic = expand.definition(root, seed, "fit")
    parent, digest = expand.sealed(parent_path, spec, schedule)
    ck = pair.shared_assess.provenance(parent_path, 1450, parent["roster"])
    verify(
        ck["report"] == digest == RELEASES["expand"][seed]
        and ck["step"] == 1450
        and parent["contract"]["normalization_years"] == 6
        and parent["parameters"] == 34512
        and parent["contract"]["total_years"] == 35400
        and tuple(parent["arms"]) == pair.obj.ARMS,
        "B25 fixed B15 training origin",
    )
    start = dict(**ck, folder=parent_path.relative_to(root).as_posix())
    short = historic["contract"]["years"]
    years = parent["contract"]["years"]
    tasks = pair.obj.schedule(years, seed)
    samples = exposure(short, years, tasks, seed)
    for m in MODES.values():
        path = root / pair.BASE / "fit" / m / str(seed)
        baseline = read_json(path / "run.json", RELEASES[m][seed])
        contract = baseline["contract"]
        verify(
            read_json(path / "complete.json") == dict(run=RELEASES[m][seed], updates=232)
            and not (path / "failure.json").exists()
            and baseline["objective"] == m
            and baseline["completed"] == 232
            and baseline["network"] == ck["network"]
            and baseline["roster"] == parent["roster"]
            and baseline["runtime"] == parent["runtime"]
            and contract["years"] == short
            and contract["seed"] == seed
            and contract["schedule"] == pair.parents.digest(tasks)
            and contract["protocol"] == pair.PLAN_SHA
            and contract["coefficients"] == list(pair.obj.COEFFICIENTS[m])
            and baseline["initial"]["optimizer_sha"] == parent["checkpoints"]["0"]["optimizer_sha"]
            and sha(path / baseline["checkpoints"]["232"]["file"]) == baseline["checkpoints"]["232"]["sha"],
            "B25 matching sealed B10 reference and schedule",
        )
    sources = scripts(SOURCES)
    checks = dict(
        start=start,
        runtime=parent["runtime"],
        years=years,
        samples=samples,
        release={key: values[seed] for key, values in RELEASES.items()},
    )
    control = name == "control"
    proof = None if control else control_digest(root, seed, checks, sources)
    mode = MODES.get(name, "joint")
    fields = dict(
        control=control,
        phase=name,
        objective=mode,
        source=sources,
        rate=pair.obj.RATE,
        batch=pair.obj.N,
        epochs=pair.obj.EPOCHS,
    )
    contract = dict(
        parent["contract"],
        **fields,
        protocol=PLAN_SHA,
        original_protocol=parent["contract"]["protocol"],
        reference=digest,
        control_report=proof,
        coefficients=list(pair.obj.COEFFICIENTS[mode]),
        schedule=pair.parents.digest(tasks),
        updates=len(tasks),
        total_years=14160,
    )
    return (
        dict(
            spec,
            **fields,
            contract=contract,
            starting=start,
            parent_path=str(parent_path),
            sources_checked=checks,
            initial=dict(sha=ck["weights"], optimizer_sha=parent["checkpoints"]["0"]["optimizer_sha"]),
        ),
        tasks,
        inputs,
        parent,
    )


def verify_fit(root, path):
    name, seed = path.parent.name, int(path.name)
    verify(name in MODES and path.resolve() == location(root, name, seed).resolve(), "B25 fitted trial path")
    stamp = sha(path / "run.json")
    meta = read_json(path / "run.json", stamp)
    verify(
        not (path / "failure.json").exists()
        and meta["completed"] == 232
        and read_json(path / "complete.json") == dict(run=stamp, updates=232),
        "B25 incomplete run",
    )
    spec, tasks, _, _ = definition(root, seed, name)
    pair.check_record(path, meta, spec, tasks)
    return meta


class Source(pair.Source):
    """Only the catalog, parent and experiment receipts differ from B10."""

    def __init__(self, args):
        self.start, self.c = perf_counter(), process_time()
        self.cpu, self.name = args.cpu, args.name
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        pair.parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.parent = definition(args.root, args.seed, args.name)
        self.dataset = pair.old.scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years)
            and set(self.dataset.extended) == {s for s, n in self.years.items() if n == 24}
            and self.runtime == self.spec["expected_runtime"],
            "B25 actual training roster and runtime",
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def info(self):
        return dict(**super().info(), peak_private_mib=self.proc.memory_info().peak_pagefile / 2**20)


def check(src, args, p, norm, state, update):
    from . import bridge_pair_control as original

    record = src.record
    record["checks"] = {}
    inputs = record["sources_checked"]
    for group, site in inputs["samples"].items():
        n = str(src.years[site])
        result = original.compare(src, p, norm, state, update, n, site)
        record["checks"][group] = result
        record.update(**src.info())
        write(args.output / "run.json", record)
        print(group, site, result["gradient"], result["adam"], result["paired_errors"], flush=True)
    validate_controls(record["checks"], inputs["samples"], src.years)
    verify(scripts(SOURCES) == record["source"] and sha(PLAN) == PLAN_SHA, "B25 control source changed")
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", control_digest(args.root, args.seed, inputs, record["source"]), src.info(), flush=True)


def save(src, path, step, p, norm, state):
    import jax

    row = src.record
    k = str(step)
    if k not in row["checkpoints"]:
        name, opt = pair.window_fit.ck_files(step)
        row["checkpoints"][k] = dict(
            file=name,
            sha=shared_fit.fit.save(path / name, p, norm),
            optimizer=opt,
            optimizer_sha=shared_fit.save_tree(path / opt, state),
        )
        jax.tree.map(np.testing.assert_array_equal, (p, norm, state), pair.parents.restore(path, row, step))
    verify(all(row["checkpoints"]["0"][k] == v for k, v in row["initial"].items()), "B25 initial weights or Adam")
    row.update(completed=step, **src.info())
    write(path / "run.json", row)
    print(
        src.name, row["contract"]["seed"], step, round(row["cpu_s"], 3), round(row["peak_private_mib"], 2), flush=True
    )


def run(args):
    import jax

    path = args.output
    verify(
        path.resolve() == location(args.root, args.name, args.seed).resolve()
        and not path.exists()
        and not (args.name == "control" and args.resume is not None),
        "B25 fresh registered output",
    )
    src = Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    step = 0
    try:
        p, norm, state, update = src.initial()
        p, state = pair.resume(args, src, p, norm, state)
        r["setup_cpu_s"] = process_time() - src.c
        src.prepare(p, norm)
        if args.name == "control":
            return check(src, args, p, norm, state, update)
        start = len(r["history"])
        save(src, path, start, p, norm, state)
        for step, task in enumerate(src.tasks[start:], start + 1):
            wall, cpu = perf_counter(), process_time()
            epoch, keys = task
            record, g, _ = src.station(p, norm, keys[0][0], MODES[args.name])
            p, state, gn, dn = jax.block_until_ready(update(p, state, g))
            pair.finite((p, state, gn, dn))
            row = dict(
                **record,
                step=step,
                epoch=epoch,
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
            )
            pair.check_row(row, step, task, r["contract"])
            r["history"].append(row)
            if pair.keep(step):
                save(src, path, step, p, norm, state)
        spec, tasks, _, _ = definition(args.root, args.seed, args.name)
        pair.check_record(path, read_json(path / "run.json"), spec, tasks)
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json"), updates=step))
        print("complete", args.name, args.seed, step, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(step=step, last_saved=r.get("completed"), reason=repr(exc), **src.info()))
        raise


if __name__ == "__main__":
    run(options())
