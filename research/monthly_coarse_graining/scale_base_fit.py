"""Fit one frozen station cohort with full trajectories and deterministic, balanced batches."""

import argparse
import json
import os
import shutil
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import checked_fit, rooted_fit, shared_data, shared_fit, window_fit
from . import training_catalog as catalog
from . import training_parallel as parallel
from . import training_probe as core
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("SCALE_BASE_PROTOCOL.md")
PLAN_SHA = "d10bf83d8baf0df647979e8befbeacf0b2293d920f4280b99ecac1c00439d521"
COHORT_SHA = "052ba3062e46b86aee33fe73e54865b3b3fca09cbdd8d286ce3f271a47ef43a7"
SOURCES = tuple(dict.fromkeys(window_fit.SOURCES + rooted_fit.SOURCES + ("scale_base_fit",)))
TASKS = {
    "10A": (10, 10),
    "10B": (10, 10),
    "expanded": (58, 29),
    "matched": (58, 29),
    "different_blocks": (14, 14),
    "dense_A": (14, 7),
    "dense_B": (14, 7),
}
MODES = ("pre", "short", "extended")
FACTORY = "research.monthly_coarse_graining.scale_base_fit:Source"


def schedule(sites, task, mode):
    """Split the same ordered stream at 145 only in the equal-exposure control."""
    verify(task in TASKS and mode in MODES and (mode != "extended" or task == "expanded"), "unknown comparison")
    verify(len(sites) == len(set(sites)) == TASKS[task][0], "station count")
    epochs = (20 if mode == "pre" else 10) // (2 if task == "matched" else 1)
    if task == "matched":
        stream = shared_data.schedule(sites, epochs, 17)
        batches = []
        for epoch in range(1, epochs + 1):
            for _ in range(2):
                segment = [next(stream) for _ in range(145)]
                batches.extend((epoch, segment[i : i + 2]) for i in range(0, 145, 2))
        verify(sum(len(k) == 1 for _, k in batches) == 2 * epochs, "singleton count")
    else:
        batches = list(shared_fit.steps(SimpleNamespace(rows=sites), epochs, 17, 2))
    expected = Counter((s, a) for s in sites for a in catalog.ARMS)
    for epoch in range(1, epochs + 1):
        verify(Counter(k for e, keys in batches if e == epoch for k in keys) == expected, "missing or repeated sample")
    return batches


def definition(root, task, mode):
    """Resolve immutable station rosters, normalization scope, and sampling before loading a model."""
    root = Path(root)
    verify(sha(PLAN.read_bytes()) == PLAN_SHA and task in TASKS, "frozen station protocol")
    base = root / window_fit.BASE
    data = base / "scaling_round2_dbca2c43"
    inputs = catalog.index(root, data / "long_ext")
    groups, rows, evidence = inputs
    source = (base / "scaling_round1_3fed736e/cohorts/run.json").read_bytes()
    reader = (data / "catalog/run.json").read_bytes()
    verify(
        sha(source) == evidence["short"]["run"] == COHORT_SHA and sha(reader) == window_fit.CATALOG, "cohort version"
    )
    plan, admission = json.loads(source), json.loads(reader)
    verify(
        admission["groups"] == groups
        and admission["inputs"] == evidence
        and admission["source"] == scripts(catalog.SOURCES),
        "training reader identity",
    )
    group = "expanded" if task == "matched" else task
    stations = plan["sets"][group]["ordered_sites"]
    selected = [rows[s, 6][3] for s in stations]
    verify(
        all(r["status"] == "admitted" and r["site"] == s for s, r in zip(stations, selected, strict=True))
        and len(set(tuple(r["block"]) for r in selected)) == TASKS[task][1],
        "station identity or blocks",
    )
    tasks = schedule(stations, task, mode)
    epochs = tasks[-1][0]
    longer = admission["extended"] if mode == "extended" else []
    years = window_fit.lengths(mode if mode != "pre" else "short", stations, longer)
    verify(
        all((s, y) in rows for s, y in years.items()) and len(longer) == (8 if mode == "extended" else 0), "wrong years"
    )
    roster = dict(group="train", cohort=group, selection=COHORT_SHA, rows=selected)
    rate = 0.002 if mode == "pre" else core.RATE
    source_ids = scripts(SOURCES)
    contract = dict(
        protocol=PLAN_SHA,
        source=source_ids,
        inputs=evidence,
        catalog=window_fit.CATALOG,
        task=task,
        mode=mode,
        years=years,
        epochs=epochs,
        rate=rate,
        batch=2,
        seed=17,
        schedule=sha(json.dumps(tasks).encode()),
        updates=len(tasks),
        normalization_years=6,
        total_years=sum(years.values()) * len(catalog.ARMS) * epochs,
    )
    return (
        dict(
            task=task,
            mode=mode,
            source=source_ids,
            network=replay.CONFIG,
            roster=roster,
            contract=contract,
            arms=list(catalog.ARMS),
            days=max(years.values()) * 365,
            epochs=epochs,
            batch=2,
            rate=rate,
            parameters=core.N_PARAM,
        ),
        tasks,
        inputs,
    )


class Subset(catalog.TrainingWindows):
    """Permit only this cohort's trajectories, including during normalization."""

    def __init__(self, spec, inputs, ident):
        super().__init__("expanded", inputs, ident, cache_size=len(spec["roster"]["rows"]))
        self.rows = {r["site"]: r for r in spec["roster"]["rows"]}
        self.paths = {
            k: v
            for k, v in self.paths.items()
            if k[0] in self.rows and (k[1] == 6 or spec["contract"]["years"][k[0]] == k[1])
        }
        self.extended = tuple(s for s in self.rows if (s, 24) in self.paths)


class Source:
    def __init__(self, args):
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        from . import rooted_boundary

        ids = identity(args)
        verify(
            ids["physics"] == replay.PHYSICS
            and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and all(os.environ.get(k) == v for k, v in replay.ENV.items()),
            "wrong physical tree, environment or module",
        )
        spec, self.tasks, inputs = definition(args.root, args.task, args.mode)
        self.spec = spec
        self.dataset = Subset(spec, inputs, self.runtime)
        self.years = spec["contract"]["years"]
        self.pre = args.mode == "pre"
        self.record = dict(**ids, **spec, runtime=self.runtime, checkpoints={}, history=[], builds={})
        if self.pre:
            self.objective = rooted_fit.conditional
            self.record.update(components=list(rooted_boundary.TERMS), summary=["supply_gate_misses", "support_misses"])
        else:
            self.objective = checked_fit.preserve_checks(partial(core.objective, block=0))
            self.record.update(
                components=list(shared_fit.joint.TERMS[:5]) + list(rooted_boundary.TERMS),
                summary=list(shared_fit.joint.SUMMARY) + ["negative_days"],
            )

    def get(self, site, arm):
        if self.pre:
            c = self.dataset.case(site)
            roots = np.asarray(c.site.initial_roots)
            verify(
                np.all(c.site.heat.njsc == 2)
                and roots.shape == (11,)
                and roots[0] == 0
                and np.all(roots >= 0)
                and abs(roots.sum() - 1) < 1e-10,
                "conditional soil/root domain",
            )
            return self.dataset.read(site, arm)[1], c.site.initial_roots, c.state.fast.humrel, c.days.new_year
        return self.dataset.coupled(site, arm, self.years[site])


def validate_example(row, key, contract):
    if contract["mode"] != "pre":
        window_fit.valid_example(row, key, contract["years"][key[0]])
        return
    values, stats = np.asarray(row["parts"]), np.asarray(row["stats"])
    verify(
        row["key"] == list(key)
        and row["years"] == 6
        and values.shape == (10,)
        and np.isfinite(values).all()
        and np.all(values >= 0)
        and np.isclose(row["loss"], values.mean(), atol=1e-12, rtol=1e-12)
        and stats.shape == (2,)
        and stats.dtype.kind in "iu"
        and np.all(stats >= 0)
        and np.all(stats <= np.array([48, 11]) * 2190),
        "conditional diagnostics",
    )


def keep(i, tasks):
    return i in (0, 1, 5, 10, len(tasks)) or tasks[i - 1][0] != tasks[i][0]


def check_record(folder, r, spec, tasks):
    verify(
        all(r[k] == v for k, v in spec.items())
        and r["physics"] == replay.PHYSICS
        and r["backend"] == "cpu"
        and r["precision"] == "float64",
        "training definition",
    )
    n = r["completed"]
    verify(0 <= n <= len(tasks) and n == len(r["history"]) and keep(n, tasks), "incomplete training record")
    for i, row in enumerate(r["history"], 1):
        epoch, keys = tasks[i - 1]
        verify(
            row["step"] == i
            and row["epoch"] == epoch
            and len(row["examples"]) == len(keys)
            and row["loss"] == float(np.mean([v["loss"] for v in row["examples"]]))
            and all(np.isfinite(row[k]) and row[k] >= 0 for k in ("norm", "update")),
            "update diagnostics",
        )
        for v, key in zip(row["examples"], keys, strict=True):
            validate_example(v, key, r["contract"])
    verify(set(r["checkpoints"]) == {str(i) for i in range(n + 1) if keep(i, tasks)}, "missing checkpoint")
    for s, entry in r["checkpoints"].items():
        for filename, k, digest in zip(
            window_fit.ck_files(int(s)), ("file", "optimizer"), ("sha", "optimizer_sha"), strict=True
        ):
            verify(entry[k] == filename and replay.file_sha(folder / filename) == entry[digest], "checkpoint identity")


def verify_fit(root, fit, *, pre=False):
    folder = Path(fit)
    r = replay.read(folder / "run.json")
    verify((r["mode"] == "pre") == pre and not (folder / "failure.json").exists(), "unusable training phase")
    spec, tasks, _ = definition(root, r["task"], r["mode"])
    verify(
        r["completed"] == len(tasks)
        and replay.read(folder / "complete.json") == dict(run=replay.file_sha(folder / "run.json"), updates=len(tasks)),
        "unsealed training run",
    )
    check_record(folder, r, spec, tasks)
    if pre:
        verify(r["starting"] is None, "pretraining must start from scratch")
    else:
        from .shared_assess import provenance

        parent = Path(r["pretrained"])
        prior = verify_fit(root, parent, pre=True)
        verify(
            prior["task"] == r["task"]
            and prior["roster"] == r["roster"]
            and provenance(parent, None, r["roster"]) == r["starting"]
            and r["checkpoints"]["0"]["sha"] == r["starting"]["weights"],
            "different pretraining or fitted normalization",
        )
    return r


def initialize(args, source, init):
    import jax

    from . import rooted_boundary

    r = source.record
    if source.pre:
        verify(args.pretrained is None, "pretraining cannot start from previous weights")
        p = rooted_boundary.initialize(**r["network"])
        norm = jax.device_put(shared_data.normalize(source.dataset.normalization_samples()))
        r.update(starting=None, pretrained=None)
    else:
        verify(args.pretrained is not None, "missing pretraining")
        prior = verify_fit(args.root, args.pretrained, pre=True)
        verify(prior["task"] == args.task and prior["roster"] == r["roster"], "unmatched normalization group")
        p, norm, ck = rooted_boundary.load_fit(args.pretrained)
        verify(
            ck["weights"] == prior["checkpoints"][str(prior["completed"])]["sha"]
            and ck["step"] == prior["completed"]
            and ck["network"] == r["network"],
            "pretraining checkpoint",
        )
        r.update(starting=ck, pretrained=str(args.pretrained.resolve()))
    verify(sum(x.size for x in jax.tree.leaves(p)) == core.N_PARAM, "original network shape")
    if args.resume is None:
        return p, norm, init(p)
    old = replay.read(args.resume / "run.json")
    verify(
        old["runtime"] == r["runtime"]
        and old["starting"] == r["starting"]
        and old["completed"] < len(source.tasks)
        and not (args.resume / "failure.json").exists()
        and not (args.resume / "complete.json").exists(),
        "only resume an interrupted matching fit",
    )
    check_record(args.resume, old, source.spec, source.tasks)
    saved, normalization, ck = rooted_boundary.load_fit(args.resume)
    jax.tree.map(np.testing.assert_array_equal, normalization, norm)
    entry = old["checkpoints"][str(ck["step"])]
    moments = shared_fit.load_tree(args.resume / entry["optimizer"], entry["optimizer_sha"], init(saved))
    for s in old["checkpoints"]:
        for f in window_fit.ck_files(int(s)):
            shutil.copyfile(args.resume / f, args.output / f)
    r.update(
        resume=dict(run=ck["report"], step=ck["step"], folder=str(args.resume.resolve())),
        history=old["history"],
        checkpoints=old["checkpoints"],
    )
    return saved, norm, moments


def run(args):
    import jax

    from . import rooted_boundary

    worker = (parallel.Worker if args.mode == "pre" else window_fit.Worker)(FACTORY, (args,))
    source = worker.source
    record = source.record
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    init, update = shared_fit.optimizer(record["rate"])
    p, norm, moments = initialize(args, source, init)
    record["setup_cpu_s"] = process_time() - worker.cpu
    if source.pre:
        record["builds"]["6"] = worker.prepare(p, norm, source.tasks[0][1][0])
    else:
        worker.prepare_windows(p, norm)

    def persist(step):
        verify(source.proc.cpu_affinity() == [args.cpu], "CPU affinity changed")
        if str(step) not in record["checkpoints"]:
            file, opt = window_fit.ck_files(step)
            digest = shared_fit.fit.save(dest / file, p, norm)
            od = shared_fit.save_tree(dest / opt, moments)
            jax.tree.map(
                np.testing.assert_array_equal, (p, norm), rooted_boundary.restore(dest / file, digest, replay.CONFIG)
            )
            jax.tree.map(np.testing.assert_array_equal, moments, shared_fit.load_tree(dest / opt, od, moments))
            if not source.pre and step == 0:
                verify(record["starting"]["weights"] == digest, "initial weights changed")
            record["checkpoints"][str(step)] = dict(file=file, sha=digest, optimizer=opt, optimizer_sha=od)
        record.update(completed=step, **worker.finish())
        write(dest / "run.json", record)
        print(
            args.task,
            args.mode,
            step,
            round(record["cpu_s"], 1),
            round(record["wall_s"], 1),
            round(record["peak_mib"], 1),
            flush=True,
        )

    offset = len(record["history"])
    persist(offset)
    for i, (epoch, keys) in enumerate(source.tasks[offset:], offset + 1):
        tick, cpu = perf_counter(), process_time()
        try:
            pair = parallel.ordered_batch(worker, None, p, norm, keys)
            for (v, _), key in zip(pair, keys, strict=True):
                if source.pre:
                    v["years"] = 6
                validate_example(v, key, record["contract"])
            p, moments, gn, dn, examples, _ = parallel.apply_batch(p, moments, pair, update)
            record["history"].append(
                dict(
                    step=i,
                    epoch=epoch,
                    examples=list(examples),
                    norm=gn,
                    update=dn,
                    loss=float(np.mean([v["loss"] for v in examples])),
                    cpu_s=process_time() - cpu,
                    wall_s=perf_counter() - tick,
                )
            )
            if keep(i, source.tasks):
                persist(i)
        except Exception as exc:
            write(
                dest / "failure.json",
                dict(
                    step=i,
                    epoch=epoch,
                    keys=keys,
                    last_saved=record["completed"],
                    reason=f"{type(exc).__name__}: {exc}",
                    **worker.finish(),
                ),
            )
            raise
    spec, tasks, _ = definition(args.root, args.task, args.mode)
    check_record(dest, replay.read(dest / "run.json"), spec, tasks)
    if args.pretrained:
        verify(replay.file_sha(args.pretrained / "run.json") == record["starting"]["report"], "pretrained run changed")
    record.update(**worker.finish())
    write(dest / "run.json", record)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.task, args.mode, record["cpu_s"], record["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "pretrained", "resume"):
        parser.add_argument("--" + key, type=Path, required=key in ("root", "cache", "output"))
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
