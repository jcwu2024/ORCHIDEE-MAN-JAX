"""Compare two parameterized GRU memory widths on the same checked station schedules."""

import argparse
import json
import os
import shutil
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import checked_fit, rooted_fit, shared_assess, shared_data, shared_fit, window_fit
from . import scale_base_fit as base
from . import training_catalog as catalog
from . import training_parallel as parallel
from . import training_probe as core
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("CAPACITY_PROTOCOL.md")
PLAN_SHA = "d4a32f1e8d031451d28fd45571b8456c229b24c757f7a3101f757d63230ed68b"
BASE = window_fit.BASE / "capacity_8d512934"
SOURCES = tuple(dict.fromkeys(base.SOURCES + ("capacity_fit",)))
FACTORY = "research.monthly_coarse_graining.capacity_fit:Source"
TASKS = ("core29", "expanded", "matched", "10A", "10B")
STEPS = {"core29": (1460, 730), "expanded": (2900, 1450), "matched": (1460, 730), "10A": (500, 250), "10B": (500, 250)}


def configuration(task, mode, control):
    verify(task in TASKS and mode in base.MODES, "unsupported station group")
    verify(mode != "extended" or task in ("expanded", "core29"), "no extension for this group")
    verify(not control or (task == "core29" and mode in ("pre", "short")), "unsupported replay")
    return dict(seed=17, width=24, memory=48 if control else 96)


def history(root, mode):
    relative, digest = replay.ARCHIVES["conditional" if mode == "pre" else "checked"]
    folder = root / window_fit.BASE / relative
    raw = (folder / "run.json").read_bytes()
    verify(sha(raw) == digest, "historical control modified")
    r = json.loads(raw)
    verify(replay.read(folder / "complete.json") == dict(run=digest, updates=r["completed"]), "baseline seal")
    return folder, r


def original(root, mode):
    """Keep the rejected slots as evidence, but schedule and normalize only the 29 admitted sites."""
    short = "short" if mode == "pre" else mode
    old, tasks, inputs, _ = window_fit.checked_inputs(root, short)
    sites = list(old["contract"]["years"])
    count = 20 if mode == "pre" else 10
    if mode == "pre":
        tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), count, 17, 2))
    _, previous = history(root, mode)
    verify(
        len(sites) == 29
        and len(tasks) == len(previous["history"])
        and previous["roster"] == old["roster"]
        and all(
            r["epoch"] == epoch and [v["key"] for v in r["examples"]] == [list(k) for k in batch]
            for r, (epoch, batch) in zip(previous["history"], tasks, strict=True)
        )
        and len(tasks[72][1]) == 1,
        "historical training order",
    )
    rate = 0.002 if mode == "pre" else core.RATE
    years = old["contract"]["years"]
    contract = dict(
        task="core29",
        mode=mode,
        epochs=count,
        seed=17,
        batch=2,
        rate=rate,
        schedule=sha(json.dumps(tasks).encode()),
        updates=len(tasks),
        normalization_years=6,
        years=years,
        total_years=sum(years.values()) * len(catalog.ARMS) * count,
        inputs=inputs[2],
        catalog=window_fit.CATALOG,
    )
    spec = dict(
        task="core29",
        mode=mode,
        roster=old["roster"],
        contract=contract,
        arms=list(catalog.ARMS),
        days=365 * max(years.values()),
        epochs=count,
        rate=rate,
        batch=2,
    )
    return spec, tasks, inputs


def check_replays(root):
    out = {}
    for mode in ("pre", "short"):
        folder = root / BASE / "control" / mode
        blob = (folder / "run.json").read_bytes()
        report = json.loads(blob)
        verify(
            replay.read(folder / "complete.json") == dict(run=sha(blob), updates=10)
            and report["control"]
            and report["mode"] == mode
            and report["network"] == replay.CONFIG
            and report["source"] == scripts(SOURCES)
            and report["contract"]["protocol"] == PLAN_SHA
            and report["completed"] == len(report["history"]) == 10
            and all(r["replay"]["pass_all"] for r in report["history"])
            and set(report["checkpoints"]) == set(map(str, replay.STEPS))
            and all(c["identical_files"] or c["numeric"]["pass_all"] for c in report["checks"].values())
            and report["checks"].keys() == report["checkpoints"].keys()
            and not (folder / "failure.json").exists(),
            "unverified capacity controls",
        )
        out[mode] = sha(blob)
    return out


def definition(root, task, mode, control=False):
    verify(sha(PLAN.read_bytes()) == PLAN_SHA, "capacity plan changed")
    net = configuration(task, mode, control)
    spec, tasks, inputs = original(root, mode) if task == "core29" else base.definition(root, task, mode)
    verify(len(tasks) == STEPS[task][mode != "pre"], "predeclared training budget")
    source = scripts(SOURCES)
    n = 3 * net["memory"] ** 2 + 422 * net["memory"] + 7344
    contract = spec["contract"]
    contract.update(
        source=source,
        protocol=PLAN_SHA,
        control=control,
        network=net,
        parameters=n,
        controls={} if control else check_replays(root),
    )
    if control:
        tasks = tasks[:10]
        contract.update(updates=10, total_years=sum(len(k) * 6 for _, k in tasks))
    spec.update(network=net, source=source, parameters=n, control=control)
    return spec, tasks, inputs


class Source(base.Source):
    """Inherit access to the original per-sample objective inputs, with an explicit cohort reader."""

    def __init__(self, args):
        from . import rooted_boundary

        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        verify(
            ids["physics"] == replay.PHYSICS
            and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and all(os.getenv(k) == v for k, v in replay.ENV.items()),
            "physical tree, interpreter or JAX environment",
        )
        self.spec, self.tasks, inputs = definition(args.root, args.task, args.mode, args.control)
        self.dataset = (
            catalog.TrainingWindows("core29", inputs, self.runtime, cache_size=32)
            if args.task == "core29"
            else base.Subset(self.spec, inputs, self.runtime)
        )
        self.years = self.spec["contract"]["years"]
        verify(list(self.dataset.rows) == list(self.years), "station order for normalization")
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={}, checks={})
        self.pre = args.mode == "pre"
        if self.pre:
            self.objective = rooted_fit.conditional
            self.record.update(components=list(rooted_boundary.TERMS), summary=["supply_gate_misses", "support_misses"])
        else:
            self.objective = checked_fit.preserve_checks(partial(core.objective, block=0))
            self.record.update(
                components=list(shared_fit.joint.TERMS[:5]) + list(rooted_boundary.TERMS),
                summary=list(shared_fit.joint.SUMMARY) + ["negative_days"],
            )


def verify_fit(root, fit, *, pre=False):
    """An M48 replay cannot be evaluated or used as an M96 starting point."""
    folder = Path(fit)
    r = replay.read(folder / "run.json")
    verify(
        (r["mode"] == "pre") == pre and r["control"] is False and not (folder / "failure.json").exists(), "invalid fit"
    )
    spec, tasks, _ = definition(root, r["task"], r["mode"])
    verify(
        r["completed"] == len(tasks)
        and replay.read(folder / "complete.json") == dict(run=replay.file_sha(folder / "run.json"), updates=len(tasks)),
        "unsealed fit",
    )
    base.check_record(folder, r, spec, tasks)
    if pre:
        verify(r["starting"] is None and r["pretrained"] is None, "pretraining must start from seed")
    else:
        parent = Path(r["pretrained"])
        old = verify_fit(root, parent, pre=True)
        verify(
            old["network"] == r["network"]
            and old["task"] == r["task"]
            and old["roster"] == r["roster"]
            and shared_assess.provenance(parent, None, r["roster"]) == r["starting"]
            and r["checkpoints"]["0"]["sha"] == r["starting"]["weights"],
            "pretraining chain",
        )
    return r


def initialize(args, source, init):
    import jax

    from . import rooted_boundary

    r = source.record
    if source.pre:
        verify(args.pretrained is None, "pretraining from seed")
        p = rooted_boundary.initialize(**r["network"])
        norm = jax.device_put(shared_data.normalize(source.dataset.normalization_samples()))
        r.update(starting=None, pretrained=None)
    else:
        if args.control:
            verify(args.pretrained is None, "historical starting point chosen by control")
            parent, _ = history(args.root, "pre")
        else:
            parent = args.pretrained
            verify(parent is not None, "missing M96 pretraining")
            prior = verify_fit(args.root, parent, pre=True)
            verify(prior["task"] == r["task"] and prior["roster"] == r["roster"], "pretrained cohort changed")
        p, norm, ck = rooted_boundary.load_fit(parent)
        verify(
            ck == shared_assess.provenance(parent, None, r["roster"]) and ck["network"] == r["network"],
            "pretrained network mismatch",
        )
        r.update(starting=ck, pretrained=str(parent.resolve()))
    verify(sum(x.size for x in jax.tree.leaves(p)) == r["parameters"], "GRU parameter count")
    if not args.resume:
        return p, norm, init(p)
    old = replay.read(args.resume / "run.json")
    verify(
        old["runtime"] == r["runtime"]
        and old["starting"] == r["starting"]
        and old["completed"] < len(source.tasks)
        and not (args.resume / "failure.json").exists()
        and not (args.resume / "complete.json").exists(),
        "only resume interrupted training",
    )
    base.check_record(args.resume, old, source.spec, source.tasks)
    saved, normalization, ck = rooted_boundary.load_fit(args.resume)
    jax.tree.map(np.testing.assert_array_equal, normalization, norm)
    entry = old["checkpoints"][str(ck["step"])]
    moments = shared_fit.load_tree(args.resume / entry["optimizer"], entry["optimizer_sha"], init(saved))
    for s in old["checkpoints"]:
        for name in window_fit.ck_files(int(s)):
            shutil.copyfile(args.resume / name, args.output / name)
    r.update(
        resume=dict(run=ck["report"], step=ck["step"], folder=str(args.resume.resolve())),
        history=old["history"],
        checkpoints=old["checkpoints"],
        checks=old["checks"],
    )
    return saved, norm, moments


def compare_step(row, source, baseline):
    i = row["step"]
    if source.pre:
        result = replay.compare_row(baseline["history"][i - 1], row, "conditional")
        verify(result["pass_all"], "historical conditional result")
        return {k: result[k] for k in ("count", "max_abs", "pass_all")}
    result = window_fit.check_row(row, i, source.tasks[i - 1], source.record["contract"], baseline["history"][i - 1])
    return dict(pass_all=True, **result)


def run(args):
    import jax

    from . import rooted_boundary

    worker = (parallel.Worker if args.mode == "pre" else window_fit.Worker)(FACTORY, (args,))
    source = worker.source
    r = source.record
    dest = args.output
    if args.control:
        _, baseline = history(args.root, args.mode)
    dest.mkdir(exist_ok=False, parents=True)
    init, update = shared_fit.optimizer(r["rate"])
    p, norm, moments = initialize(args, source, init)
    r["setup_cpu_s"] = process_time() - worker.cpu
    if source.pre:
        r["builds"]["6"] = worker.prepare(p, norm, source.tasks[0][1][0])
    else:
        worker.prepare_windows(p, norm)

    def persist(i):
        verify(source.proc.cpu_affinity() == [args.cpu], "changed affinity")
        if str(i) not in r["checkpoints"]:
            weights, opt = window_fit.ck_files(i)
            digest = shared_fit.fit.save(dest / weights, p, norm)
            od = shared_fit.save_tree(dest / opt, moments)
            jax.tree.map(
                np.testing.assert_array_equal, (p, norm), rooted_boundary.restore(dest / weights, digest, r["network"])
            )
            jax.tree.map(np.testing.assert_array_equal, moments, shared_fit.load_tree(dest / opt, od, moments))
            if not source.pre and i == 0:
                verify(digest == r["starting"]["weights"], "changed initial weights")
            entry = dict(file=weights, sha=digest, optimizer=opt, optimizer_sha=od)
            r["checkpoints"][str(i)] = entry
            if args.control:
                check = {}
                reference = baseline["checkpoints"][str(i)]
                folder, _ = history(args.root, args.mode)
                for name, key, k in ((weights, "file", "sha"), (opt, "optimizer", "optimizer_sha")):
                    path = folder / reference[key]
                    verify(replay.file_sha(path) == reference[k], "historical checkpoint identity")
                    if entry[k] != reference[k]:
                        check[k] = window_fit.compare_archive(dest / name, path)
                r["checks"][str(i)] = dict(identical_files=not check, numeric=replay.summarize(list(check.values())))
        r.update(completed=i, **worker.finish())
        write(dest / "run.json", r)
        print(args.task, args.mode, i, round(r["cpu_s"], 1), round(r["wall_s"], 1), round(r["peak_mib"], 1), flush=True)

    offset = len(r["history"])
    persist(offset)
    for i, (epoch, keys) in enumerate(source.tasks[offset:], offset + 1):
        tick, cpu = perf_counter(), process_time()
        try:
            pair = parallel.ordered_batch(worker, None, p, norm, keys)
            for (v, _), key in zip(pair, keys, strict=True):
                if source.pre:
                    v["years"] = 6
                base.validate_example(v, key, r["contract"])
            p, moments, gn, dn, examples, _ = parallel.apply_batch(p, moments, pair, update)
            row = dict(
                step=i,
                epoch=epoch,
                examples=list(examples),
                norm=gn,
                update=dn,
                loss=float(np.mean([v["loss"] for v in examples])),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - tick,
            )
            if args.control:
                row["replay"] = compare_step(row, source, baseline)
            r["history"].append(row)
            if base.keep(i, source.tasks):
                persist(i)
        except Exception as exc:
            write(
                dest / "failure.json",
                dict(
                    step=i,
                    epoch=epoch,
                    keys=keys,
                    last_saved=r["completed"],
                    reason=f"{type(exc).__name__}: {exc}",
                    **worker.finish(),
                ),
            )
            raise
    spec, tasks, _ = definition(args.root, args.task, args.mode, args.control)
    base.check_record(dest, replay.read(dest / "run.json"), spec, tasks)
    if r["pretrained"]:
        verify(replay.file_sha(Path(r["pretrained"]) / "run.json") == r["starting"]["report"], "changed pretraining")
    r.update(**worker.finish())
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.task, args.mode, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "pretrained", "resume"):
        cli.add_argument("--" + name, type=Path, required=name in ("root", "cache", "output"))
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--task", choices=TASKS, required=True)
    cli.add_argument("--mode", choices=base.MODES, required=True)
    cli.add_argument("--control", action="store_true")
    run(cli.parse_args())
