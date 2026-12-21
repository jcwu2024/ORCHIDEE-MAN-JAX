"""Two registered comparisons, reusing the original checked objective and exact optimizer state."""

import argparse
import shutil
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import batch_parents as parents
from . import checked_fit, scale_base_fit, seed_fit, shared_fit, training_catalog, training_parallel, window_fit
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN, PLAN_SHA, BASE = parents.PLAN, parents.PLAN_SHA, parents.BASE
SOURCES = parents.SOURCES + ("batch_fit",)
FACTORY = "research.monthly_coarse_graining.batch_fit:Source"
MODES = ("more", "extended")


def bounds(task, mode, seed, control):
    verify(task in seed_fit.SITES and mode in MODES and seed in parents.SEEDS, "unregistered fit")
    n = 730 if task == "core29" else 1450
    if control:
        verify(seed == 17 and task == ("core29" if mode == "more" else "expanded"), "control identity")
        return (5, 10) if mode == "more" else (0, 5)
    if mode == "more":
        return n, n + n // 2
    verify(task == "expanded" and seed in seed_fit.SEEDS, "only the two pending long repeats")
    return 0, n


def control_path(root, family, mode):
    return root / BASE / "control" / family / mode


def control_proof(root, family, mode):
    folder = control_path(root, family, mode)
    r = replay.read(folder / "run.json")
    task = "core29" if mode == "more" else "expanded"
    begin, end = bounds(task, mode, 17, True)
    report = replay.file_sha(folder / "run.json")
    verify(
        r["control"] is True
        and r["contract"]["protocol"] == PLAN_SHA
        and r["source"] == scripts(SOURCES)
        and r["variant"] == family
        and r["mode"] == mode
        and r["task"] == task
        and r["contract"]["seed"] == 17
        and r["completed"] == end
        and r["offset"] == begin
        and len(r["history"]) == 5
        and all(
            row["step"] == i and row["replay"]["max_abs"] <= replay.ATOL
            for i, row in enumerate(r["history"], begin + 1)
        )
        and r["comparison"]["pass_all"]
        and r["comparison"]["max_abs"] <= replay.ATOL
        and replay.read(folder / "complete.json") == {"run": report, "updates": end}
        and not (folder / "failure.json").exists(),
        "missing or changed numerical control",
    )
    check_files(folder, r)
    return report


def definition(root, task, mode, family, seed, control=False):
    begin, end = bounds(task, mode, seed, control)
    verify(family in seed_fit.COUNTS and sha(PLAN.read_bytes()) == PLAN_SHA, "registered candidate")
    audit, digest = parents.verify_audit(root / BASE / "parents")
    row = next(v for v in audit["cases"] if (v["family"], v["task"], v["seed"]) == (family, task, seed))
    spec, _, inputs = parents.definition(root, task, "short" if mode == "more" else "extended")
    paths, short, prior_hash = parents.archived(root, family, task, seed)
    verify(
        prior_hash == row["joint"] and spec["roster"] == short["roster"] and short["runtime"] == audit["runtime"],
        "different short reference",
    )
    contract = spec["contract"]
    sites = list(contract["years"])
    epochs = 15 if mode == "more" else 10
    plan = parents.schedule(sites, seed, epochs)
    verify(
        parents.digest(plan) == row["full_order" if mode == "more" else "short_order"]
        and parents.digest(plan[: short["completed"]]) == row["short_order"]
        and list(short["contract"]["years"]) == sites
        and spec["rate"] == short["rate"] == 0.00025,
        "paired schedule, order or learning rate",
    )
    base_path, reference, reference_hash = paths["fit"], short, prior_hash
    if mode == "extended" and control:
        long_paths, reference, reference_hash = parents.archived(root, family, task, seed, extended=True)
        base_path = long_paths["fit"]
        verify(
            reference["starting"] == short["starting"]
            and reference["contract"]["years"] == contract["years"]
            and reference["contract"]["schedule"] == row["short_order"],
            "original extended fit",
        )
    net = short["network"]
    sources = scripts(SOURCES)
    fields = dict(
        variant=family,
        network=net,
        control=control,
        parameters=seed_fit.COUNTS[family],
        source=sources,
        mode=mode,
        epochs=epochs,
    )
    contract.update(
        **fields,
        protocol=PLAN_SHA,
        seed=seed,
        schedule=parents.digest(plan),
        updates=end,
        audit=digest,
        short=prior_hash,
        reference=reference_hash,
        control_report=None if control else control_proof(root, family, mode),
        total_years=sum(contract["years"][s] for _, keys in plan[begin:end] for s, _ in keys),
    )
    spec.update(
        **fields,
        offset=begin,
        starting=short["starting"],
        pretrained=str(paths["pre"]),
        parent_path=str(base_path),
        expected_runtime=audit["runtime"],
        initial={k: reference["checkpoints"][str(begin)][k] for k in ("sha", "optimizer_sha")},
    )
    return spec, plan[:end], inputs, reference


class Source(scale_base_fit.Source):
    def __init__(self, args):
        from . import architecture_model, rooted_boundary, training_probe

        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.reference = definition(
            args.root, args.task, args.mode, args.variant, args.seed, args.control
        )
        self.dataset = (
            training_catalog.TrainingWindows("core29", inputs, self.runtime, cache_size=32)
            if args.task == "core29"
            else scale_base_fit.Subset(self.spec, inputs, self.runtime)
        )
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years) and self.spec["expected_runtime"] == self.runtime,
            "training order or numerical runtime changed",
        )
        self.pre = False
        fn = (
            partial(architecture_model.objective, variant=args.variant)
            if "variant" in self.spec["network"]
            else partial(training_probe.objective, block=0)
        )
        self.objective = checked_fit.preserve_checks(fn)
        self.record = dict(
            **ids,
            **self.spec,
            runtime=self.runtime,
            checkpoints={},
            history=[],
            builds={},
            components=list(shared_fit.joint.TERMS[:5]) + list(rooted_boundary.TERMS),
            summary=list(shared_fit.joint.SUMMARY) + ["negative_days"],
        )


def keep(i, offset, tasks):
    # Every 36 updates at most are exposed to a process interruption.
    return i == offset or (i - offset) % 36 == 0 or scale_base_fit.keep(i, tasks)


def check_files(folder, r):
    for index, entry in r["checkpoints"].items():
        for name, key, digest in zip(
            window_fit.ck_files(int(index)), ("file", "optimizer"), ("sha", "optimizer_sha"), strict=True
        ):
            verify(entry[key] == name and replay.file_sha(folder / name) == entry[digest], "changed checkpoint")


def check_record(folder, r, spec, tasks):
    start, n = r["offset"], r["completed"]
    verify(
        all(r[k] == v for k, v in spec.items())
        and r["physics"] == replay.PHYSICS
        and r["precision"] == "float64"
        and r["backend"] == "cpu"
        and r["runtime"] == spec["expected_runtime"]
        and start <= n <= len(tasks)
        and n - start == len(r["history"])
        and keep(n, start, tasks),
        "different fit or incomplete history",
    )
    verify(
        set(r["checkpoints"]) == {str(i) for i in range(start, n + 1) if keep(i, start, tasks)}
        and all(r["checkpoints"][str(start)][k] == v for k, v in spec["initial"].items()),
        "checkpoint schedule or origin",
    )
    for i, row in enumerate(r["history"], start + 1):
        window_fit.check_row(row, i, tasks[i - 1], r["contract"], None)
    check_files(folder, r)


def verify_fit(root, fit):
    folder = Path(fit)
    r = replay.read(folder / "run.json")
    spec, tasks, _, _ = definition(root, r["task"], r["mode"], r["variant"], r["contract"]["seed"])
    verify(
        r["completed"] == len(tasks)
        and not (folder / "failure.json").exists()
        and replay.read(folder / "complete.json") == dict(run=replay.file_sha(folder / "run.json"), updates=len(tasks)),
        "unsealed scientific fit",
    )
    check_record(folder, r, spec, tasks)
    return r


def initialize(args, source, init):
    import jax

    r = source.record
    base = Path(r["parent_path"])
    start = r["offset"]
    p, norm, moments = parents.restore(base, source.reference, start)
    if r["mode"] == "extended":
        pre = Path(r["pretrained"])
        parent = replay.read(pre / "run.json")
        verify(
            replay.file_sha(pre / "run.json") == r["starting"]["report"]
            and parent["completed"] == r["starting"]["step"] == 2900
            and r["initial"]["sha"] == r["starting"]["weights"],
            "wrong initial long-window fit",
        )
        original, scale = parents.seed_summary.checkpoint(pre, parent, 2900)
        jax.tree.map(np.testing.assert_array_equal, (original, scale, init(original)), (p, norm, moments))
        p, norm, moments = original, scale, init(original)
    if args.resume is None:
        return p, norm, moments
    prior = args.resume
    old = replay.read(prior / "run.json")
    verify(
        not r["control"]
        and not (prior / "failure.json").exists()
        and not (prior / "complete.json").exists()
        and old["completed"] < len(source.tasks),
        "only resume unfinished runs",
    )
    check_record(prior, old, source.spec, source.tasks)
    p, scale, moments = parents.restore(prior, old, old["completed"])
    jax.tree.map(np.testing.assert_array_equal, scale, norm)
    for i in old["checkpoints"]:
        for name in window_fit.ck_files(int(i)):
            shutil.copyfile(prior / name, args.output / name)
    r.update(
        history=old["history"],
        checkpoints=old["checkpoints"],
        resume=dict(folder=str(prior.resolve()), step=old["completed"], report=replay.file_sha(prior / "run.json")),
    )
    return p, norm, moments


def run(args):
    import jax

    worker = window_fit.Worker(FACTORY, (args,))
    source, dest = worker.source, args.output
    r, tasks = source.record, source.tasks
    if r["control"]:
        verify(dest.resolve() == control_path(args.root, args.variant, args.mode).resolve(), "registered control path")
    dest.mkdir(parents=True, exist_ok=False)
    init, update = shared_fit.optimizer(r["rate"])
    p, norm, moments = initialize(args, source, init)
    r["setup_cpu_s"] = process_time() - worker.cpu
    worker.prepare_windows(p, norm)

    def persist(i):
        verify(source.proc.cpu_affinity() == [args.cpu], "changed CPU affinity")
        if str(i) not in r["checkpoints"]:
            name, opt = window_fit.ck_files(i)
            digest = shared_fit.fit.save(dest / name, p, norm)
            od = shared_fit.save_tree(dest / opt, moments)
            r["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
            jax.tree.map(np.testing.assert_array_equal, (p, norm, moments), parents.restore(dest, r, i))
            if i == r["offset"]:
                verify(
                    dict(sha=digest, optimizer_sha=od) == r["initial"], "initial weights, normalization or Adam changed"
                )
        r.update(completed=i, **worker.finish())
        write(dest / "run.json", r)
        print(
            args.variant,
            args.task,
            args.mode,
            args.seed,
            i,
            round(r["cpu_s"], 2),
            round(r["wall_s"], 2),
            round(r["peak_mib"], 1),
            flush=True,
        )

    offset = r["offset"] + len(r["history"])
    persist(offset)
    for i, (epoch, keys) in enumerate(tasks[offset:], offset + 1):
        tick, cpu = perf_counter(), process_time()
        try:
            pair = training_parallel.ordered_batch(worker, None, p, norm, keys)
            p, moments, gn, dn, examples, _ = training_parallel.apply_batch(p, moments, pair, update)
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
            if r["control"]:
                row["replay"] = window_fit.check_row(
                    row, i, tasks[i - 1], dict(r["contract"], mode="short"), source.reference["history"][i - 1]
                )
            r["history"].append(row)
            if keep(i, r["offset"], tasks):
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
    if r["control"]:
        ref = parents.restore(Path(r["parent_path"]), source.reference, len(tasks))
        r["comparison"] = replay.compare_tree(ref, (p, norm, moments))
        verify(r["comparison"]["pass_all"], "replay of model, normalization or Adam failed")
    spec, plan, _, _ = definition(args.root, args.task, args.mode, args.variant, args.seed, args.control)
    check_record(dest, replay.read(dest / "run.json"), spec, plan)
    r.update(**worker.finish())
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.variant, args.task, args.mode, args.seed, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "resume"):
        cli.add_argument("--" + key, type=Path, required=key != "resume")
    cli.add_argument("--control", action="store_true")
    cli.add_argument("--task", choices=tuple(seed_fit.SITES), required=True)
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--seed", type=int, choices=parents.SEEDS, required=True)
    cli.add_argument("--variant", choices=tuple(seed_fit.COUNTS), required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
