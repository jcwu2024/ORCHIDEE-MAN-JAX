"""Paired initialization and sample-order repeats on the two frozen six-year cohorts."""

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

from . import architecture_fit as architecture
from . import capacity_fit as capacity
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

PLAN = Path(__file__).with_name("SEED_PROTOCOL.md")
PLAN_SHA = "97cf7a18174e7507bfc87f70bf81730f4b4eacd92626e18706bd921433bcc67d"
BASE = window_fit.BASE / "seed_d83a828f"
SOURCES = tuple(dict.fromkeys(architecture.SOURCES + ("seed_fit",)))
FACTORY = "research.monthly_coarse_graining.seed_fit:Source"
COUNTS = {"m48": 34512, "m96": 75504, "attention": 34680, "timescale": 34512}
SITES = {"core29": 29, "expanded": 58}
SEEDS = (43, 71)
MODES = ("pre", "short")


def configuration(task, mode, variant, seed):
    verify(task in SITES and mode in MODES and variant in COUNTS, "only registered six-year cohorts")
    verify(seed in SEEDS or (seed == 17 and task == "core29"), "unsupported seed or control")
    net = dict(seed=seed, width=24, memory=96 if variant == "m96" else 48)
    if variant in ("attention", "timescale"):
        net["variant"] = variant
    return net


def schedule(sites, task, mode, seed):
    configuration(task, mode, "m48", seed)
    verify(len(set(sites)) == len(sites) == SITES[task], "cohort length")
    epochs = 20 if mode == "pre" else 10
    tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), epochs, seed, 2))
    check = Counter((site, arm) for site in sites for arm in catalog.ARMS)
    for epoch in range(1, epochs + 1):
        verify(Counter(k for e, keys in tasks if e == epoch for k in keys) == check, "incomplete scheduled epoch")
    verify(len(tasks) == capacity.STEPS[task][mode != "pre"], "unmatched step budget")
    return tasks


def reference(root, variant, mode):
    """Only a completed original seed-17 fit is an eligible reference."""
    if variant == "m48":
        return capacity.history(root, mode)
    module, path = (capacity, capacity.BASE) if variant == "m96" else (architecture, architecture.BASE / variant)
    folder = root / path / "fit" / "core29" / mode
    r = module.verify_fit(root, folder, pre=mode == "pre")
    verify(
        r["network"] == configuration("core29", mode, variant, 17) and r["task"] == "core29" and r["mode"] == mode,
        "wrong first-pass reference",
    )
    return folder, r


def controls(root, variant):
    records = {}
    for mode in MODES:
        folder = root / BASE / variant / "control" / mode
        raw = (folder / "run.json").read_bytes()
        r = json.loads(raw)
        controls_ok(r, mode, variant)
        verify(
            replay.read(folder / "complete.json") == dict(run=sha(raw), updates=10)
            and not (folder / "failure.json").exists(),
            "unsealed control",
        )
        for step, entry in r["checkpoints"].items():
            for file, k, digest in zip(
                window_fit.ck_files(int(step)), ("file", "optimizer"), ("sha", "optimizer_sha"), strict=True
            ):
                verify(file == entry[k] and replay.file_sha(folder / file) == entry[digest], "changed replay files")
        records[mode] = sha(raw)
    return records


def controls_ok(r, mode, variant):
    verify(
        r["control"] is True
        and r["task"] == "core29"
        and r["mode"] == mode
        and r["variant"] == variant
        and r["network"] == configuration("core29", mode, variant, 17)
        and r["parameters"] == COUNTS[variant]
        and r["contract"]["protocol"] == PLAN_SHA
        and r["contract"]["seed"] == 17
        and r["source"] == scripts(SOURCES)
        and r["physics"] == replay.PHYSICS
        and r["completed"] == len(r["history"]) == 10
        and all(row["step"] == i and row["replay"]["pass_all"] for i, row in enumerate(r["history"], 1))
        and r["checks"].keys() == r["checkpoints"].keys() == set(map(str, replay.STEPS))
        and all(c["identical_files"] or c["numeric"]["pass_all"] for c in r["checks"].values()),
        "missing zero-change replay",
    )


def definition(root, task, mode, variant, seed):
    verify(sha(PLAN.read_bytes()) == PLAN_SHA, "changed repeat protocol")
    net = configuration(task, mode, variant, seed)
    spec, original, inputs = capacity.original(root, mode) if task == "core29" else base.definition(root, task, mode)
    contract = spec["contract"]
    full = schedule(list(contract["years"]), task, mode, seed)
    verify(set(contract["years"].values()) == {6} and (original == full) == (seed == 17), "window or sample order")
    control = seed == 17
    tasks = full[:10] if control else full
    fields = dict(variant=variant, control=control, source=scripts(SOURCES), parameters=COUNTS[variant], network=net)
    spec.update(**fields)
    contract.update(
        **fields,
        seed=seed,
        protocol=PLAN_SHA,
        schedule=sha(json.dumps(tasks).encode()),
        updates=len(tasks),
        total_years=sum(len(keys) * 6 for _, keys in tasks),
        controls={} if control else controls(root, variant),
    )
    return spec, tasks, inputs


def initial(network):
    from . import architecture_network, rooted_boundary

    if "variant" in network:
        return architecture_network.initialize(**network)
    return rooted_boundary.initialize(**network)


def restore(path, digest, network):
    from .daily_boundary import Norm, Scale

    def scale(n):
        return Scale(np.zeros(n), np.ones(n))

    verify(any(network == configuration("core29", "pre", v, network["seed"]) for v in COUNTS), "unknown repeat layout")
    p, norm = shared_fit.load_tree(path, digest, (initial(network), Norm(scale(13), scale(()), scale(11))))
    verify(all(np.all(s.divisor > 0) for s in norm), "invalid normalization")
    return p, norm


class Source(base.Source):
    """Inherit access to the original per-sample objective inputs, with an explicit cohort reader."""

    def __init__(self, args):
        from . import architecture_model, rooted_boundary

        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        verify(
            ids["physics"] == replay.PHYSICS
            and args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
            and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and all(os.getenv(k) == v for k, v in replay.ENV.items()),
            "physical tree, interpreter or JAX environment",
        )
        self.spec, self.tasks, inputs = definition(args.root, args.task, args.mode, args.variant, args.seed)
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
            self.objective = (
                partial(architecture_model.conditional, variant=args.variant)
                if "variant" in self.spec["network"]
                else rooted_fit.conditional
            )
            self.record.update(components=list(rooted_boundary.TERMS), summary=["supply_gate_misses", "support_misses"])
        else:
            objective = (
                partial(architecture_model.objective, variant=args.variant)
                if "variant" in self.spec["network"]
                else partial(core.objective, block=0)
            )
            self.objective = checked_fit.preserve_checks(objective)
            self.record.update(
                components=list(shared_fit.joint.TERMS[:5]) + list(rooted_boundary.TERMS),
                summary=list(shared_fit.joint.SUMMARY) + ["negative_days"],
            )


def verify_fit(root, fit, *, pre=False):
    """Neither a replay nor a different candidate is a valid training parent."""
    folder = Path(fit)
    r = replay.read(folder / "run.json")
    verify(
        (r["mode"] == "pre") == pre
        and r["control"] is False
        and r["variant"] in COUNTS
        and r["network"]["seed"] in SEEDS
        and not (folder / "failure.json").exists(),
        "invalid fit",
    )
    spec, tasks, _ = definition(root, r["task"], r["mode"], r["variant"], r["network"]["seed"])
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
            and old["variant"] == r["variant"]
            and old["runtime"] == r["runtime"]
            and old["task"] == r["task"]
            and old["roster"] == r["roster"]
            and shared_assess.provenance(parent, None, r["roster"]) == r["starting"]
            and r["checkpoints"]["0"]["sha"] == r["starting"]["weights"],
            "pretraining chain",
        )
    return r


def initialize(args, source, init):
    import jax

    r = source.record
    if source.pre:
        verify(args.pretrained is None, "pretraining from seed")
        p = initial(r["network"])
        norm = jax.device_put(shared_data.normalize(source.dataset.normalization_samples()))
        r.update(starting=None, pretrained=None)
    else:
        if r["control"]:
            verify(args.pretrained is None, "historical starting point chosen by control")
            parent, prior = reference(args.root, args.variant, "pre")
        else:
            parent = args.pretrained
            verify(parent is not None, "missing matching pretraining")
            prior = verify_fit(args.root, parent, pre=True)
            verify(
                prior["task"] == r["task"]
                and prior["roster"] == r["roster"]
                and prior["runtime"] == r["runtime"]
                and prior["network"] == r["network"],
                "pretrained cohort, seed or network changed",
            )
        ck = shared_assess.provenance(parent, None, r["roster"])
        entry = prior["checkpoints"][str(ck["step"])]
        p, norm = restore(parent / entry["file"], ck["weights"], r["network"])
        verify(
            entry["sha"] == ck["weights"]
            and ck["network"] == r["network"]
            and prior["completed"] == capacity.STEPS[r["task"]][0],
            "pretrained network mismatch",
        )
        r.update(starting=ck, pretrained=str(parent.resolve()))
    verify(sum(x.size for x in jax.tree.leaves(p)) == r["parameters"], "network parameter count")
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
    entry = old["checkpoints"][str(old["completed"])]
    saved, normalization = restore(args.resume / entry["file"], entry["sha"], r["network"])
    jax.tree.map(np.testing.assert_array_equal, normalization, norm)
    moments = shared_fit.load_tree(args.resume / entry["optimizer"], entry["optimizer_sha"], init(saved))
    for s in old["checkpoints"]:
        for name in window_fit.ck_files(int(s)):
            shutil.copyfile(args.resume / name, args.output / name)
    r.update(
        resume=dict(
            run=replay.file_sha(args.resume / "run.json"), step=old["completed"], folder=str(args.resume.resolve())
        ),
        history=old["history"],
        checkpoints=old["checkpoints"],
        checks=old["checks"],
    )
    return saved, norm, moments


def run(args):
    import jax

    worker = (parallel.Worker if args.mode == "pre" else window_fit.Worker)(FACTORY, (args,))
    source = worker.source
    r = source.record
    dest = args.output
    if r["control"]:
        reference_folder, baseline = reference(args.root, args.variant, args.mode)
        r["reference"] = replay.file_sha(reference_folder / "run.json")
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
            jax.tree.map(np.testing.assert_array_equal, (p, norm), restore(dest / weights, digest, r["network"]))
            jax.tree.map(np.testing.assert_array_equal, moments, shared_fit.load_tree(dest / opt, od, moments))
            if not source.pre and i == 0:
                verify(digest == r["starting"]["weights"], "changed initial weights")
            entry = dict(file=weights, sha=digest, optimizer=opt, optimizer_sha=od)
            r["checkpoints"][str(i)] = entry
            if r["control"]:
                check = {}
                ref = baseline["checkpoints"][str(i)]
                for name, key, k in ((weights, "file", "sha"), (opt, "optimizer", "optimizer_sha")):
                    path = reference_folder / ref[key]
                    verify(replay.file_sha(path) == ref[k], "historical checkpoint identity")
                    if entry[k] != ref[k]:
                        check[k] = window_fit.compare_archive(dest / name, path)
                r["checks"][str(i)] = dict(identical_files=not check, numeric=replay.summarize(list(check.values())))
        r.update(completed=i, **worker.finish())
        write(dest / "run.json", r)
        print(
            args.variant,
            args.task,
            args.seed,
            args.mode,
            i,
            round(r["cpu_s"], 1),
            round(r["wall_s"], 1),
            round(r["peak_mib"], 1),
            flush=True,
        )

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
            if r["control"]:
                row["replay"] = capacity.compare_step(row, source, baseline)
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
    spec, tasks, _ = definition(args.root, args.task, args.mode, args.variant, args.seed)
    base.check_record(dest, replay.read(dest / "run.json"), spec, tasks)
    if r["control"]:
        controls_ok(r, args.mode, args.variant)
        verify(replay.file_sha(reference_folder / "run.json") == r["reference"], "changed seed-17 archive")
    if r["pretrained"]:
        verify(replay.file_sha(Path(r["pretrained"]) / "run.json") == r["starting"]["report"], "changed pretraining")
    r.update(**worker.finish())
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.variant, args.task, args.mode, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "pretrained", "resume"):
        cli.add_argument("--" + name, type=Path, required=name in ("root", "cache", "output"))
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--task", choices=tuple(SITES), required=True)
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--variant", choices=tuple(COUNTS), required=True)
    cli.add_argument("--seed", type=int, choices=(17, *SEEDS), required=True)
    run(cli.parse_args())
