"""C1 controlled comparison of 24-year training coverage and recurrent memory width."""

import argparse
import os
from functools import partial
from pathlib import Path
from time import process_time

import numpy as np

from . import bridge_expand_fit as expand
from . import training_replay as replay
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

batch, parents, data = expand.batch, expand.parents, expand.data
PLAN = Path(__file__).with_name("BRIDGE_SCALE_PROTOCOL.md")
PLAN_SHA = "b45f3b5878fd6e86c0dd72099d7213aeb06ddea7cf1bfbbe6856ef27000ae5cd"
BASE = expand.paired.BASE / "scale"
SEEDS = (43, 71)
PHASES = expand.PHASES
MODELS = {"m96x20": ("m96", 20), "m48x36": ("m48", 36), "m96x36": ("m96", 36)}
SOURCES = tuple(dict.fromkeys((*expand.SOURCES, "bridge_scale_fit")))
FACTORY = "research.monthly_coarse_graining.bridge_scale_fit:Source"
M96_HISTORICAL = {
    43: "c11491e9724cee41ce147e86cc52264d364b5ad0509a3dac059afd8136d23c32",
    71: "807529ccabdffa159ecb4a1753c54422c1149cd8998ec63e28f74f23213aad92",
}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "resume"):
        parser.add_argument("--" + key, type=Path, required=key != "resume")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--name", choices=tuple(MODELS), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


def folder(root, phase, name, seed):
    verify(phase in PHASES and name in MODELS and seed in SEEDS, "C1 registered fit")
    root = Path(root)
    if phase == "control":
        if name == "m48x36":
            return expand.folder(root, "control", seed)
        name = "m96x20"
    return root / BASE / phase / name / str(seed)


def historical(root, family, seed):
    verify(family in ("m48", "m96") and seed in SEEDS, "C1 archived 8-long fit")
    return Path(root) / batch.BASE / "fit/extended/expanded" / family / str(seed)


def historical_receipt(family, seed):
    from .bridge_trace import REPORTS

    return M96_HISTORICAL[seed] if family == "m96" else REPORTS["extended", seed]


def exposure(tasks, years20, years, target):
    """Check the actual number of admitted long windows and unchanged 58-site order."""
    count = sum(v == 24 for v in years.values())
    new = [s for s in years if years[s] == 24 and years20[s] == 6]
    verify(
        target in (20, 36)
        and list(years20) == list(years)
        and len(years) == 58
        and set(years20.values()) == set(years.values()) == {6, 24}
        and sum(v == 24 for v in years20.values()) == 20
        and all(years[s] >= years20[s] for s in years)
        and ((count == 20 and not new) if target == 20 else (28 <= count <= 36 and count == 20 + len(new)))
        and len(tasks) == 1450
        and all(len(keys) == 2 for _, keys in tasks),
        "C1 long-window coverage or batch schedule",
    )
    total = sum(years[s] for _, keys in tasks for s, _ in keys)
    verify(total == 35400 + 900 * len(new), "C1 actual arm-year exposure")
    return new, total


def definition(root, seed, phase, name):
    verify(phase in PHASES and name in MODELS and seed in SEEDS and replay.file_sha(PLAN) == PLAN_SHA, "C1 protocol")
    root = Path(root)
    family, target = MODELS[name]
    if phase == "control" and family == "m48":
        return expand.definition(root, seed, phase)
    spec, tasks, inputs, reference = batch.definition(root, "expanded", "extended", family, seed)
    old_path = historical(root, family, seed)
    old, report = expand.paired.sealed_historical(old_path, spec, tasks, historical_receipt(family, seed))
    trained = spec["contract"]["years"]
    verify(
        len(trained) == 58
        and sum(v == 24 for v in trained.values()) == 8
        and set(trained.values()) == {6, 24}
        and len(tasks) == 1450
        and spec["contract"]["total_years"] == 24600
        and spec["contract"]["normalization_years"] == 6
        and spec["network"] == dict(width=24, memory=96 if family == "m96" else 48, seed=seed)
        and spec["parameters"] == batch.seed_fit.COUNTS[family]
        and spec["starting"]["step"] == 2900
        and spec["offset"] == 0
        and spec["rate"] == 0.00025
        and spec["epochs"] == 10
        and spec["batch"] == 2
        and old["contract"]["schedule"] == parents.digest(tasks),
        "C1 8-long archive, exact pretraining and original optimizer",
    )

    def build(
        stage, model, plan, years, source_ids, *, expansion=None, teacher=None, zero=None, pilot=None, additions=()
    ):
        fields = dict(
            phase=stage, name=model, control=stage == "control", objective="expand", source=scripts(source_ids)
        )
        contract = dict(
            spec["contract"],
            **fields,
            protocol=PLAN_SHA,
            original_protocol=spec["contract"]["protocol"],
            original_fit=report,
            selection=data.SELECTION,
            expansion=expansion,
            scale_teacher=teacher,
            added_sites=list(additions),
            long_stations=sum(n == 24 for n in years.values()),
            zero_control=zero,
            pilot=pilot,
            years=years,
            updates=len(plan),
            schedule=parents.digest(plan),
            total_years=sum(years[s] for _, keys in plan for s, _ in keys),
        )
        return dict(spec, **fields, contract=contract, components=old["components"], summary=old["summary"])

    if family == "m96":
        control = build("control", "m96x20", tasks[:5], trained, SOURCES)
    else:
        control, control_tasks, _, _, _ = expand.definition(root, seed, "control")
        verify(control_tasks == tasks[:5], "C1 reuse matched B15 control order")
    if phase == "control":
        return control, tasks[:5], inputs, reference, old
    path = folder(root, "control", name, seed)
    record, zero = expand.sealed(path, control, tasks[:5])
    verify(
        record["comparison"] == expand.compare_control(record, old, tasks[:5], path, old_path), "C1 historical replay"
    )
    summary, expansion = data.accepted(root)
    inputs, years20 = data.augment(root, inputs, trained, summary, expansion)
    verify(summary["counts"]["admitted"] == 12 and sum(v == 24 for v in years20.values()) == 20, "C1 fixed B15 catalog")
    site = next(r["site"] for r in summary["rows"] if r["status"] == "admitted")
    years, teacher, names = years20, None, SOURCES
    if target == 36:
        from . import bridge_scale_data as extra

        inputs, years, teacher = extra.augment(root, inputs, years20)
        names = (*SOURCES, "bridge_scale_data")
    additions, total = exposure(tasks, years20, years, target)
    if target == 36:
        verify(isinstance(teacher, str) and len(teacher) == 64, "C1 verified new teacher")
        site = additions[0]
    sample = expand.pilot_plan(tasks, years, site)
    linkage = dict(expansion=expansion, teacher=teacher, zero=zero, additions=additions)
    pilot = build("pilot", name, sample, years, names, **linkage)
    if phase == "pilot":
        return pilot, sample, inputs, reference, old
    trial, digest = expand.sealed(folder(root, "pilot", name, seed), pilot, sample)
    expand.check_pilot(trial, sample, site)
    result = build("fit", name, tasks, years, names, **linkage, pilot=digest)
    verify(
        result["contract"]["total_years"] == total and result["contract"]["schedule"] == old["contract"]["schedule"],
        "C1 fit exposure and order",
    )
    return result, tasks, inputs, reference, old


def verify_fit(root, path):
    root, path = Path(root), Path(path)
    name, seed = path.parent.name, int(path.name)
    verify(path.resolve() == folder(root, "fit", name, seed).resolve(), "C1 final fit only")
    spec, tasks, _, _, _ = definition(root, seed, "fit", name)
    return expand.sealed(path, spec, tasks)[0]


class Source(expand.scale_base_fit.Source):
    def __init__(self, args):
        from . import training_probe

        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.reference, self.old = definition(
            args.root, args.seed, args.phase, args.name
        )
        self.dataset = expand.scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years)
            and set(self.dataset.extended) == {s for s, n in self.years.items() if n == 24}
            and self.spec["expected_runtime"] == self.runtime,
            "C1 registered training data and runtime",
        )
        self.pre = False
        self.objective = expand.checked_fit.preserve_checks(partial(training_probe.objective, block=0))
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})


def run(args):
    import jax

    verify(
        args.output.resolve() == folder(args.root, args.phase, args.name, args.seed).resolve()
        and not args.output.exists()
        and (args.resume is None or args.phase == "fit")
        and not (args.phase == "control" and args.name == "m48x36"),
        "C1 registered run; M48 uses the existing B15 control",
    )
    worker = expand.window_fit.Worker(FACTORY, (args,))
    source, dest = worker.source, args.output
    r, tasks = source.record, source.tasks
    dest.mkdir(parents=True, exist_ok=False)
    init, update = expand.shared_fit.optimizer(r["rate"])
    p, norm, moments = batch.initialize(args, source, init)
    if args.phase == "pilot":
        site = tasks[0][1][1][0]
        r["prefix"] = data.pilot_inputs(source.dataset, site)
    r["setup_cpu_s"] = process_time() - worker.cpu
    worker.prepare_windows(p, norm)

    def info():
        return dict(**worker.finish(), peak_private_mib=source.proc.memory_info().peak_pagefile / 2**20)

    def persist(i):
        verify(source.proc.cpu_affinity() == [args.cpu], "changed CPU affinity")
        if str(i) not in r["checkpoints"]:
            name, opt = expand.window_fit.ck_files(i)
            digest = expand.shared_fit.fit.save(dest / name, p, norm)
            od = expand.shared_fit.save_tree(dest / opt, moments)
            r["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
            jax.tree.map(np.testing.assert_array_equal, (p, norm, moments), parents.restore(dest, r, i))
            if i == r["offset"]:
                verify(dict(sha=digest, optimizer_sha=od) == r["initial"], "C1 initial weights, normalization and Adam")
        r.update(completed=i, **info())
        write(dest / "run.json", r)
        print(
            "C1",
            args.name,
            args.phase,
            args.seed,
            i,
            round(r["cpu_s"], 2),
            round(r["wall_s"], 2),
            round(r["peak_mib"], 1),
            flush=True,
        )

    offset = r["offset"] + len(r["history"])
    persist(offset)
    for i, task in enumerate(tasks[offset:], offset + 1):
        try:
            new, state, row, grads = expand.update_once(worker, p, norm, moments, update, i, task)
            if r["control"]:
                row["replay"] = expand.window_fit.check_row(
                    row, i, task, dict(r["contract"], mode="short"), source.old["history"][i - 1]
                )
            if args.phase == "pilot":
                twin, second, again, repeated = expand.update_once(worker, p, norm, moments, update, i, task)
                evidence = expand.window_fit.check_row(again, i, task, dict(r["contract"], mode="short"), row)
                r["repeat"] = dict(
                    row=evidence, tree=replay.compare_tree((new, state, grads), (twin, second, repeated))
                )
            p, moments = new, state
            r["history"].append(row)
            if batch.keep(i, r["offset"], tasks):
                persist(i)
        except Exception as exc:
            write(
                dest / "failure.json",
                dict(step=i, epoch=task[0], keys=task[1], last_saved=r["completed"], reason=repr(exc), **info()),
            )
            raise
    if r["control"]:
        r["comparison"] = expand.compare_control(r, source.old, tasks, dest, historical(args.root, "m96", args.seed))
    if args.phase == "pilot":
        expand.check_pilot(r, tasks, site)
    spec, plan, _, _, _ = definition(args.root, args.seed, args.phase, args.name)
    batch.check_record(dest, replay.read(dest / "run.json"), spec, plan)
    r.update(**info())
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.name, args.phase, args.seed, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    args = options()
    os.environ.update(replay.ENV)
    run(args)
