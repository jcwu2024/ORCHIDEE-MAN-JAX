"""B15b. Change only the admitted training windows for the original M48 joint fit."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import batch_fit as batch
from . import batch_parents as parents
from . import bridge_expand as study
from . import bridge_expand_data as data
from . import bridge_train as paired
from . import checked_fit, scale_base_fit, shared_fit, training_parallel, window_fit
from . import training_replay as replay
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(
    dict.fromkeys((*paired.SOURCES, *data.reference.SOURCES, *study.SOURCES, "bridge_expand_data", "bridge_expand_fit"))
)
FACTORY = "research.monthly_coarse_graining.bridge_expand_fit:Source"
PHASES = ("control", "pilot", "fit")


def folder(root, phase, seed):
    verify(phase in PHASES and seed in study.SEEDS, "B15b training identity")
    return Path(root) / study.STUDY / phase / str(seed)


def sealed(path, spec, tasks):
    r = replay.read(path / "run.json")
    digest = replay.file_sha(path / "run.json")
    verify(
        r["completed"] == len(tasks)
        and not (path / "failure.json").exists()
        and replay.read(path / "complete.json") == dict(run=digest, updates=len(tasks)),
        "B15b unsealed training record",
    )
    batch.check_record(path, r, spec, tasks)
    return r, digest


def compare_control(r, original, tasks, path, baseline):
    """Compare every diagnostic, and all saved weights, normalization and moments."""
    verify(
        len(tasks) == 5 and {e["years"] for t in r["history"] for e in t["examples"]} == {6, 24},
        "B15b historical replay must exercise both window lengths",
    )
    proofs = []
    for i, (row, task) in enumerate(zip(r["history"], tasks, strict=True)):
        proof = window_fit.check_row(row, i + 1, task, dict(r["contract"], mode="short"), original["history"][i])
        verify(proof == row["replay"], "B15b historical row changed")
        proofs.append(proof)
    checkpoints = {}
    for step in (0, 1, 5):
        reference = parents.restore(baseline, original, step)
        actual = parents.restore(path, r, step)
        ck = replay.compare_tree(reference, actual)
        verify(ck["pass_all"] and ck["max_abs"] <= replay.ATOL, "B15b original Adam or model changed")
        checkpoints[str(step)] = ck
    return dict(rows=proofs, checkpoints=checkpoints)


def pilot_plan(tasks, years, site):
    """Use one registered 6-year example and one new 24-year control in a disposable update."""
    short = next(k for _, keys in tasks for k in keys if years[k[0]] == 6)
    verify(years[site] == 24 and short[0] != site, "B15b pilot windows")
    return [(1, [short, (site, "base")])]


def check_pilot(r, tasks, site):
    verify(
        len(r["history"]) == len(tasks) == 1
        and tasks[0][1][1] == (site, "base")
        and [v["years"] for v in r["history"][0]["examples"]] == [6, 24]
        and set(r["prefix"]) == set(data.ARMS)
        and all(v["pass_all"] and v["count"] > 0 and v["max_abs"] <= replay.ATOL for v in r["prefix"].values())
        and r["repeat"]["row"]["max_abs"] <= replay.ATOL
        and r["repeat"]["row"]["count"] > 0
        and r["repeat"]["tree"]["pass_all"]
        and r["repeat"]["tree"]["count"] > 0
        and r["repeat"]["tree"]["max_abs"] <= replay.ATOL
        and r["history"][0]["update"] > 0,
        "B15b real-label or repeated update check",
    )


def definition(root, seed, phase):
    from .bridge_trace import REPORTS

    verify(
        phase in PHASES and seed in study.SEEDS and data.reference.sha(study.PLAN) == study.PROTOCOL, "B15b protocol"
    )
    spec, tasks, inputs, reference = batch.definition(root, "expanded", "extended", "m48", seed)
    old_path = paired.historical(root, seed)
    old, report = paired.sealed_historical(old_path, spec, tasks, REPORTS["extended", seed])
    verify(
        spec["contract"]["total_years"] == 24600
        and len(tasks) == 1450
        and spec["parameters"] == 34512
        and spec["network"] == dict(width=24, memory=48, seed=seed)
        and spec["contract"]["normalization_years"] == 6,
        "B15b original M48",
    )
    trained = spec["contract"]["years"]
    sources = scripts(SOURCES)

    def build(stage, plan, years, expansion=None, zero=None, trial=None):
        fields = dict(phase=stage, control=stage == "control", objective="expand", source=sources)
        contract = dict(
            spec["contract"],
            **fields,
            protocol=study.PROTOCOL,
            original_protocol=spec["contract"]["protocol"],
            original_fit=report,
            selection=data.SELECTION,
            expansion=expansion,
            zero_control=zero,
            pilot=trial,
            years=years,
            updates=len(plan),
            schedule=parents.digest(plan),
            total_years=sum(years[s] for _, keys in plan for s, _ in keys),
        )
        return dict(spec, **fields, contract=contract, components=old["components"], summary=old["summary"])

    control = build("control", tasks[:5], trained)
    if phase == "control":
        return control, tasks[:5], inputs, reference, old
    path = folder(root, "control", seed)
    record, zero = sealed(path, control, tasks[:5])
    verify(
        record["comparison"] == compare_control(record, old, tasks[:5], path, old_path),
        "B15b changed original-window replay",
    )
    summary, proof = data.accepted(root)
    inputs, years = data.augment(root, inputs, trained, summary, proof)
    site = next(r["site"] for r in summary["rows"] if r["status"] == "admitted")
    sample = pilot_plan(tasks, years, site)
    pilot = build("pilot", sample, years, proof, zero)
    if phase == "pilot":
        return pilot, sample, inputs, reference, old
    trial, digest = sealed(folder(root, "pilot", seed), pilot, sample)
    check_pilot(trial, sample, site)
    result = build("fit", tasks, years, proof, zero, digest)
    verify(
        result["contract"]["total_years"] == 24600 + 900 * summary["counts"]["admitted"]
        and result["contract"]["schedule"] == old["contract"]["schedule"],
        "B15b training exposure or order",
    )
    return result, tasks, inputs, reference, old


def verify_fit(root, fit_path):
    root, path = Path(root), Path(fit_path)
    seed = int(path.name)
    verify(path.resolve() == folder(root, "fit", seed).resolve(), "B15b final fit only")
    spec, tasks, _, _, _ = definition(root, seed, "fit")
    return sealed(path, spec, tasks)[0]


class Source(scale_base_fit.Source):
    def __init__(self, args):
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        from . import training_probe

        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.reference, self.old = definition(args.root, args.seed, args.phase)
        self.dataset = scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years)
            and set(self.dataset.extended) == {s for s, n in self.years.items() if n == 24}
            and self.spec["expected_runtime"] == self.runtime,
            "B15b training order, long subset or runtime",
        )
        self.pre = False
        self.objective = checked_fit.preserve_checks(partial(training_probe.objective, block=0))
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})


def update_once(worker, p, norm, moments, update, i, task):
    epoch, keys = task
    tick, cpu = perf_counter(), process_time()
    pair = training_parallel.ordered_batch(worker, None, p, norm, keys)
    new, state, gn, dn, examples, grads = training_parallel.apply_batch(p, moments, pair, update)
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
    return new, state, row, grads


def run(args):
    import jax

    verify(
        args.output.resolve() == folder(args.root, args.phase, args.seed).resolve()
        and (args.resume is None or args.phase == "fit"),
        "B15b output or resume phase",
    )
    worker = window_fit.Worker(FACTORY, (args,))
    source, dest = worker.source, args.output
    r, tasks = source.record, source.tasks
    dest.mkdir(parents=True, exist_ok=False)
    init, update = shared_fit.optimizer(r["rate"])
    p, norm, moments = batch.initialize(args, source, init)
    if args.phase == "pilot":
        site = tasks[0][1][1][0]
        r["prefix"] = data.pilot_inputs(source.dataset, site)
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
            "B15",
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
            new, state, row, grads = update_once(worker, p, norm, moments, update, i, task)
            if r["control"]:
                row["replay"] = window_fit.check_row(
                    row, i, task, dict(r["contract"], mode="short"), source.old["history"][i - 1]
                )
            if args.phase == "pilot":
                twin, second, again, repeated = update_once(worker, p, norm, moments, update, i, task)
                evidence = window_fit.check_row(again, i, task, dict(r["contract"], mode="short"), row)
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
                dict(
                    step=i,
                    epoch=task[0],
                    keys=task[1],
                    last_saved=r["completed"],
                    reason=f"{type(exc).__name__}: {exc}",
                    **worker.finish(),
                ),
            )
            raise
    if r["control"]:
        r["comparison"] = compare_control(r, source.old, tasks, dest, paired.historical(args.root, args.seed))
    if args.phase == "pilot":
        check_pilot(r, tasks, site)
    spec, plan, _, _, _ = definition(args.root, args.seed, args.phase)
    batch.check_record(dest, replay.read(dest / "run.json"), spec, plan)
    r.update(**worker.finish())
    write(dest / "run.json", r)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=len(tasks)))
    print("complete", args.phase, args.seed, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "resume"):
        cli.add_argument("--" + key, type=Path, required=key != "resume")
    cli.add_argument("--phase", choices=PHASES, required=True)
    cli.add_argument("--seed", type=int, choices=study.SEEDS, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
