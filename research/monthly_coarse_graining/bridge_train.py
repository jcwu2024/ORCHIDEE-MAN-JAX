"""Run the registered B5 moisture losses on the archived M48 batch schedule."""

import argparse
import shutil
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import batch_fit as batch
from . import batch_parents as parents
from . import bridge_objective as objective
from . import checked_fit, scale_base_fit, shared_fit, training_parallel, window_fit
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_TRAIN_PROTOCOL.md")
PLAN_SHA = "adb8a502e108fe16f31b604fd1a7a818dfc7c2dff43821f76b1c901fabf48bf9"
SOURCES = batch.SOURCES + ("bridge_trace", "bridge_objective", "bridge_train")
BASE = window_fit.BASE / "bridge_644ca7bf"
FACTORY = "research.monthly_coarse_graining.bridge_train:Source"
SEEDS = (43, 71)
MODES = tuple(k for k in objective.COEFFICIENTS if k != "control")


def historical(root, seed):
    return root / batch.BASE / "fit/extended/expanded/m48" / str(seed)


def control_folder(root, seed):
    return root / BASE / "control" / str(seed)


def checked_example(row, key, years, mode):
    """Independently validate the original subtotal and the actual optimized loss."""
    extra = np.asarray(row["parts"][15:])
    verify(
        extra.shape == (3,)
        and len(row["stats"]) == 10
        and np.isfinite(extra).all()
        and (extra >= 0).all()
        and np.isclose(row["loss"], row["stats"][9] + extra @ objective.COEFFICIENTS[mode], rtol=1e-12, atol=1e-12),
        "B5 extra terms or total",
    )
    original = dict(row, parts=row["parts"][:15], stats=row["stats"][:9], loss=row["stats"][9])
    window_fit.valid_example(original, key, years)
    return original


def original_row(row, task, contract):
    _, keys = task
    entries = [
        checked_example(e, key, contract["years"][key[0]], contract["objective"])
        for key, e in zip(keys, row["examples"], strict=True)
    ]
    verify(
        row["loss"] == float(np.mean([v["loss"] for v in row["examples"]]))
        and all(np.isfinite(row[k]) and row[k] >= 0 for k in ("cpu_s", "wall_s")),
        "batch total or timing",
    )
    return dict(row, examples=entries, loss=float(np.mean([v["loss"] for v in entries])))


def compare_control(r, original, tasks, folder, baseline):
    """Match losses, discrete diagnostics, gradients/update norms and saved Adam states."""
    verify(len(tasks) == 5 and {s["years"] for t in r["history"] for s in t["examples"]} == {6, 24}, "control scope")
    rows = []
    for i, (row, task) in enumerate(zip(r["history"], tasks, strict=True)):
        clean = original_row(row, task, r["contract"])
        verify(row["loss"] == clean["loss"], "nonzero control addition")
        proof = window_fit.check_row(clean, i + 1, task, dict(r["contract"], mode="short"), original["history"][i])
        rows.append(proof)
    ck = {}
    for step in (0, 1, 5):
        a = parents.restore(baseline, original, step)
        b = parents.restore(folder, r, step)
        ck[str(step)] = replay.compare_tree(a, b)
        verify(ck[str(step)]["pass_all"], "changed B5 optimizer, weights or norm")
    return dict(rows=rows, checkpoints=ck)


def check_record(folder, r, spec, tasks):
    n = r["completed"]
    verify(
        0 <= n <= len(tasks)
        and n == len(r["history"])
        and set(r["builds"]) == {"6", "24"}
        and all(np.isfinite(r[k]) and r[k] >= 0 for k in ("cpu_s", "wall_s", "peak_mib")),
        "incomplete B5 fit",
    )
    # Reuse the historical validation of the 15 terms from the same forward
    # call. The 3 extra terms and the actual batch totals are checked above.
    history = [original_row(row, task, r["contract"]) for row, task in zip(r["history"], tasks[:n], strict=True)]
    batch.check_record(folder, dict(r, history=history), spec, tasks)


def sealed(folder, spec, tasks):
    r = replay.read(folder / "run.json")
    report = replay.file_sha(folder / "run.json")
    verify(
        r["completed"] == len(tasks)
        and not (folder / "failure.json").exists()
        and replay.read(folder / "complete.json") == dict(run=report, updates=len(tasks)),
        "missing or changed B5 seal",
    )
    check_record(folder, r, spec, tasks)
    return r, report


def definition(root, seed, mode):
    """Bind every fit to the exact original extended report, input order and initialization."""
    from .bridge_trace import REPORTS

    verify(
        sha(PLAN.read_bytes()) == PLAN_SHA and mode in objective.COEFFICIENTS and seed in SEEDS,
        "B5 registration",
    )
    spec, tasks, inputs, reference = batch.definition(root, "expanded", "extended", "m48", seed)
    path = historical(root, seed)
    old, report = sealed_historical(path, spec, tasks, REPORTS["extended", seed])
    verify(
        spec["contract"]["total_years"] == 24600 and len(tasks) == 1450 and spec["parameters"] == 34512,
        "original training size",
    )
    sources = scripts(SOURCES)

    def build(label, proof):
        stop = 5 if label == "control" else len(tasks)
        fields = dict(control=label == "control", objective=label, source=sources)
        contract = dict(
            spec["contract"],
            **fields,
            coefficients=list(objective.COEFFICIENTS[label]),
            original_protocol=spec["contract"]["protocol"],
            original_fit=report,
            zero_weight_control=proof,
            protocol=PLAN_SHA,
            updates=stop,
            total_years=sum(spec["contract"]["years"][s] for _, keys in tasks[:stop] for s, _ in keys),
            schedule=parents.digest(tasks[:stop]),
        )
        return dict(
            spec,
            **fields,
            contract=contract,
            components=old["components"] + list(objective.TERMS),
            summary=old["summary"] + ["original_loss"],
        )

    control = build("control", None)
    if mode == "control":
        return control, tasks[:5], inputs, reference, old
    directory = control_folder(root, seed)
    checked, digest = sealed(directory, control, tasks[:5])
    verify(checked["comparison"] == compare_control(checked, old, tasks[:5], directory, path), "B5 changed replay")
    return build(mode, digest), tasks, inputs, reference, old


def sealed_historical(folder, spec, tasks, expected):
    r = replay.read(folder / "run.json")
    verify(
        replay.file_sha(folder / "run.json") == expected
        and replay.read(folder / "complete.json") == dict(run=expected, updates=len(tasks))
        and r["completed"] == len(tasks)
        and not (folder / "failure.json").exists(),
        "paired historical report",
    )
    batch.check_record(folder, r, spec, tasks)
    return r, expected


def verify_fit(root, fit):
    fit = Path(fit)
    r = replay.read(fit / "run.json")
    verify(r["objective"] in MODES and not r["control"], "B5 evaluation needs a trained model")
    spec, tasks, _, _, _ = definition(Path(root), r["contract"]["seed"], r["objective"])
    return sealed(fit, spec, tasks)[0]


class Source(scale_base_fit.Source):
    def __init__(self, args):
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.reference, self.old = definition(args.root, args.seed, args.objective)
        self.dataset = scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years) and self.runtime == self.spec["expected_runtime"],
            "B5 training order or runtime",
        )
        self.pre = False
        self.objective = checked_fit.preserve_checks(partial(objective.objective, mode=args.objective))
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})


class Worker(window_fit.Worker):
    def compute(self, p, norm, key):
        n = self.source.years[key[0]]
        self.executable = self.kernels[n]
        row, g = training_parallel.Worker.compute(self, p, norm, key)
        row["years"] = n
        checked_example(row, key, n, self.source.record["objective"])
        return row, g


def start(args, source, init):
    import jax

    # Reuse the original checked 20-epoch parent, normalization and fresh Adam.
    p, norm, moments = batch.initialize(argparse.Namespace(resume=None), source, init)
    if not args.resume:
        return p, norm, moments
    old = replay.read(args.resume / "run.json")
    verify(
        not source.record["control"]
        and not (args.resume / "failure.json").exists()
        and not (args.resume / "complete.json").exists()
        and old["completed"] < len(source.tasks),
        "only interrupted B5 runs may resume",
    )
    check_record(args.resume, old, source.spec, source.tasks)
    p, scale, moments = parents.restore(args.resume, old, old["completed"])
    jax.tree.map(np.testing.assert_array_equal, scale, norm)
    for i in old["checkpoints"]:
        for name in window_fit.ck_files(int(i)):
            shutil.copyfile(args.resume / name, args.output / name)
    source.record.update(
        history=old["history"],
        checkpoints=old["checkpoints"],
        resume=dict(
            folder=str(args.resume.resolve()),
            step=old["completed"],
            report=replay.file_sha(args.resume / "run.json"),
            cpu_s=old["cpu_s"],
            wall_s=old["wall_s"],
        ),
    )
    return p, norm, moments


def run(args):
    import jax

    if args.objective == "control":
        verify(args.output.resolve() == control_folder(args.root, args.seed).resolve(), "registered control location")
    args.output.mkdir(parents=True, exist_ok=False)
    worker = Worker(FACTORY, (args,))
    source = worker.source
    r, tasks = source.record, source.tasks
    init, update = shared_fit.optimizer(r["rate"])
    p, norm, moments = start(args, source, init)
    r["setup_cpu_s"] = process_time() - worker.cpu
    worker.prepare_windows(p, norm)

    def save(i):
        verify(source.proc.cpu_affinity() == [args.cpu], "CPU affinity changed")
        if str(i) not in r["checkpoints"]:
            name, opt = window_fit.ck_files(i)
            digest = shared_fit.fit.save(args.output / name, p, norm)
            od = shared_fit.save_tree(args.output / opt, moments)
            r["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
            jax.tree.map(np.testing.assert_array_equal, (p, norm, moments), parents.restore(args.output, r, i))
            if i == 0:
                verify(dict(sha=digest, optimizer_sha=od) == r["initial"], "initial B5 state changed")
        r.update(completed=i, **worker.finish())
        write(args.output / "run.json", r)
        print(args.objective, args.seed, i, *(round(r[k], 2) for k in ("cpu_s", "wall_s", "peak_mib")), flush=True)

    offset = len(r["history"])
    save(offset)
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
                loss=float(np.mean([e["loss"] for e in examples])),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - tick,
            )
            r["history"].append(row)
            if batch.keep(i, 0, tasks):
                save(i)
        except Exception as exc:
            write(
                args.output / "failure.json",
                dict(
                    step=i,
                    keys=keys,
                    last_saved=r["completed"],
                    reason=f"{type(exc).__name__}: {exc}",
                    **worker.finish(),
                ),
            )
            raise
    if r["control"]:
        r["comparison"] = compare_control(r, source.old, tasks, args.output, historical(args.root, args.seed))
    spec, plan, _, _, _ = definition(args.root, args.seed, args.objective)
    check_record(args.output, replay.read(args.output / "run.json"), spec, plan)
    r.update(**worker.finish())
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=replay.file_sha(args.output / "run.json"), updates=len(tasks)))
    print("complete", args.objective, args.seed, r["cpu_s"], r["wall_s"], flush=True)


if __name__ == "__main__":
    import os

    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "resume"):
        cli.add_argument("--" + key, type=Path, required=key != "resume")
    cli.add_argument("--objective", choices=tuple(objective.COEFFICIENTS), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    options = cli.parse_args()
    psutil.Process().cpu_affinity([options.cpu])
    os.environ.update(replay.ENV)
    run(options)
