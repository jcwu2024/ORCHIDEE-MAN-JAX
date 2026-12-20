"""Frozen per-example training for the paired-retention and intra-day attention ablations."""

import argparse
import json
import os
import shutil
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import architecture_predict as prediction
from . import architecture_probe as probe
from . import capacity_fit as capacity
from . import checked_fit, shared_assess, shared_data, shared_fit, window_fit
from . import scale_base_fit as base
from . import training_catalog as catalog
from . import training_parallel as parallel
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN, PLAN_SHA, BASE = prediction.PLAN, prediction.PROTOCOL, prediction.BASE
SOURCES = tuple(
    dict.fromkeys(capacity.SOURCES + prediction.SOURCES + ("architecture_fit", "architecture_probe", "capacity_probe"))
)
FACTORY = "research.monthly_coarse_graining.architecture_fit:Source"


def configuration(task, mode, variant):
    capacity.configuration(task, mode, variant == "control")
    return prediction.config(variant)


def receipt(folder):
    raw = (folder / "run.json").read_bytes()
    digest = sha(raw)
    verify(
        replay.read(folder / "complete.json") == dict(run=digest) and not (folder / "failure.json").exists(),
        "missing or changed control",
    )
    return json.loads(raw), digest


def probe_receipts(root):
    """Bind the performance measurements and both independent original-model replays."""
    base_dir = root / BASE
    checks = {}
    ref, ref_sha = probe.load_reference(root)
    names = (*probe.reference_sources(), "architecture_probe", "architecture_model", "architecture_network")
    source = scripts(names)
    for name, count in prediction.COUNTS.items():
        r, checks[name] = receipt(base_dir / "probe" / name)
        verify(
            r["status"] == "ok"
            and r["plan"] == PLAN_SHA
            and r["variant"] == name
            and r["network"] == replay.CONFIG
            and r["initial"]["parameters"] == count
            and r["initial"]["normalizer_sha256"] == ref["initial"]["normalizer_sha256"]
            and r["initial"]["original_weights_sha256"] == ref["initial"]["weights_sha256"]
            and r["input"] == ref["input"]
            and r["source"] == source
            and r["identity"]["physics"] == replay.PHYSICS
            and r["runtime"] == ref["runtime"]
            and r["days"] == 2190
            and r["repeats"] == 3
            and set(r["phases"]) == set(probe.PHASES),
            "unmatched benchmark",
        )
        for phase in probe.PHASES:
            probe.entries(r["phases"][phase])
        if name == "control":
            verify(
                r["capacity_reference"] == ref_sha and all(r["control"][k]["status"] == "ok" for k in probe.PHASES),
                "old benchmark mismatch",
            )
    prior, checks["prediction"] = receipt(base_dir / "control" / "prediction")
    verify(
        prior["source"] == scripts(prediction.SOURCES)
        and prior["protocol"] == PLAN_SHA
        and prior["reference"] == prediction.PREVIOUS
        and prior["physics"] == replay.PHYSICS
        and prior["runtime"] == ref["runtime"]
        and prior["overlap"]["passed"]
        and all(prior["checks"][k]["passed"] for k in ("strict", "signed")),
        "historical autonomous replay",
    )
    return checks


def check_replays(root, costs):
    out = {}
    for mode in ("pre", "short"):
        folder = root / BASE / "control" / mode
        blob = (folder / "run.json").read_bytes()
        report = json.loads(blob)
        verify(
            replay.read(folder / "complete.json") == dict(run=sha(blob), updates=10)
            and report["control"]
            and report["mode"] == mode
            and report["task"] == "core29"
            and report["network"] == prediction.config("control")
            and report["source"] == scripts(SOURCES)
            and report["contract"]["protocol"] == PLAN_SHA
            and report["contract"]["measurements"] == costs
            and report["completed"] == len(report["history"]) == 10
            and all(r["replay"]["pass_all"] for r in report["history"])
            and set(report["checkpoints"]) == set(map(str, replay.STEPS))
            and all(c["identical_files"] or c["numeric"]["pass_all"] for c in report["checks"].values())
            and report["checks"].keys() == report["checkpoints"].keys()
            and not (folder / "failure.json").exists(),
            "unverified architecture controls",
        )
        for entry in report["checkpoints"].values():
            for name, key in (("file", "sha"), ("optimizer", "optimizer_sha")):
                verify(replay.file_sha(folder / entry[name]) == entry[key], "changed control checkpoint")
        out[mode] = sha(blob)
    return out


def definition(root, task, mode, variant):
    verify(sha(PLAN.read_bytes()) == PLAN_SHA, "architecture plan changed")
    net = configuration(task, mode, variant)
    spec, tasks, inputs = capacity.original(root, mode) if task == "core29" else base.definition(root, task, mode)
    verify(len(tasks) == capacity.STEPS[task][mode != "pre"], "predeclared training budget")
    costs = probe_receipts(root)
    control = variant == "control"
    shared = dict(
        source=scripts(SOURCES), variant=variant, network=net, parameters=prediction.COUNTS[variant], control=control
    )
    contract = spec["contract"]
    contract.update(
        **shared, protocol=PLAN_SHA, measurements=costs, controls={} if control else check_replays(root, costs)
    )
    if control:
        tasks = tasks[:10]
        contract.update(updates=10, total_years=sum(len(k) * 6 for _, k in tasks))
    spec.update(**shared)
    return spec, tasks, inputs


class Source(base.Source):
    """Inherit access to the original per-sample objective inputs, with an explicit cohort reader."""

    def __init__(self, args):
        from . import architecture_model, rooted_boundary

        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        verify(
            ids["physics"] == replay.PHYSICS
            and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and all(os.getenv(k) == v for k, v in replay.ENV.items()),
            "physical tree, interpreter or JAX environment",
        )
        self.spec, self.tasks, inputs = definition(args.root, args.task, args.mode, args.variant)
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
            self.objective = partial(architecture_model.conditional, variant=args.variant)
            self.record.update(components=list(rooted_boundary.TERMS), summary=["supply_gate_misses", "support_misses"])
        else:
            self.objective = checked_fit.preserve_checks(partial(architecture_model.objective, variant=args.variant))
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
        and r["variant"] in ("attention", "timescale")
        and not (folder / "failure.json").exists(),
        "invalid fit",
    )
    spec, tasks, _ = definition(root, r["task"], r["mode"], r["variant"])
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

    from . import architecture_network, rooted_boundary

    r = source.record
    if source.pre:
        verify(args.pretrained is None, "pretraining from seed")
        p = architecture_network.initialize(**r["network"])
        norm = jax.device_put(shared_data.normalize(source.dataset.normalization_samples()))
        r.update(starting=None, pretrained=None)
    else:
        if r["control"]:
            verify(args.pretrained is None, "historical starting point chosen by control")
            parent, _ = capacity.history(args.root, "pre")
            p, norm, ck = rooted_boundary.load_fit(parent)
            verify(
                ck["network"] == replay.CONFIG and r["network"] == prediction.config("control"),
                "expected the historical M48 checkpoint without a variant tag",
            )
        else:
            parent = args.pretrained
            verify(parent is not None, "missing architecture pretraining")
            prior = verify_fit(args.root, parent, pre=True)
            verify(prior["task"] == r["task"] and prior["roster"] == r["roster"], "pretrained cohort changed")
            p, norm, ck = prediction.load_fit(parent)
            verify(ck["network"] == r["network"], "cross-variant parent")
        verify(
            ck == shared_assess.provenance(parent, None, r["roster"]),
            "pretrained network mismatch",
        )
        r.update(starting=ck, pretrained=str(parent.resolve()))
    verify(sum(x.size for x in jax.tree.leaves(p)) == r["parameters"], "architecture parameter count")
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
    saved, normalization, ck = prediction.load_fit(args.resume)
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


def run(args):
    import jax

    worker = (parallel.Worker if args.mode == "pre" else window_fit.Worker)(FACTORY, (args,))
    source = worker.source
    r = source.record
    dest = args.output
    if r["control"]:
        _, baseline = capacity.history(args.root, args.mode)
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
                np.testing.assert_array_equal, (p, norm), prediction.restore(dest / weights, digest, r["network"])
            )
            jax.tree.map(np.testing.assert_array_equal, moments, shared_fit.load_tree(dest / opt, od, moments))
            if not source.pre and i == 0:
                verify(digest == r["starting"]["weights"], "changed initial weights")
            entry = dict(file=weights, sha=digest, optimizer=opt, optimizer_sha=od)
            r["checkpoints"][str(i)] = entry
            if r["control"]:
                check = {}
                reference = baseline["checkpoints"][str(i)]
                folder, _ = capacity.history(args.root, args.mode)
                for name, key, k in ((weights, "file", "sha"), (opt, "optimizer", "optimizer_sha")):
                    path = folder / reference[key]
                    verify(replay.file_sha(path) == reference[k], "historical checkpoint identity")
                    if entry[k] != reference[k]:
                        check[k] = window_fit.compare_archive(dest / name, path)
                r["checks"][str(i)] = dict(identical_files=not check, numeric=replay.summarize(list(check.values())))
        r.update(completed=i, **worker.finish())
        write(dest / "run.json", r)
        print(
            args.variant,
            args.task,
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
    spec, tasks, _ = definition(args.root, args.task, args.mode, args.variant)
    base.check_record(dest, replay.read(dest / "run.json"), spec, tasks)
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
    cli.add_argument("--task", choices=capacity.TASKS, required=True)
    cli.add_argument("--mode", choices=base.MODES, required=True)
    cli.add_argument("--variant", choices=tuple(prediction.COUNTS), required=True)
    run(cli.parse_args())
