"""B20 matched continuation. Reuse B10's five trajectory adjoints and Adam schedule."""

import argparse
import os
import shutil
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_pair_fit as pair
from . import bridge_rain_objective as objective
from . import shared_assess, shared_fit
from .compact_run import compile_checked, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = pair.old.BASE / "rain"
PLAN = Path(__file__).with_name("BRIDGE_RAIN_PROTOCOL.md")
PLAN_SHA = "04c1e691f0c055cf53db4d9cde8c10ee16eee0c28c3118e5570b58c39c67f6ad"
SOURCES = tuple(
    dict.fromkeys((*pair.SOURCES, "bridge_rain", "bridge_rain_objective", "bridge_rain_control", "bridge_rain_fit"))
)
MODES = ("today", "weather", "living")
SEEDS = pair.SEEDS
JOINT = {
    43: "4d1b69616ddf40d7a1ddc1d31a791778ad7bd10edea99b37abf71d5f06394b35",
    71: "0bd4b7c6c2670f5780138c26db45648e0751880764b79e466e47e089a3483758",
}
replay, parents, window_fit = pair.replay, pair.parents, pair.window_fit
check_row, check_record, keep, finite = pair.check_row, pair.check_record, pair.keep, pair.finite


def location(root, phase, mode, seed):
    verify(phase in ("control", "fit") and mode in MODES and seed in SEEDS, "B20 activity")
    return Path(root) / BASE / phase / mode / str(seed)


def definition(root, seed, mode, control=False):
    from . import bridge_rain as rain

    verify(mode in MODES == rain.MODES and seed in SEEDS and sha(PLAN.read_bytes()) == PLAN_SHA, "B20 registration")
    spec, tasks, inputs, parent = pair.definition(root, seed, "joint")
    path = root / pair.BASE / "fit/joint" / str(seed)
    prior = replay.read(path / "run.json")
    report = replay.file_sha(path / "run.json")
    verify(
        report == JOINT[seed]
        and replay.read(path / "complete.json") == dict(run=report, updates=232)
        and not (path / "failure.json").exists()
        and prior["completed"] == len(tasks) == 232,
        "B20 registered matched continuation",
    )
    pair.check_record(path, prior, spec, tasks)
    network = dict(spec["network"], feedback=mode)
    sources = scripts(SOURCES)
    proof, initial = None, None
    if not control:
        from .bridge_rain_control import checked

        proof, initial = checked(location(root, "control", mode, seed), mode, seed, spec, report, tasks, sources)
    fields = dict(feedback=mode, network=network, parameters=rain.COUNT, control=control, source=sources)
    contract = dict(
        spec["contract"],
        **fields,
        protocol=PLAN_SHA,
        joint=report,
        joint_protocol=pair.PLAN_SHA,
        joint_control=spec["contract"]["control_report"],
        control_report=proof,
    )
    return dict(spec, **fields, initial=initial, contract=contract), tasks, inputs, parent


def restore(folder, record, step):
    """Restore both M48 and rain weights, the original scale, and the complete new Adam state."""
    import jax

    from . import bridge_rain as rain
    from . import daily_boundary as net
    from . import rooted_boundary

    row = record["checkpoints"][str(step)]
    verify((row["file"], row["optimizer"]) == window_fit.ck_files(step), "B20 checkpoint names")
    seed = record["contract"]["seed"]

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    template = rain.initialize(rooted_boundary.initialize(seed), seed)
    normalization = net.Norm(scale(13), scale(()), scale(11))
    p, norm = shared_fit.load_tree(folder / row["file"], row["sha"], (template, normalization))
    init, _ = shared_fit.optimizer(record["rate"])
    moments = shared_fit.load_tree(folder / row["optimizer"], row["optimizer_sha"], init(p))
    verify(
        int(moments[1][0].count) == step
        and all(np.all(v >= 0) for v in jax.tree.leaves(moments[1][0].nu))
        and all(np.all(x.divisor > 0) for x in norm),
        "B20 Adam step, moments or normalization",
    )
    return p, norm, moments


def verify_fit(root, fit):
    root, folder = Path(root), Path(fit)
    r = replay.read(folder / "run.json")
    mode, seed = r["feedback"], r["contract"]["seed"]
    verify(
        folder.resolve() == location(root, "fit", mode, seed).resolve()
        and not (folder / "failure.json").exists()
        and r["completed"] == 232
        and replay.read(folder / "complete.json") == dict(run=replay.file_sha(folder / "run.json"), updates=232),
        "B20 final fit only",
    )
    spec, tasks, _, _ = definition(root, seed, mode)
    check_record(folder, r, spec, tasks)
    return r


def load(root, mode, seed):
    path = location(root, "fit", mode, seed)
    meta = verify_fit(root, path)
    ck = shared_assess.provenance(path, 232, meta["roster"])
    p, norm, _ = restore(path, meta, 232)
    verify(ck["network"] == meta["network"] and ck["weights"] == meta["checkpoints"]["232"]["sha"], "B20 final network")
    return meta, ck, p, norm


class Source(pair.Source):
    def __init__(self, args, *, control=False):
        self.start, self.c = perf_counter(), process_time()
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.parent = definition(args.root, args.seed, args.mode, control)
        self.dataset = pair.old.scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years) and self.runtime == self.spec["expected_runtime"],
            "B20 exact B10 inputs and runtime",
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def initial(self):
        from . import bridge_rain as rain

        original, norm, _, _ = super().initial()
        p = rain.initialize(original, self.spec["contract"]["seed"])
        init, update = shared_fit.optimizer(self.spec["rate"])
        return p, norm, init(p), update

    def prepare(self, p, norm):
        import jax

        forward, grad = objective.kernels(self.spec["feedback"])
        for n, site in pair.representatives(self.tasks, self.years).items():
            item, loading = measured(lambda: jax.block_until_ready(jax.device_put(self.get(site, "base"))))
            truth = item[-1].obs
            zero = np.zeros_like(truth)
            f, fb = compile_checked(forward, p, norm, *item[:-1])
            g, gb = compile_checked(grad, p, norm, *item, truth, truth, zero, np.bool_(True), np.ones(2))
            self.kernels[n] = (f, g)
            self.record["builds"][n] = dict(site=site, loading=loading, forward=fb, gradient=gb)
            print("compiled", n, site, fb["temp_bytes"], gb["temp_bytes"], self.info(), flush=True)
            del item


def resume(args, src, p, norm, state):
    import jax

    prior = args.resume
    if prior is None:
        return p, state
    old_run = replay.read(prior / "run.json")
    i = old_run["completed"]
    verify(
        i < len(src.tasks) and not (prior / "complete.json").exists() and not (prior / "failure.json").exists(),
        "only an interrupted B20 run may resume",
    )
    check_record(prior, old_run, src.spec, src.tasks)
    p, scale, state = restore(prior, old_run, i)
    jax.tree.map(np.testing.assert_array_equal, scale, norm)
    for key in old_run["checkpoints"]:
        for name in window_fit.ck_files(int(key)):
            shutil.copyfile(prior / name, args.output / name)
    src.record.update(
        history=old_run["history"],
        checkpoints=old_run["checkpoints"],
        resume=dict(
            folder=str(prior.resolve()),
            step=i,
            report=replay.file_sha(prior / "run.json"),
            cpu_s=old_run["cpu_s"],
            wall_s=old_run["wall_s"],
        ),
    )
    return p, state


def run(args):
    import jax

    verify(args.output.resolve() == location(args.root, "fit", args.mode, args.seed).resolve(), "B20 training path")
    src = Source(args)
    r = src.record
    args.output.mkdir(parents=True, exist_ok=False)
    p, norm, state, update = src.initial()
    p, state = resume(args, src, p, norm, state)
    r["setup_cpu_s"] = process_time() - src.c
    src.prepare(p, norm)

    def save(i):
        if str(i) not in r["checkpoints"]:
            name, opt = window_fit.ck_files(i)
            ck = shared_fit.fit.save(args.output / name, p, norm)
            opt_ck = shared_fit.save_tree(args.output / opt, state)
            r["checkpoints"][str(i)] = dict(file=name, sha=ck, optimizer=opt, optimizer_sha=opt_ck)
            jax.tree.map(np.testing.assert_array_equal, (p, norm, state), restore(args.output, r, i))
            if i == 0:
                verify(dict(sha=ck, optimizer_sha=opt_ck) == r["initial"], "B20 initial state")
        r.update(completed=i, **src.info())
        write(args.output / "run.json", r)
        print(args.mode, args.seed, i, *(round(r[k], 2) for k in ("cpu_s", "wall_s", "peak_mib")), flush=True)

    offset = len(r["history"])
    save(offset)
    for i, task in enumerate(src.tasks[offset:], offset + 1):
        epoch, keys = task
        tick, cpu = perf_counter(), process_time()
        try:
            data, g, _ = src.station(p, norm, keys[0][0], "joint")
            p, state, gn, dn = jax.block_until_ready(update(p, state, g))
            finite((p, state, gn, dn))
            row = dict(
                **data,
                epoch=epoch,
                step=i,
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - tick,
            )
            check_row(row, i, task, r["contract"])
            r["history"].append(row)
            if keep(i):
                save(i)
        except Exception as exc:
            write(
                args.output / "failure.json",
                dict(step=i, keys=keys, last_saved=r["completed"], reason=f"{type(exc).__name__}: {exc}", **src.info()),
            )
            raise
    spec, tasks, _, _ = definition(args.root, args.seed, args.mode)
    check_record(args.output, replay.read(args.output / "run.json"), spec, tasks)
    r.update(**src.info())
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=replay.file_sha(args.output / "run.json"), updates=len(tasks)))
    print("complete", args.mode, args.seed, r["cpu_s"], r["wall_s"], flush=True)


def options(control=False):
    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    if not control:
        cli.add_argument("--resume", type=Path)
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(replay.ENV)
    return args


if __name__ == "__main__":
    run(options())
