"""B10 deterministic, paired five-arm continuation of the full 34,512-weight M48."""

import argparse
import os
import shutil
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_pair_objective as obj
from . import bridge_train as old
from . import shared_assess, shared_fit
from .compact_run import compile_checked, execute, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = old.BASE / "pair"
PLAN, PLAN_SHA = obj.PLAN, obj.PLAN_SHA
SEEDS, MODES = old.SEEDS, tuple(obj.COEFFICIENTS)
SOURCES = old.SOURCES + ("bridge_pair_objective", "bridge_pair_fit", "bridge_pair_control")
replay, parents, window_fit = old.replay, old.parents, old.window_fit


def control_path(root, seed):
    return root / BASE / "control" / str(seed)


def representatives(tasks, years):
    return {str(n): next(keys[0][0] for _, keys in tasks if years[keys[0][0]] == n) for n in (6, 24)}


def definition(root, seed, mode):
    """Reuse the original scientific contract, replacing only continuation details."""
    verify(seed in SEEDS and mode in (*MODES, "control") and sha(PLAN.read_bytes()) == PLAN_SHA, "B10 registration")
    spec, _, inputs, _, parent = old.definition(root, seed, "control")
    folder = old.historical(root, seed)
    ck = shared_assess.provenance(folder, 1450, parent["roster"])
    start = dict(**ck, folder=folder.relative_to(root).as_posix())
    years = spec["contract"]["years"]
    tasks = obj.schedule(years, seed)
    verify(
        tuple(parent["arms"]) == obj.ARMS
        and len(years) == 58
        and len(tasks) == 232
        and sum(years[s] for _, keys in tasks for s, _ in keys) == 9840
        and list(years.values()).count(24) == 8
        and list(years.values()).count(6) == 50,
        "B10 exposure",
    )
    sources = scripts(SOURCES)
    control = mode == "control"
    proof = None
    if not control:
        from .bridge_pair_control import checked

        proof = checked(
            control_path(root, seed), seed, start, representatives(tasks, years), sources, spec["expected_runtime"]
        )
    fields = dict(control=control, objective=mode, source=sources, rate=obj.RATE, batch=obj.N, epochs=obj.EPOCHS)
    contract = dict(parent["contract"], **fields)
    contract.update(
        protocol=PLAN_SHA,
        original_protocol=parent["contract"]["protocol"],
        reference=ck["report"],
        control_report=proof,
        coefficients=list(obj.COEFFICIENTS.get(mode, (0, 0))),
        schedule=parents.digest(tasks),
        updates=len(tasks),
        total_years=9840,
    )
    spec.update(fields)
    spec.update(
        contract=contract,
        starting=start,
        parent_path=str(folder),
        initial=dict(sha=ck["weights"], optimizer_sha=parent["checkpoints"]["0"]["optimizer_sha"]),
        components=parent["components"],
        summary=parent["summary"],
    )
    return spec, tasks, inputs, parent


def keep(i):
    return i % 12 == 0 or i % 58 == 0


def check_row(row, i, task, contract):
    epoch, keys = task
    verify(row["epoch"] == epoch and row["step"] == i and len(row["examples"]) == obj.N, "B10 sample schedule")
    for item, key in zip(row["examples"], keys, strict=True):
        window_fit.valid_example(item, key, contract["years"][key[0]])
    for name, value in obj.metrics(row["examples"], contract["objective"]).items():
        verify(np.isfinite(value) and np.isclose(row[name], value, atol=1e-12, rtol=1e-12), "B10 total or component")
    verify(
        all(np.isfinite(row[k]) and row[k] >= 0 for k in ("cpu_s", "wall_s", "norm", "update", "cotangent_norm"))
        and row["base_repeat"] <= 1e-8
        and row["base_repeat"] >= 0
        and (contract["coefficients"][1] or row["cotangent_norm"] == 0),
        "B10 timing, gradient or base replay",
    )
    scales = np.asarray(row["scales"])
    verify(scales.shape == (6,) and np.isfinite(scales).all() and (scales >= obj.score.FLOOR).all(), "B10 scales")


def check_record(folder, r, spec, tasks):
    n = r["completed"]
    verify(
        all(r[k] == v for k, v in spec.items())
        and not r["control"]
        and r["physics"] == replay.PHYSICS
        and r["runtime"] == spec["expected_runtime"]
        and r["precision"] == "float64"
        and r["backend"] == "cpu"
        and set(r["builds"]) == {"6", "24"}
        and 0 <= n <= len(tasks)
        and n == len(r["history"])
        and keep(n)
        and set(r["checkpoints"]) == {str(i) for i in range(n + 1) if keep(i)}
        and all(r["checkpoints"]["0"][k] == v for k, v in spec["initial"].items())
        and all(np.isfinite(r[k]) and r[k] >= 0 for k in ("cpu_s", "wall_s", "peak_mib")),
        "B10 scope or checkpoint",
    )
    for i, (row, task) in enumerate(zip(r["history"], tasks[:n], strict=True), 1):
        check_row(row, i, task, r["contract"])
    old.batch.check_files(folder, r)


def verify_fit(root, fit):
    folder = Path(fit)
    r = replay.read(folder / "run.json")
    verify(
        r["objective"] in MODES
        and not (folder / "failure.json").exists()
        and r["completed"] == 232
        and replay.read(folder / "complete.json") == dict(run=replay.file_sha(folder / "run.json"), updates=232),
        "unsealed B10 training",
    )
    spec, tasks, _, _ = definition(Path(root), r["contract"]["seed"], r["objective"])
    check_record(folder, r, spec, tasks)
    return r


def finite(tree):
    import jax

    verify(all(np.isfinite(x).all() for x in jax.tree.leaves(tree)), "nonfinite B10 derivative, trajectory or update")


class Source(old.scale_base_fit.Source):
    def __init__(self, args):
        self.start, self.c = perf_counter(), process_time()
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.parent = definition(args.root, args.seed, args.objective)
        self.dataset = old.scale_base_fit.Subset(self.spec, inputs, self.runtime)
        self.years = self.spec["contract"]["years"]
        verify(
            list(self.dataset.rows) == list(self.years) and self.runtime == self.spec["expected_runtime"], "B10 inputs"
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def info(self):
        verify(self.proc.cpu_affinity() == [self.cpu], "CPU changed")
        return dict(
            cpu_s=process_time() - self.c,
            wall_s=perf_counter() - self.start,
            peak_mib=self.proc.memory_info().peak_wset / 2**20,
        )

    def initial(self):
        p, norm, _ = parents.restore(Path(self.spec["parent_path"]), self.parent, 1450)
        init, update = shared_fit.optimizer(obj.RATE)
        state = init(p)
        verify(int(state[1][0].count) == 0, "Adam restart")
        return p, norm, state, update

    def prepare(self, p, norm):
        import jax

        forward, grad = obj.kernels()
        for n, site in representatives(self.tasks, self.years).items():
            item, loading = measured(lambda: jax.block_until_ready(jax.device_put(self.get(site, "base"))))
            truth = item[-1].obs
            zero = np.zeros_like(truth)
            f, fb = compile_checked(forward, p, norm, *item[:-1])
            g, gb = compile_checked(grad, p, norm, *item, truth, truth, zero, np.bool_(True), np.ones(2))
            self.kernels[n] = (f, g)
            self.record["builds"][n] = dict(site=site, loading=loading, forward=fb, gradient=gb)
            print("compiled", n, site, fb["temp_bytes"], gb["temp_bytes"], self.info(), flush=True)
            del item

    def station(self, p, norm, s, mode):
        """One cheap base forward, four paired VJPs, then the full base VJP."""
        import jax

        years = self.years[s]
        fw, ad = self.kernels[str(years)]
        initial, load = measured(lambda: jax.block_until_ready(jax.device_put(self.get(s, "base"))))
        (ref, _), fw_time = execute(fw, p, norm, *initial[:-1])
        truth = initial[-1].obs
        coeff = np.array(obj.COEFFICIENTS[mode], dtype=np.float64)
        zero = np.zeros_like(truth)
        adj = zero.copy()
        grads, rows, obs, labels = [None] * 5, [None] * 5, [None] * 5, [None] * 5
        scales = None
        for i in (1, 2, 3, 4, 0):
            arm = obj.ARMS[i]
            if i:
                item, loading = measured(lambda: jax.block_until_ready(jax.device_put(self.get(s, arm))))
                verify_shared(initial, item)
            else:
                item, loading = initial, load
            result, timing = execute(ad, p, norm, *item, ref, truth, zero if i else adj, np.bool_(not i), coeff)
            host, transfer = measured(jax.device_get, result)
            finite(host)
            (_, (obs[i], orig, parts, stats, term, (a, e, scale))), (grads[i], cot) = host
            if scales is None:
                scales = scale
            np.testing.assert_array_equal(scales, scale)
            if i:
                adj += cot
            else:
                verify(not np.any(cot), "base cannot add another reference adjoint")
            labels[i] = np.asarray(item[-1].obs)
            rows[i] = dict(
                key=[s, arm],
                loss=float(orig),
                parts=parts.tolist(),
                stats=stats.tolist(),
                years=years,
                term=float(term),
                trajectory=a.tolist(),
                error=e.tolist(),
                loading=loading,
                execution=timing,
                transfer=transfer,
                cpu=self.cpu,
            )
            window_fit.valid_example(rows[i], (s, arm), years)
            del item, result, host
        repeat = float(np.max(np.abs(obs[0] - ref)))
        verify(repeat <= 1e-8 and np.array_equal(obs[0][:, 0] == 0, np.asarray(ref)[:, 0] == 0), "base forward changed")
        info = dict(
            examples=rows,
            scales=scales.tolist(),
            extra_forward=fw_time,
            base_repeat=repeat,
            cotangent_norm=float(np.linalg.norm(adj)),
            **obj.metrics(rows, mode),
        )
        gradient = obj.average(grads)
        finite(gradient)
        return info, gradient, dict(obs=obs, labels=labels, grads=grads, adj=adj)


def verify_shared(base, other):
    """Cross-arm identity is checked after the actual input conversion."""
    import jax

    for i in (0, 1, 3):
        if base[i] is not other[i]:

            def same(x, y):
                verify(
                    x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y),
                    "unmatched site, state or weather",
                )

            jax.tree.map(same, base[i], other[i])


def resume(args, src, p, norm, state):
    import jax

    prior = args.resume
    if prior is None:
        return p, state
    old_run = replay.read(prior / "run.json")
    i = old_run["completed"]
    verify(
        i < len(src.tasks) and not (prior / "complete.json").exists() and not (prior / "failure.json").exists(),
        "only an interrupted B10 run may resume",
    )
    check_record(prior, old_run, src.spec, src.tasks)
    p, scale, state = parents.restore(prior, old_run, i)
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
            jax.tree.map(np.testing.assert_array_equal, (p, norm, state), parents.restore(args.output, r, i))
            if i == 0:
                verify(dict(sha=ck, optimizer_sha=opt_ck) == r["initial"], "B10 initial state")
        r.update(completed=i, **src.info())
        write(args.output / "run.json", r)
        print(args.objective, args.seed, i, *(round(r[k], 2) for k in ("cpu_s", "wall_s", "peak_mib")), flush=True)

    offset = len(r["history"])
    save(offset)
    for i, task in enumerate(src.tasks[offset:], offset + 1):
        epoch, keys = task
        tick, cpu = perf_counter(), process_time()
        try:
            data, g, _ = src.station(p, norm, keys[0][0], args.objective)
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
    spec, tasks, _, _ = definition(args.root, args.seed, args.objective)
    check_record(args.output, replay.read(args.output / "run.json"), spec, tasks)
    r.update(**src.info())
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=replay.file_sha(args.output / "run.json"), updates=len(tasks)))
    print("complete", args.objective, args.seed, r["cpu_s"], r["wall_s"], flush=True)


def options(control=False):
    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    if control:
        cli.set_defaults(objective="control")
    else:
        cli.add_argument("--resume", type=Path)
        cli.add_argument("--objective", choices=MODES, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(replay.ENV)
    return args


if __name__ == "__main__":
    run(options())
