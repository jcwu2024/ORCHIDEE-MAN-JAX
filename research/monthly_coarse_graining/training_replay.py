"""Replay the fixed first ten original training steps and the checked singleton."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import training_parallel as parallel

FACTORY = "research.monthly_coarse_graining.training_replay:make_source"
METHOD = "research.monthly_coarse_graining.training_replay:run_method"
ARCHIVES = {
    "conditional": (
        "shared_20261219/cohort/roots_pre",
        "118d5037162538b976e73694d39dc63459ebdd74f9f07c90c02da5dfccacb4e7",
    ),
    "checked": (
        "v2_20261220/cohort/checked_control",
        "1be0a67487f735a5a8f71783e97f65cecf55a034072d1814a1184ffac6a40681",
    ),
}
CONFIG = dict(seed=17, width=24, memory=48)
STEPS = (0, 1, 5, 10)
ATOL = 1e-8
ENV = dict(
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    PJRT_NPROC="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def file_sha(path):
    from .long_panel import file_sha

    return file_sha(path)


def bind_cpu(cpu):
    import psutil

    require(cpu in (2, 4), "fixed replay cores")
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cpu])


def compare_arrays(reference, actual, *, exact=False):
    a, b = np.asarray(reference), np.asarray(actual)
    require(a.shape == b.shape and a.dtype == b.dtype, "comparison array shape or dtype")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite comparison")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    miss = (a != b) if exact or a.dtype.kind in "biu" else (delta > ATOL)
    return dict(count=int(a.size), mismatch=int(miss.sum()), max_abs=float(delta.max(initial=0)))


def summarize(values):
    return dict(
        count=sum(v["count"] for v in values),
        mismatch=sum(v["mismatch"] for v in values),
        max_abs=max((v["max_abs"] for v in values), default=0.0),
        pass_all=all(not v["mismatch"] for v in values),
    )


def compare_tree(reference, actual):
    import jax

    a, spec = jax.tree.flatten(reference)
    b, observed = jax.tree.flatten(actual)
    require(spec == observed, "comparison tree structure")
    result = summarize([compare_arrays(x, y) for x, y in zip(a, b, strict=True)])
    result["leaves"] = len(a)
    return result


def compare_row(reference, observed, kind):
    require(reference["step"] == observed["step"] and reference["epoch"] == observed["epoch"], "step order")
    fields = {}
    for key in ("loss", "norm", "update"):
        fields[key] = compare_arrays(reference[key], observed[key])
    examples = []
    for a, b in zip(reference["examples"], observed["examples"], strict=True):
        require(a["key"] == b["key"], "sample order")
        counts = [0, 1] if kind == "conditional" else [4, 5, 6, 8, 9]
        check = {k: compare_arrays(a[k], b[k]) for k in ("loss", "parts", "stats")}
        check["counts"] = compare_arrays(np.asarray(a["stats"])[counts], np.asarray(b["stats"])[counts], exact=True)
        examples.append(dict(key=a["key"], fields=check, **summarize(list(check.values()))))
    result = summarize(list(fields.values()) + examples)
    return dict(fields=fields, examples=examples, **result)


def original_command(meta, folder, base, kind):
    from . import shared_fit

    parser = shared_fit.inputs(argparse.ArgumentParser())
    if kind == "checked":
        parser.add_argument("--mode", required=True)
        parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args(meta["command"][1:])
    require(
        args.output.resolve() == folder.resolve()
        and args.panel.resolve() == (base / "compact_20261219/panel").resolve()
        and args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
        and args.years == 6
        and args.batch == 2
        and args.seed == 17
        and args.case_cache == 32
        and args.prefix is None
        and args.step is None
        and args.resume is None
        and args.width == CONFIG["width"]
        and args.memory == CONFIG["memory"]
        and args.emphasis == 1,
        "old command or training scope",
    )
    if kind == "conditional":
        require(
            Path(meta["command"][0]).name == "rooted_fit.py"
            and args.fit is None
            and args.epochs == 20
            and args.rate == 0.002
            and args.save_every == 365,
            "old conditional command",
        )
    else:
        require(
            Path(meta["command"][0]).name == "checked_fit.py"
            and args.mode == "checked_control"
            and args.fit.resolve() == (base / ARCHIVES["conditional"][0]).resolve()
            and args.pilot.resolve() == (base / "v2_20261220").resolve()
            and args.epochs == 10
            and args.rate == 0.00025
            and args.save_every == 36,
            "old checked command",
        )
    return args


class Source:
    def __init__(self, config, kind, mode, cpu):
        bind_cpu(cpu)
        from . import checked_fit, daily_fit, rooted_fit, shared_data, shared_fit
        from .fit_water import identity, scripts
        from .memory_inputs import runtime

        self.cpu, self.kind = cpu, kind
        args = SimpleNamespace(root=Path(config["root"]), cpu=cpu, cache=Path(config["cache"]) / f"{kind}-{mode}-{cpu}")
        self.proc, self.runtime = runtime(args)
        self.identity = identity(args)
        require(self.identity["physics"] == PHYSICS and self.identity["precision"] == "float64", "physical runtime")
        require(Path(self.identity["module"]).resolve().parent == Path("jax_orchidee").resolve(), "wrong checkout")
        base = self.base = Path(config["data"])
        relative, digest = ARCHIVES[kind]
        self.folder = base / relative
        self.digest = digest
        self.record = read(self.folder / "run.json")
        r = self.record
        require(
            file_sha(self.folder / "run.json") == digest
            and read(self.folder / "complete.json") == dict(run=digest, updates=r["completed"])
            and r["completed"] == len(r["history"])
            and r["physics"] == PHYSICS
            and r["backend"] == "cpu"
            and r["precision"] == "float64"
            and r["network"] == CONFIG
            and r["days"] == 2190
            and r["batch"] == 2
            and r["parameters"] == 34512
            and r["arms"] == list(daily_fit.FIT_ARMS),
            "original completed training",
        )
        cmd = original_command(r, self.folder, base, kind)
        self.dataset = shared_data.Training(cmd.panel, self.runtime, PHYSICS, 6, None, case_cache=32)
        require(
            self.dataset.roster == r["roster"]
            and r["roster"]["group"] == "train"
            and r["roster"]["prefix"] is None
            and len(r["roster"]["rows"]) == 32
            and len(self.dataset.rows) == 29,
            "fixed training roster",
        )
        self.sources = rooted_fit.SOURCES if kind == "conditional" else checked_fit.SOURCES
        require(r["source"] == scripts(self.sources), "old objective/source version")
        self.tasks = list(shared_fit.steps(self.dataset, cmd.epochs, cmd.seed, cmd.batch))
        self.schedule = __import__("hashlib").sha256(json.dumps(self.tasks).encode()).hexdigest()
        require(
            r["contract"]["schedule"] == self.schedule
            and len(self.tasks) == r["completed"]
            and sum(len(keys) for _, keys in self.tasks) == cmd.epochs * 145
            and all(
                row["step"] == i
                and row["epoch"] == epoch
                and [e["key"] for e in row["examples"]] == [list(k) for k in keys]
                for i, ((epoch, keys), row) in enumerate(zip(self.tasks, r["history"], strict=True), 1)
            ),
            "original ordered schedule",
        )
        require(
            r["rate"] == cmd.rate
            and r["epochs"] == cmd.epochs
            and r["emphasis"] == 1
            and r["contract"]["roster"] == r["roster"]
            and r["contract"]["source"] == r["source"],
            "old optimizer contract",
        )
        if kind == "conditional":
            require(r["kind"] == "rooted_conditional" and r["starting"] is None, "old conditional objective")
            self.objective = rooted_fit.conditional
        else:
            require(
                r["kind"] == "rooted_checked_joint" and r["experiment"]["mode"] == "checked_control",
                "old checked objective",
            )
            self.start = checked_fit.start(cmd.fit, self.dataset.roster, CONFIG)
            self.controls, self.draws = checked_fit.receipt(cmd.pilot, r)
            require(
                self.start == r["starting"] and dict(**self.controls, mode="checked_control") == r["experiment"],
                "old checked diagnostics provenance",
            )
            self.objective = checked_fit.preserve_checks(partial(checked_fit.objective, mode="checked_control"))
            require(len(self.tasks[72][1]) == 1, "first epoch singleton")

    def get(self, site, arm):
        from . import process_fit, shared_fit

        require(site in self.dataset.rows and arm in shared_fit.fit.FIT_ARMS, "outside fixed training samples")
        if self.kind == "checked":
            item, _ = process_fit.labels(self.dataset, site, arm)
            return *item, self.draws[site + "/" + arm]
        c = self.dataset.case(site)
        roots = np.asarray(c.site.initial_roots)
        require(
            np.all(c.site.heat.njsc == 2)
            and roots.shape == (11,)
            and roots[0] == 0
            and np.all(roots >= 0)
            and abs(roots.sum() - 1) < 1e-10,
            "original conditional soil/root domain",
        )
        return self.dataset.read(site, arm)[1], c.site.initial_roots, c.state.fast.humrel, c.days.new_year

    def checkpoint(self, step, init):
        from . import rooted_boundary, shared_fit

        p, norm, loaded = rooted_boundary.load_fit(self.folder, step)
        meta = self.record["checkpoints"][str(step)]
        require(loaded["report"] == self.digest and loaded["weights"] == meta["sha"], "old weights")
        moments = shared_fit.load_tree(self.folder / meta["optimizer"], meta["optimizer_sha"], init(p))
        return p, norm, moments

    def recheck(self):
        from . import checked_fit, shared_data
        from .fit_water import scripts

        require(
            file_sha(self.folder / "run.json") == self.digest
            and self.record["source"] == scripts(self.sources)
            and self.dataset.roster == shared_data.roster(self.dataset.folder, "train"),
            "source or training roster changed",
        )
        if self.kind == "checked":
            require(
                checked_fit.receipt(self.base / "v2_20261220", self.record)[0] == self.controls
                and checked_fit.start(self.base / ARCHIVES["conditional"][0], self.dataset.roster, CONFIG)
                == self.start,
                "checked control changed",
            )


def make_source(config, kind, mode, cpu):
    return Source(config, kind, mode, cpu)


def save(path, record):
    from .long_panel import save_json

    save_json(path, record)


def run_method(config, kind, mode):
    import traceback

    bind_cpu(2)
    import jax
    import psutil

    from . import rooted_boundary, shared_fit
    from .fit_water import scripts

    wall, cpu = perf_counter(), process_time()
    proc = psutil.Process()
    out = Path(config["output"]) / kind / mode
    out.mkdir(parents=True, exist_ok=False)
    path = out / "run.json"
    record = dict(
        kind=kind,
        mode=mode,
        status="running",
        history=[],
        checks={},
        checkpoints={},
        method=scripts(("training_parallel", "training_replay")),
    )
    save(path, record)
    remote = None
    snapshots = dict(checkpoints={}, gradients={})
    try:
        if mode == "parallel":
            remote = parallel.Remote(FACTORY, (config, kind, mode, 4))
        worker = parallel.Worker(FACTORY, (config, kind, mode, 2))
        source = worker.source
        record.update(
            identity=source.identity,
            original=source.digest,
            schedule=source.schedule,
            original_command=source.record["command"],
            roster=source.record["roster"],
            original_source=source.record["source"],
            runtime=source.runtime,
        )
        init, update = shared_fit.optimizer(source.record["rate"])
        p, norm, moments = source.checkpoint(0, init)
        record["initial_adam"] = compare_tree(moments, init(p))
        if kind == "conditional":
            record["initial_weights"] = compare_tree(p, rooted_boundary.initialize(**CONFIG))
        else:
            a, n, _ = rooted_boundary.load_fit(source.base / ARCHIVES["conditional"][0])
            record["initial_weights"] = compare_tree((p, norm), (a, n))
        record["original_checkpoint_hashes"] = {
            str(i): source.record["checkpoints"][str(i)] for i in (STEPS if kind == "conditional" else (*STEPS, 72, 73))
        }

        def check_checkpoint(step):
            actual = jax.device_get((p, norm, moments))
            archived = jax.device_get(source.checkpoint(step, init))
            record["checkpoints"][str(step)] = dict(
                network=compare_tree(archived[:2], actual[:2]),
                adam=compare_tree(archived[2], actual[2]),
            )
            snapshots["checkpoints"][step] = actual

        check_checkpoint(0)
        keys = source.tasks[0][1]
        if remote is not None:
            remote.submit("prepare", *jax.device_get((p, norm)), keys[1])
        begin = perf_counter()
        record["compile"] = {"local": worker.prepare(p, norm, keys[0])}
        if remote is not None:
            record["compile"]["remote"] = remote.receive()
        record["compile"]["wall_s"] = perf_counter() - begin
        save(path, record)
        print(kind, mode, "compiled", flush=True)
        sequence = tuple(range(1, 11)) + ((73,) if kind == "checked" else ())
        for step in sequence:
            if step == 73:
                p, norm, moments = source.checkpoint(72, init)
                check_checkpoint(72)
            epoch, keys = source.tasks[step - 1]
            start, work = perf_counter(), process_time()
            rows = parallel.ordered_batch(worker, remote, p, norm, keys)
            require(len(rows) == len(keys), "missing training example")
            p, moments, gn, dn, diagnostics, grads = parallel.apply_batch(p, moments, rows, update)
            result = dict(
                step=step,
                epoch=epoch,
                examples=list(diagnostics),
                loss=float(np.mean([r["loss"] for r in diagnostics])),
                norm=gn,
                update=dn,
                local_cpu_s=process_time() - work,
                wall_s=perf_counter() - start,
            )
            record["history"].append(result)
            record["checks"][str(step)] = compare_row(source.record["history"][step - 1], result, kind)
            snapshots["gradients"][step] = jax.device_get(grads)
            if step in (*STEPS, 73):
                check_checkpoint(step)
            save(path, record)
            print(kind, mode, step, round(result["wall_s"], 3), record["checks"][str(step)]["pass_all"], flush=True)
        source.recheck()
        record["local_worker"] = worker.finish()
        if remote is not None:
            record["remote_worker"] = remote.finish()
            remote = None
        require(record["method"] == scripts(("training_parallel", "training_replay")), "replay source changed")
        checks = [record["initial_adam"], record["initial_weights"], *record["checks"].values()]
        checks += [r for ck in record["checkpoints"].values() for r in ck.values()]
        record["status"] = "ok" if all(c["pass_all"] for c in checks) else "comparison-failed"
    except Exception as exc:
        record.update(status="failed", failure=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
    finally:
        if remote is not None:
            remote.close()
        record.update(
            local_cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            local_peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        record["sum_cpu_s"] = record["local_cpu_s"] + record.get("remote_worker", {}).get("cpu_s", 0.0)
        save(path, record)
    return record, snapshots


def compare_methods(serial, both, kind):
    first, a = serial
    second, b = both
    rows = {str(r["step"]): compare_row(r, s, kind) for r, s in zip(first["history"], second["history"], strict=True)}
    require(
        set(a["checkpoints"]) == set(b["checkpoints"]) and set(a["gradients"]) == set(b["gradients"]), "replay segments"
    )
    checkpoints = {str(i): compare_tree(x, b["checkpoints"][i]) for i, x in a["checkpoints"].items()}
    gradients = {str(i): compare_tree(x, b["gradients"][i]) for i, x in a["gradients"].items()}
    all_checks = list(rows.values()) + list(checkpoints.values()) + list(gradients.values())
    return dict(rows=rows, checkpoints=checkpoints, gradients=gradients, **summarize(all_checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "output", "cache"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--kind", choices=tuple(ARCHIVES), required=True)
    args = parser.parse_args()
    bind_cpu(2)
    config = {k: str(getattr(args, k).resolve()) for k in ("root", "data", "output", "cache")}
    kind = args.kind
    serial, one = parallel.isolated(METHOD, (config, kind, "serial"))
    both, two = parallel.isolated(METHOD, (config, kind, "parallel"))
    comparison = compare_methods(serial, both, kind)
    first, second = serial[0], both[0]
    result = dict(
        kind=kind,
        serial=dict(supervisor=one, receipt=file_sha(args.output / kind / "serial/run.json"), status=first["status"]),
        parallel=dict(
            supervisor=two, receipt=file_sha(args.output / kind / "parallel/run.json"), status=second["status"]
        ),
        comparison=comparison,
        status="ok" if comparison["pass_all"] and first["status"] == second["status"] == "ok" else "comparison-failed",
    )
    save(args.output / kind / "comparison.json", result)
    print(kind, result["status"], "comparison", comparison["mismatch"], comparison["max_abs"], flush=True)
    require(result["status"] == "ok", "replay comparison failed")


if __name__ == "__main__":
    main()
