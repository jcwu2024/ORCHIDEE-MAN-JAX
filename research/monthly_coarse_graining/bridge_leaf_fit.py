"""B24b: full-history, paired M48 training with dawn leaf-state supervision."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_leaf_objective as leaf
from . import bridge_pair_fit as pair
from . import shared_data, shared_fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = pair.old.BASE / "leaf"
SEEDS = pair.SEEDS
JOINT = {
    43: "4d1b69616ddf40d7a1ddc1d31a791778ad7bd10edea99b37abf71d5f06394b35",
    71: "0bd4b7c6c2670f5780138c26db45648e0751880764b79e466e47e089a3483758",
}
SOURCES = tuple(
    dict.fromkeys(
        (*pair.SOURCES, "bridge_direction_control", "bridge_leaf_objective", "bridge_leaf_fit", "bridge_leaf_control")
    )
)
ATOL = 1e-8


def options(control=False):
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    if control:
        parser.set_defaults(name="control", resume=None)
    else:
        parser.add_argument("--name", choices=("leaf", "leaf_pair"), required=True)
        parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(pair.replay.ENV)
    return args


def location(root, name, seed):
    verify(name in leaf.WEIGHTS and seed in SEEDS, "B24b registered location")
    return Path(root) / BASE / name / str(seed)


def definition(root, seed, name):
    verify(sha(leaf.PLAN) == leaf.PLAN_SHA and name in leaf.WEIGHTS, "B24b registration")
    spec, tasks, inputs, parent = pair.definition(root, seed, "joint")
    folder = root / pair.BASE / "fit/joint" / str(seed)
    verify(
        read_json(folder / "complete.json") == dict(run=JOINT[seed], updates=232)
        and not (folder / "failure.json").exists(),
        "B24b sealed B10 joint",
    )
    pair.check_record(folder, read_json(folder / "run.json", JOINT[seed]), spec, tasks)
    fields = dict(
        control=name == "control", leaf_mode=name, leaf_weights=list(leaf.WEIGHTS[name]), source=scripts(SOURCES)
    )
    contract = dict(
        spec["contract"],
        **fields,
        protocol=leaf.PLAN_SHA,
        joint=JOINT[seed],
        joint_protocol=pair.PLAN_SHA,
        joint_control=spec["contract"]["control_report"],
        control_report=None,
    )
    if name != "control":
        from . import bridge_leaf_control

        contract["control_report"] = bridge_leaf_control.checked(location(root, "control", seed), contract, spec, tasks)
    return dict(spec, **fields, contract=contract), tasks, inputs, parent


def with_lai(dataset, site, arm, years):
    case = dataset.case(site, years)
    _, _, folder, row = dataset.paths[site, years]
    params, z = shared_data.reference(folder, row, case, arm)
    verify(
        z["obs"].shape == (365 * years, 6)
        and z["carbon.valid"].all()
        and np.max(np.abs(z["carbon.balance"])) < ATOL
        and z["lai"].shape == (365 * years,),
        "B24b physical labels",
    )
    np.testing.assert_array_equal(z["clock"], case.days.end_clock)
    np.testing.assert_array_equal(z["lai"][0], case.state.plant.lai)
    np.testing.assert_allclose(z["lai"][1:], 0.0153 * z["carbon"][:-1, 0], rtol=0, atol=1e-10)
    sample = shared_data.fit.sample(case.site, case.state, case.days, z)
    target = shared_data.joint.Target(
        np.column_stack((z["obs"], z["lai"])), sample.target, sample.moisture, sample.roots
    )
    return case.site, case.state, params, case.days, target


def audit(arm_values, info, extra, table, name):
    """Compare every compiled arm to separately reduced host LAI values and VJP."""
    x, y = (np.stack([a[:, 6] for a in extra[k]]) for k in ("obs", "labels"))
    ref = leaf.numpy_terms(x, y, table, name)
    values = np.asarray(arm_values)
    verify(values.shape == (5, 5) and np.isfinite(values).all(), "B24b five arm diagnostics")
    np.testing.assert_array_equal(values[:, 4], ref["wrong_days"])
    w = leaf.WEIGHTS[name]
    add = w[0] * ref["level"].mean() + w[1] * ref["response"][1:].mean()
    errors = dict(
        level=np.max(np.abs(ref["level"] - values[:, 1])),
        response=np.max(np.abs(ref["response"] - values[:, 2])),
        adjoint=np.max(np.abs(extra["adj"][:, 6] - ref["adj"])),
        objective=abs(info["loss"] + add - values[:, 0].mean()),
        dawn=np.max(values[:, 3]),
    )
    verify(all(0 <= v <= ATOL for v in errors.values()), "B24b loss, entry time or paired derivative")
    return dict(
        mode=name,
        objective_value=float(values[:, 0].mean()),
        added=float(add),
        level=values[:, 1].tolist(),
        response=values[:, 2].tolist(),
        wrong_days=ref["wrong_days"].tolist(),
        lai_mae=ref["lai_mae"].tolist(),
        adjoint_norm=float(np.linalg.norm(extra["adj"][:, 6])),
        checks={k: float(v) for k, v in errors.items()},
    )


def check_leaf(row, name):
    item = row["leaf"]
    levels, changes, wrong, errors = (np.asarray(item[k]) for k in ("level", "response", "wrong_days", "lai_mae"))
    a, b = leaf.WEIGHTS[name]
    verify(
        all(x.shape == (5,) and np.isfinite(x).all() and np.all(x >= 0) for x in (levels, changes, wrong, errors))
        and (wrong == np.floor(wrong)).all()
        and max(wrong) <= 365 * row["examples"][0]["years"]
        and item["mode"] == name
        and changes[0] <= 1.0e-12
        and set(item["checks"]) == {"level", "response", "adjoint", "objective", "dawn"}
        and all(0 <= v <= ATOL for v in item["checks"].values())
        and 0 <= item["adjoint_norm"]
        and np.isfinite(item["adjoint_norm"])
        and (b or item["adjoint_norm"] == 0)
        and abs(item["added"] - (a * levels.mean() + b * changes[1:].mean())) <= ATOL
        and abs(item["objective_value"] - row["loss"] - item["added"]) <= ATOL,
        "B24b trajectory diagnostics",
    )


def check_record(folder, record, spec, tasks):
    pair.check_record(folder, record, spec, tasks)
    for row in record["history"]:
        check_leaf(row, spec["leaf_mode"])


def verify_fit(root, folder):
    folder = Path(folder)
    record = read_json(folder / "run.json")
    name, seed = record["leaf_mode"], record["contract"]["seed"]
    verify(
        name != "control"
        and folder.resolve() == location(root, name, seed).resolve()
        and not (folder / "failure.json").exists()
        and record["completed"] == 232
        and read_json(folder / "complete.json") == dict(run=sha(folder / "run.json"), updates=232),
        "B24b sealed final fit",
    )
    spec, tasks, _, _ = definition(root, seed, name)
    check_record(folder, record, spec, tasks)
    return record


class Source(pair.Source):
    def __init__(self, args):
        self.start, self.c = perf_counter(), process_time()
        self.cpu, self.name = args.cpu, args.name
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        pair.parents.check_runtime(args, ids)
        self.spec, self.tasks, inputs, self.parent = definition(args.root, args.seed, self.name)
        self.years = self.spec["contract"]["years"]
        self.dataset = pair.old.scale_base_fit.Subset(self.spec, inputs, self.runtime)
        verify(
            self.runtime == self.spec["expected_runtime"] and list(self.dataset.rows) == list(self.years),
            "B24b roster and runtime",
        )
        self.pre = False
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})
        self.kernels = {}
        self.values = []
        self.factors = np.asarray(leaf.WEIGHTS[self.name], dtype=np.float64)

    def info(self):
        return dict(**super().info(), peak_private_mib=self.proc.memory_info().peak_pagefile / 2**20)

    def get(self, site, arm):
        return with_lai(self.dataset, site, arm, self.years[site])

    def tracked(self, exe):
        """Adapt only the auxiliary return to the unmodified B10 five-arm gradient engine."""

        def execute(*args):
            error, ((value, (result, diagnostics)), gradient) = exe(*args, self.factors)
            self.values.append(diagnostics)
            return error, ((value, result), gradient)

        return execute

    def prepare(self, p, norm):
        import jax

        forward, grad = leaf.kernels()
        for n, s in pair.representatives(self.tasks, self.years).items():
            item, load = pair.measured(lambda: jax.block_until_ready(jax.device_put(self.get(s, "base"))))
            truth = item[-1].obs
            f, fb = pair.compile_checked(forward, p, norm, *item[:-1])
            g, gb = pair.compile_checked(
                grad, p, norm, *item, truth, truth, np.zeros_like(truth), np.bool_(True), np.ones(2), self.factors
            )
            self.kernels[n] = (f, self.tracked(g))
            self.record["builds"][n] = dict(site=s, loading=load, forward=fb, gradient=gb)
            print("compiled", n, s, gb["temp_bytes"], self.info(), flush=True)

    def evaluate(self, p, norm, site, name=None):
        name = self.name if name is None else name
        verify(self.name == "control" or name == self.name, "B24b fixed training mode")
        self.factors = np.asarray(leaf.WEIGHTS[name], dtype=np.float64)
        self.values = []
        row, g, extra = super().station(p, norm, site, "joint")
        # B10 computes arms 1..4, then the base with their summed reference cotangent.
        values = self.values[-1:] + self.values[:-1]
        case = self.dataset.case(site, self.years[site])
        table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
        row["leaf"] = audit(values, row, extra, table, name)
        check_leaf(row, name)
        return row, g, extra


def checkpoint(src, path, step, p, norm, state):
    import jax

    r = src.record
    if str(step) not in r["checkpoints"]:
        name, opt = pair.window_fit.ck_files(step)
        r["checkpoints"][str(step)] = dict(
            file=name,
            sha=shared_fit.fit.save(path / name, p, norm),
            optimizer=opt,
            optimizer_sha=shared_fit.save_tree(path / opt, state),
        )
        jax.tree.map(np.testing.assert_array_equal, (p, norm, state), pair.parents.restore(path, r, step))
        if step == 0:
            verify(all(r["checkpoints"]["0"][k] == v for k, v in r["initial"].items()), "B24b same initial state")
    r.update(completed=step, **src.info())
    write(path / "run.json", r)
    print(src.name, r["contract"]["seed"], step, round(r["cpu_s"], 2), round(r["peak_private_mib"], 2), flush=True)


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == location(args.root, args.name, args.seed).resolve(), "B24b training path")
    src = Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    step = 0
    try:
        p, norm, state, update = src.initial()
        if args.resume is not None:
            check_record(args.resume, read_json(args.resume / "run.json"), src.spec, src.tasks)
        p, state = pair.resume(args, src, p, norm, state)
        r["setup_cpu_s"] = process_time() - src.c
        src.prepare(p, norm)
        start = len(r["history"])
        checkpoint(src, path, start, p, norm, state)
        for step, (epoch, keys) in enumerate(src.tasks[start:], start + 1):
            t, c = perf_counter(), process_time()
            info, grad, _ = src.evaluate(p, norm, keys[0][0])
            p, state, gn, dn = jax.block_until_ready(update(p, state, grad))
            pair.finite((p, state, gn, dn))
            row = dict(
                **info,
                step=step,
                epoch=epoch,
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
            )
            pair.check_row(row, step, (epoch, keys), r["contract"])
            r["history"].append(row)
            if pair.keep(step):
                checkpoint(src, path, step, p, norm, state)
        spec, tasks, _, _ = definition(args.root, args.seed, args.name)
        check_record(path, read_json(path / "run.json"), spec, tasks)
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json"), updates=step))
        print("complete", args.name, args.seed, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(step=step, last_saved=r.get("completed"), reason=repr(exc), **src.info()))
        raise


if __name__ == "__main__":
    run(options())
