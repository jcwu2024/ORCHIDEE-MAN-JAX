"""Equal-budget substitution of real single-parameter arms in the unchanged B10 joint update."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_direction_plan as plan
from . import bridge_direction_reference as teacher
from . import bridge_pair_fit as pair
from . import shared_assess, shared_data, shared_fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = plan.BASE
SEEDS = pair.SEEDS
SOURCES = tuple(dict.fromkeys((*teacher.SOURCES, *pair.SOURCES, "bridge_direction_fit", "bridge_direction_control")))
PAIRS = ("slow", "resp", "alloc", "residence")
SLOTS = tuple(pair.obj.ARMS)
JOINT = {
    43: "4d1b69616ddf40d7a1ddc1d31a791778ad7bd10edea99b37abf71d5f06394b35",
    71: "0bd4b7c6c2670f5780138c26db45648e0751880764b79e466e47e089a3483758",
}
parents, replay, window_fit = pair.parents, pair.replay, pair.window_fit


def location(root, phase, seed):
    verify(phase in ("control", "fit") and seed in SEEDS, "B18 scope")
    return Path(root) / BASE / phase / str(seed)


def arms(axis):
    verify(axis in PAIRS, "B18 slow axis")
    return (*SLOTS[:3], axis + "_minus", axis + "_plus")


def rotate(tasks, years, selection, teachers):
    """The ordinal in the original 38 never collapses when another site fails."""
    fit = selection["fit"]
    verify(
        len(set(fit)) == len(fit) == 38
        and len(tasks) == 232
        and set(teachers) == set(selection["new"])
        and set(fit).isdisjoint(selection["diagnostic"] + selection["legacy"])
        and all(years[k] == 6 for k in fit),
        "B18 permissible exposure",
    )
    eligible = {s: i for i, s in enumerate(fit) if teachers[s]["status"] == "admitted"}
    verify(len(eligible) >= 30, "B18 insufficient approved directional coverage")
    schedule = []
    audit = {s: [] for s in years}
    for e, keys in tasks:
        s = keys[0][0]
        verify(1 <= e <= 4 and keys == [(s, k) for k in SLOTS], "B10 unchanged order")
        ax = PAIRS[(eligible[s] + e - 1) % 4] if s in eligible else "slow"
        audit[s].append((e, ax))
        schedule.append((e, [(s, k) for k in arms(ax)]))
    for s, exposures in audit.items():
        verify(
            [e for e, _ in exposures] == [1, 2, 3, 4]
            and {a for _, a in exposures} == (set(PAIRS) if s in eligible else {"slow"}),
            "B18 per-station schedule",
        )
    verify(sum(years[s] for _, keys in schedule for s, _ in keys) == 9840, "B18 sample exposure")
    return schedule, list(eligible)


def supplemental(root, row, case, name):
    """Convert only same-site, fixed-ARJV complete six-year teacher fields to native targets."""
    verify(
        row["status"] == "admitted" and name in plan.ARMS[1:] and set(row["arms"]) == set(plan.ARMS),
        "B18 supplemental training arm",
    )
    folder = Path(root) / row["folder"]
    verify(folder.resolve().is_relative_to((Path(root) / BASE / "teacher").resolve()), "B18 label path")
    site = row["site"]
    params, z = teacher.read(root, {"sites": {site: row}}, site, name, case)
    np.testing.assert_array_equal(params, case.params * np.asarray(plan.native.ARMS[name]))
    verify(
        z["obs"].shape == (2190, 6) and np.all(z["carbon.valid"]) and np.max(abs(z["carbon.balance"])) < 1e-8,
        "B18 supplemental identity",
    )
    sample = shared_data.fit.sample(case.site, case.state, case.days, z)
    target = shared_data.joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
    return case.site, case.state, params, case.days, target


class Exposure:
    """Local slot adapter. The B10 station function differentiates all five true trajectories unchanged."""

    def __init__(self, source, site, names):
        verify(tuple(names) in {arms(a) for a in PAIRS}, "B18 valid 5-arm update")
        self.years, self.kernels, self.cpu = source.years, source.kernels, source.cpu
        self.source, self.site, self.names = source, site, tuple(names)
        self.seen = []

    def get(self, site, slot):
        verify(site == self.site and slot in SLOTS, "B18 station slots")
        arm = self.names[SLOTS.index(slot)]
        item = self.source.get(site, arm)
        c = self.source.dataset.case(site, self.years[site])
        scale = shared_data.ARMS[arm] if arm in SLOTS else plan.native.ARMS[arm]
        np.testing.assert_array_equal(item[2], c.params * np.asarray(scale))
        self.seen.append(arm)
        return item

    def evaluate(self, p, norm):
        row, g, extra = pair.Source.station(self, p, norm, self.site, "joint")
        verify(tuple(self.seen) == self.names, "B18 wrong or duplicate physical operand")
        for item, slot, actual in zip(row["examples"], SLOTS, self.names, strict=True):
            verify(item["key"] == [self.site, slot], "B18 wrong internal position")
            item["key"] = [self.site, actual]
        return row, g, extra


def verification(root, ticket, records):
    """Require an actual full-array independent check before the fit, retaining failed attempts."""
    folder = Path(root) / BASE / "teacher/verification"
    successes = sorted(folder.glob("attempt-*/complete.json"))
    verify(bool(successes), "B18 independent teacher readback required")
    seal = read_json(successes[0])
    data = read_json(successes[0].parent / "run.json", seal["run"])
    verify(
        data["teacher"] == ticket
        and data["contract"] == records["contract"]
        and data["source"] == records["source"]
        and data["runtime"] == records["runtime"]
        and seal["sites"] == len(data["sites"]) == 46
        and list(data["sites"]) == list(records["sites"]),
        "B18 verification input",
    )
    for site, item in records["sites"].items():
        ref = data["sites"][site]
        last = ref["attempts"][-1]
        verify(
            ref["role"] == item["role"] and ref["status"] == item["status"] and last["receipt"] == item["receipt"],
            "B18 verification roles or receipt",
        )
        if item["status"] == "admitted":
            verify(
                set(last["arms"]) == set(plan.ARMS)
                and all(
                    x["status"] == "checked"
                    and x["report"] == item["report"]
                    and x["sha"] == item["arms"][a]
                    and x["last_clock"] == 140160
                    and x["fields"] > 0
                    for a, x in last["arms"].items()
                ),
                "B18 label proof",
            )
    return seal["run"]


def definition(root, seed, control=False):
    spec, original, inputs, parent = pair.definition(root, seed, "joint")
    folder = root / pair.BASE / "fit/joint" / str(seed)
    old = read_json(folder / "run.json", JOINT[seed])
    verify(
        read_json(folder / "complete.json") == dict(run=JOINT[seed], updates=232)
        and old["completed"] == 232
        and not (folder / "failure.json").exists(),
        "B18 same-seed reference",
    )
    pair.check_record(folder, old, spec, original)
    runtime_id = spec["expected_runtime"]
    data = pair.old.scale_base_fit.Subset(spec, inputs, runtime_id)
    selection, selected = plan.selection(root, runtime_id, data)
    records, ticket = teacher.sealed(root, runtime_id, data)
    verify(records["selection"] == selected, "B18 teacher selection")
    tasks, active = rotate(original, spec["contract"]["years"], selection, records["sites"])
    fields = dict(control=control, rotation="rotate", source=scripts(SOURCES))
    contract = dict(
        spec["contract"],
        **fields,
        protocol=plan.PLAN_SHA,
        joint=JOINT[seed],
        joint_protocol=pair.PLAN_SHA,
        joint_control=spec["contract"]["control_report"],
        selection=selected,
        teacher=ticket,
        verification=verification(root, ticket, records),
        rotated_sites=active,
        original_schedule=spec["contract"]["schedule"],
        schedule=parents.digest(tasks),
        control_report=None,
    )
    if not control:
        from .bridge_direction_control import checked

        contract["control_report"] = checked(location(root, "control", seed), seed, contract, spec, tasks)
    included = {s: records["sites"][s] for s in active}
    return dict(spec, **fields, contract=contract), tasks, data, parent, included


def verify_fit(root, folder):
    root, path = Path(root), Path(folder)
    r = read_json(path / "run.json")
    seed = r["contract"]["seed"]
    verify(
        path.resolve() == location(root, "fit", seed).resolve()
        and not (path / "failure.json").exists()
        and r["completed"] == 232
        and read_json(path / "complete.json") == dict(run=sha(path / "run.json"), updates=232),
        "B18 unsealed training",
    )
    spec, tasks, _, _, _ = definition(root, seed)
    pair.check_record(path, r, spec, tasks)
    return r


def load(root, seed):
    path = location(root, "fit", seed)
    r = verify_fit(root, path)
    ck = shared_assess.provenance(path, 232, r["roster"])
    p, norm, _ = parents.restore(path, r, 232)
    verify(ck["network"] == r["network"] and ck["weights"] == r["checkpoints"]["232"]["sha"], "B18 final network")
    return r, ck, p, norm


class Source(pair.Source):
    def __init__(self, args, control=False):
        self.start, self.c = perf_counter(), process_time()
        self.root, self.cpu = args.root, args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, self.dataset, self.parent, self.extra = definition(args.root, args.seed, control)
        self.years = self.spec["contract"]["years"]
        verify(
            self.runtime == self.spec["expected_runtime"]
            and list(self.extra) == self.spec["contract"]["rotated_sites"]
            and list(self.dataset.rows) == list(self.years),
            "B18 original runtime and inputs",
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def get(self, site, arm):
        if arm in SLOTS:
            return super().get(site, arm)
        verify(
            site in self.extra and self.extra[site]["role"] == "fit" and self.years[site] == 6, "B18 label out of scope"
        )
        return supplemental(self.root, self.extra[site], self.dataset.case(site, 6), arm)

    def evaluate(self, p, norm, keys):
        site = keys[0][0]
        verify(all(s == site for s, _ in keys), "B18 same-station batch")
        return Exposure(self, site, [a for _, a in keys]).evaluate(p, norm)


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == location(args.root, "fit", args.seed).resolve(), "B18 training location")
    src = Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    p, norm, state, update = src.initial()
    p, state = pair.resume(args, src, p, norm, state)
    r["setup_cpu_s"] = process_time() - src.c
    src.prepare(p, norm)

    def save(step):
        ck = r["checkpoints"]
        if str(step) not in ck:
            name, opt = window_fit.ck_files(step)
            ck[str(step)] = dict(
                file=name,
                optimizer=opt,
                sha=shared_fit.fit.save(path / name, p, norm),
                optimizer_sha=shared_fit.save_tree(path / opt, state),
            )
            jax.tree.map(np.testing.assert_array_equal, (p, norm, state), parents.restore(path, r, step))
            if step == 0:
                verify(all(ck["0"][k] == v for k, v in r["initial"].items()), "B18 first state")
        r.update(completed=step, **src.info())
        write(path / "run.json", r)
        print("rotate", args.seed, step, round(r["cpu_s"], 2), round(r["peak_mib"], 2), flush=True)

    start = len(r["history"])
    save(start)
    for i, (epoch, keys) in enumerate(src.tasks[start:], start + 1):
        tick, cpu = perf_counter(), process_time()
        try:
            data, g, _ = src.evaluate(p, norm, keys)
            p, state, gn, dn = jax.block_until_ready(update(p, state, g))
            pair.finite((p, state, gn, dn))
            row = dict(
                **data,
                epoch=epoch,
                step=i,
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - tick,
            )
            pair.check_row(row, i, (epoch, keys), r["contract"])
            r["history"].append(row)
            if pair.keep(i):
                save(i)
        except Exception as exc:
            write(
                path / "failure.json",
                dict(step=i, keys=keys, last_saved=r["completed"], reason=repr(exc), **src.info()),
            )
            raise
    spec, tasks, _, _, _ = definition(args.root, args.seed)
    pair.check_record(path, read_json(path / "run.json"), spec, tasks)
    r.update(**src.info())
    write(path / "run.json", r)
    write(path / "complete.json", dict(run=sha(path / "run.json"), updates=len(tasks)))
    print("complete", args.seed, r["cpu_s"], flush=True)


def options(control=False):
    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    if not control:
        cli.add_argument("--resume", type=Path)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    os.environ.update(replay.ENV)
    return args


if __name__ == "__main__":
    run(options())
