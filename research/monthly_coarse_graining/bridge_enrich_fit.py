"""B23 CO2-matched continuation with unchanged B10 joint derivatives and M48."""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_direction_fit as prior
from . import bridge_enrich_reference as teacher
from . import bridge_pair_fit as pair
from . import shared_assess, shared_data, shared_fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE, PLAN, PLAN_SHA = teacher.BASE, teacher.PLAN, teacher.PLAN_SHA
SEEDS, JOINT, SLOTS = pair.SEEDS, prior.JOINT, tuple(pair.obj.ARMS)
SOURCES = tuple(dict.fromkeys((*teacher.SOURCES, *prior.SOURCES, "bridge_enrich_fit", "bridge_enrich_control")))
parents, replay, window_fit = pair.parents, pair.replay, pair.window_fit
options = prior.options
HIGH = 1.2


def location(root, phase, seed):
    verify(phase in ("control", "fit") and seed in SEEDS, "B23 scope")
    return Path(root) / BASE / phase / str(seed)


def exposure(tasks, years, groups, records):
    """Keep the original ordinal, even when a station's new labels failed."""
    fit = groups["fit"]
    verify(
        len(set(fit)) == len(fit) == 38
        and len(tasks) == 232
        and len(years) == 58
        and set(records) == set(years) == set(fit) | set(groups["diagnostic"])
        and set(fit).isdisjoint(groups["diagnostic"])
        and {s for s, n in years.items() if n == 24} == set(groups["long"])
        and len(groups["long"]) == 8
        and all(years[s] == 6 for s in fit),
        "B23 time and station partition",
    )
    eligible = {}
    for i, s in enumerate(fit):
        row = records[s]
        verify(row["role"] == row["group"] == "fit" and row["site"] == s, "B23 station mismatch")
        if row["status"] != "admitted":
            continue
        verify(row["zero_control"] is True and set(row["arms"]["1.2"]) == set(SLOTS), "B23 incomplete five arms")
        eligible[s] = i
    verify(len(eligible) >= 30, "B23 insufficient matched stations")
    schedule = []
    seen = {s: [] for s in years}
    for epoch, keys in tasks:
        site = keys[0][0]
        verify(keys == [(site, k) for k in SLOTS], "B23 changed five-arm order")
        high = site in eligible and (eligible[site] + epoch - 1) % 2 == 0
        factor = HIGH if high else 1.0
        seen[site].append((epoch, factor))
        schedule.append((epoch, site, factor))
    for site, values in seen.items():
        verify(
            [e for e, _ in values] == [1, 2, 3, 4]
            and sum(f == HIGH for _, f in values) == (2 if site in eligible else 0),
            "B23 per-site exposure",
        )
    verify(sum(years[s] * len(SLOTS) for _, s, _ in schedule) == 9840, "B23 changed budget")
    return schedule, {s: records[s] for s in eligible}


def supplemental(root, row, case, arm):
    verify(
        row["role"] == "fit"
        and row["status"] == "admitted"
        and row["zero_control"] is True
        and arm in SLOTS
        and set(row["arms"]["1.2"]) == set(SLOTS),
        "B23 unapproved supplemental arm",
    )
    params, fields = teacher.read(root, row, case, HIGH, arm)
    np.testing.assert_array_equal(params, case.params * np.asarray(shared_data.ARMS[arm]))
    days = teacher.changed_days(case.days, HIGH)
    np.testing.assert_array_equal(fields["clock"], days.end_clock)
    verify(
        fields["obs"].shape == (2190, 6)
        and np.all(fields["carbon.valid"])
        and np.max(abs(fields["carbon.balance"])) < 1e-8,
        "B23 supplemental target",
    )
    sample = shared_data.fit.sample(case.site, case.state, days, fields)
    np.testing.assert_array_equal(sample.weather[..., -1], days.air.ccanopy)
    target = shared_data.joint.Target(fields["obs"], sample.target, sample.moisture, sample.roots)
    return case.site, case.state, params, days, target


class Exposure:
    """A view of one five-arm batch. The original B10 station function handles both VJPs."""

    def __init__(self, source, site, factor):
        verify(factor in (1.0, HIGH) and not isinstance(factor, bool), "B23 unsupported training factor")
        if factor == HIGH:
            verify(site in source.extra and source.years[site] == 6, "B23 supplemental station out of scope")
        self.years, self.kernels, self.cpu = source.years, source.kernels, source.cpu
        self.source, self.site, self.factor = source, site, factor
        self.seen = []

    def get(self, site, arm):
        verify(site == self.site and arm in SLOTS, "B23 changed batch")
        case = self.source.dataset.case(site, self.years[site])
        if self.factor == HIGH:
            item = supplemental(self.source.root, self.source.extra[site], case, arm)
        else:
            item = self.source.get(site, arm)
        np.testing.assert_array_equal(item[2], case.params * np.asarray(shared_data.ARMS[arm]))
        days = item[3]
        np.testing.assert_array_equal(days.end_clock, case.days.end_clock)
        np.testing.assert_array_equal(days.air.ccanopy, np.asarray(case.days.air.ccanopy) * self.factor)
        if not self.seen:
            self.co2 = teacher.exposure(case.days, days, self.factor, {"co2": teacher.annual_co2(case.days)})
        self.seen.append(arm)
        return item

    def evaluate(self, p, norm):
        row, g, extra = pair.Source.station(self, p, norm, self.site, "joint")
        verify(tuple(self.seen) == SLOTS, "B23 duplicate or missing physical arm")
        row.update(factor=self.factor, co2=self.co2)
        return row, g, extra


def definition(root, seed, control=False):
    spec, original, inputs, parent = pair.definition(root, seed, "joint")
    folder = root / pair.BASE / "fit/joint" / str(seed)
    old = read_json(folder / "run.json", JOINT[seed])
    verify(
        read_json(folder / "complete.json") == dict(run=JOINT[seed], updates=232)
        and old["completed"] == 232
        and not (folder / "failure.json").exists(),
        "B23 same-seed reference",
    )
    pair.check_record(folder, old, spec, original)
    ident = spec["expected_runtime"]
    data = pair.old.scale_base_fit.Subset(spec, inputs, ident)
    groups, selected = teacher.selection(root, ident, data)
    records, proof = teacher.sealed(root, ident, data)
    verify(proof["selection"] == selected and sha(PLAN) == PLAN_SHA, "B23 selection or protocol changed")
    schedule, included = exposure(original, spec["contract"]["years"], groups, records)
    fields = dict(control=control, rotation="enrich", source=scripts(SOURCES))
    contract = dict(
        spec["contract"],
        **fields,
        protocol=PLAN_SHA,
        joint=JOINT[seed],
        joint_protocol=pair.PLAN_SHA,
        joint_control=spec["contract"]["control_report"],
        selection=selected,
        teacher=proof["teacher"],
        verification=proof["verification"],
        rotated_sites=list(included),
        original_schedule=spec["contract"]["schedule"],
        exposure=parents.digest(schedule),
        control_report=None,
    )
    if not control:
        from .bridge_enrich_control import checked

        contract["control_report"] = checked(location(root, "control", seed), seed, contract, spec, original)
    return dict(spec, **fields, contract=contract), original, data, parent, included, schedule


def check_concentration(row, scheduled, years):
    epoch, site, factor = scheduled
    meta = row["co2"]
    actual, reference = (np.asarray(meta[k]) for k in ("actual", "original"))
    verify(
        row["epoch"] == epoch
        and row["examples"][0]["key"][0] == site
        and row["factor"] == meta["factor"] == factor
        and meta["network"] == meta["physical"]
        and meta["other_operands_equal"] is True
        and reference.shape == actual.shape == (years[site],)
        and np.isfinite(actual).all()
        and np.all(actual > 0)
        and (factor == 1.0 or (years[site] == 6 and factor == HIGH)),
        "B23 changed scheduled exposure",
    )
    np.testing.assert_array_equal(actual, reference * factor)
    for values, key in ((actual, "physical"), (reference, "original_air")):
        cc = np.repeat(values, 365 * 48).reshape(-1, 48)
        verify(meta[key] == teacher.array_receipt(cc), "B23 half-hour concentration summary")


def check_record(folder, r, spec, tasks, schedule):
    pair.check_record(folder, r, spec, tasks)
    verify(parents.digest(schedule) == spec["contract"]["exposure"], "B23 exposure seal")
    for row, scheduled in zip(r["history"], schedule[: r["completed"]], strict=True):
        check_concentration(row, scheduled, spec["contract"]["years"])


def verify_fit(root, folder):
    root, path = Path(root), Path(folder)
    r = read_json(path / "run.json")
    seed = r["contract"]["seed"]
    verify(
        path.resolve() == location(root, "fit", seed).resolve()
        and not (path / "failure.json").exists()
        and r["completed"] == 232
        and read_json(path / "complete.json") == dict(run=sha(path / "run.json"), updates=232),
        "B23 unsealed training",
    )
    spec, tasks, _, _, _, schedule = definition(root, seed)
    check_record(path, r, spec, tasks, schedule)
    return r


def load(root, seed):
    path = location(root, "fit", seed)
    r = verify_fit(root, path)
    ck = shared_assess.provenance(path, 232, r["roster"])
    p, norm, _ = parents.restore(path, r, 232)
    verify(ck["network"] == r["network"] and ck["weights"] == r["checkpoints"]["232"]["sha"], "B23 final network")
    return r, ck, p, norm


class Source(pair.Source):
    def __init__(self, args, control=False):
        self.start, self.c = perf_counter(), process_time()
        self.root, self.cpu = args.root, args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        parents.check_runtime(args, ids)
        self.spec, self.tasks, self.dataset, self.parent, self.extra, self.schedule = definition(
            args.root, args.seed, control
        )
        self.years = self.spec["contract"]["years"]
        verify(
            self.runtime == self.spec["expected_runtime"]
            and list(self.extra) == self.spec["contract"]["rotated_sites"]
            and list(self.dataset.rows) == list(self.years),
            "B23 original runtime and inputs",
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def info(self):
        return dict(**super().info(), peak_private_mib=self.proc.memory_info().peak_pagefile / 2**20)


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == location(args.root, "fit", args.seed).resolve(), "B23 training location")
    src = Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    p, norm, state, update = src.initial()
    p, state = pair.resume(args, src, p, norm, state)
    if args.resume is not None:
        check_record(args.resume, read_json(args.resume / "run.json"), src.spec, src.tasks, src.schedule)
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
                verify(all(ck["0"][k] == v for k, v in r["initial"].items()), "B23 first state")
        r.update(completed=step, **src.info())
        write(path / "run.json", r)
        print("enrich", args.seed, step, round(r["cpu_s"], 2), round(r["peak_mib"], 2), flush=True)

    start = len(r["history"])
    save(start)
    for i, (epoch, keys) in enumerate(src.tasks[start:], start + 1):
        tick, cpu = perf_counter(), process_time()
        try:
            data, g, _ = Exposure(src, keys[0][0], src.schedule[i - 1][2]).evaluate(p, norm)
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
            check_concentration(row, src.schedule[i - 1], src.years)
            r["history"].append(row)
            if pair.keep(i):
                save(i)
        except Exception as exc:
            write(
                path / "failure.json",
                dict(step=i, keys=keys, last_saved=r["completed"], reason=repr(exc), **src.info()),
            )
            raise
    spec, tasks, _, _, _, schedule = definition(args.root, args.seed)
    check_record(path, read_json(path / "run.json"), spec, tasks, schedule)
    r.update(**src.info())
    write(path / "run.json", r)
    write(path / "complete.json", dict(run=sha(path / "run.json"), updates=len(tasks)))
    print("complete", args.seed, r["cpu_s"], flush=True)


if __name__ == "__main__":
    run(options())
