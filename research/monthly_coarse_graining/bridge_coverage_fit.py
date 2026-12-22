"""B27b: isolate transport of a changed atmospheric forcing to other training sites.

The same M48 kernels, five-arm paired loss and optimization are used at both
lengths of the ordinary training roster. Only the matched six-year forcing
and physical labels on the pre-registered subset may change.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_combined_fit as expanded
from . import bridge_direction_control as oracle
from . import bridge_enrich_fit as high
from . import bridge_pair_fit as pair
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_COVERAGE_PROTOCOL.md")
PLAN_SHA = "d84b5f27b3b52179550076724b1f23a60ab709320a5080f6fb4f5b1a588d5170"
BASE = high.BASE.parent / "coverage"
MODES = ("high8", "high20", "blend20")
SOURCES = tuple(dict.fromkeys((*high.SOURCES, *expanded.SOURCES, "bridge_coverage_fit")))
SLOTS = high.SLOTS
MID = 1.1
TEACHER = "2201abccaaa49194fd32859cfee0684c59c505b3906c73a4132c8e81500097ac"
VERIFIED = "d62033be9091e63c677721d96cd5f7b97421600ef1e30f7b3fde975b598279f8"


def options():
    import psutil

    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--seed", type=int, choices=pair.SEEDS, required=True)
    cli.add_argument("--name", choices=MODES, required=True)
    cli.add_argument("--control", action="store_true")
    cli.add_argument("--resume", type=Path)
    args = cli.parse_args()
    os.environ.update(pair.replay.ENV)
    psutil.Process().cpu_affinity([args.cpu])
    return args


def location(root, name, seed, control=False):
    verify(name in MODES and seed in pair.SEEDS, "registered B27 fit")
    return Path(root) / BASE / ("control" if control else "fit") / name / str(seed)


def sites():
    verify(sha(PLAN) == PLAN_SHA, "B27 coverage plan changed")
    rows = tuple(PLAN.read_text(encoding="utf8").split("```text\n")[1].split("```")[0].split())
    verify(len(rows) == len(set(rows)) == 24, "B27 fixed supplemental roster")
    return rows


def schedule(name, years, tasks, original_fit, selected):
    """The parity is the original 38-site ordinal, not the new 24-site index."""
    idx = {s: i for i, s in enumerate(original_fit)}
    order = {s: j for j, s in enumerate(selected)}
    n_long = 8 if name == "high8" else 20
    verify(
        name in MODES
        and len(years) == 58
        and len(tasks) == 232
        and len(idx) == len(original_fit) == 38
        and set(idx) <= set(years)
        and len(order) == len(selected) == 24
        and set(order) <= set(idx)
        and [s for s in original_fit if s in order] == list(selected)
        and set(years.values()) == {6, 24}
        and sum(n == 24 for n in years.values()) == n_long
        and all(years[s] == 6 for s in selected),
        "B27 fixed 58-site and 24-site windows",
    )
    seen = {s: [] for s in years}
    result = []
    for epoch, keys in tasks:
        site = keys[0][0]
        verify(
            site in seen and keys == [(site, a) for a in SLOTS] and epoch == len(seen[site]) + 1, "B27 order or arms"
        )
        events = seen[site]
        factor = 1.0
        if site in order and (idx[site] + epoch - 1) % 2 == 0:
            count = sum(f != 1 for f in events)
            factor = MID if name == "blend20" and count == order[site] % 2 else high.HIGH
        events.append(factor)
        result.append((epoch, site, factor))
    for site, events in seen.items():
        expected = [1.0, 1.0, MID if name == "blend20" else high.HIGH, high.HIGH] if site in order else [1.0] * 4
        verify(sorted(events) == expected, "B27 per-site exposure")
    verify(sum(years[s] * len(SLOTS) for _, s, _ in result) == (9840 if n_long == 8 else 14160), "B27 arm-years")
    return result


def verify_exposure(row, scheduled, years):
    if scheduled[2] != MID:
        return high.check_concentration(row, scheduled, years)
    epoch, s, factor = scheduled
    x = row["co2"]
    actual, original = (np.asarray(x[k]) for k in ("actual", "original"))
    verify(
        row["epoch"] == epoch
        and row["examples"][0]["key"][0] == s
        and years[s] == 6
        and row["factor"] == x["factor"] == factor
        and x["physical"] == x["network"]
        and x["other_operands_equal"] is True
        and actual.shape == original.shape == (6,)
        and np.isfinite(actual).all()
        and (actual > 0).all(),
        "B27 intermediate exposure",
    )
    np.testing.assert_array_equal(actual, original * factor)
    for a, k in ((actual, "physical"), (original, "original_air")):
        verify(x[k] == high.teacher.array_receipt(np.repeat(a, 365 * 48).reshape(-1, 48)), "B27 concentration trace")


def middle_sample(root, row, case, arm):
    from . import bridge_coverage_reference as reference

    verify(
        row["status"] == "admitted"
        and row["zero_control"] is True
        and arm in SLOTS
        and set(row["arms"]["1.1"]) == set(SLOTS),
        "B27 five-arm intermediate label",
    )
    params, fields = reference.read(root, row, case, MID, arm)
    np.testing.assert_array_equal(params, case.params * np.asarray(high.shared_data.ARMS[arm]))
    days = high.teacher.changed_days(case.days, MID)
    np.testing.assert_array_equal(fields["clock"], days.end_clock)
    verify(
        fields["obs"].shape == (2190, 6)
        and np.all(fields["carbon.valid"])
        and np.max(abs(fields["carbon.balance"])) < 1e-8,
        "B27 intermediate carbon",
    )
    sample = high.shared_data.fit.sample(case.site, case.state, days, fields)
    np.testing.assert_array_equal(sample.weather[..., -1], days.air.ccanopy)
    target = high.shared_data.joint.Target(fields["obs"], sample.target, sample.moisture, sample.roots)
    return case.site, case.state, params, days, target


class MiddleExposure(high.Exposure):
    def __init__(self, source, site):
        verify(site in source.middle and source.years[site] == 6, "B27 unregistered intermediate station")
        super().__init__(source, site, 1.0)
        self.factor = MID

    def get(self, site, arm):
        verify(site == self.site and arm in SLOTS, "B27 same station and concentration")
        case = self.source.dataset.case(site, 6)
        item = middle_sample(self.source.root, self.source.middle[site], case, arm)
        np.testing.assert_array_equal(item[3].air.ccanopy, np.asarray(case.days.air.ccanopy) * MID)
        if not self.seen:
            self.co2 = high.teacher.exposure(case.days, item[3], MID, dict(co2=high.teacher.annual_co2(case.days)))
        self.seen.append(arm)
        return item


def batch(source, site, factor):
    return MiddleExposure(source, site) if factor == MID else high.Exposure(source, site, factor)


def definition(root, seed, name, control=False):
    root = Path(root)
    subset = sites()
    verify(name in MODES and seed in pair.SEEDS, "B27 registered contrast")
    short, tasks, data, parent, extra, _ = high.definition(root, seed)
    prior = short["contract"]
    verify(
        prior["rotated_sites"] == list(extra)
        and prior["teacher"] == TEACHER
        and prior["verification"] == VERIFIED
        and len(extra) == 38,
        "B27 ordinary six-year and 1.20 reference",
    )
    spec = short
    if name != "high8":
        spec, order, inputs, parent = expanded.definition(root, seed, "joint20")
        verify(order == tasks and spec["expected_runtime"] == short["expected_runtime"], "B27 8/20 matched order")
        data = pair.old.scale_base_fit.Subset(spec, inputs, spec["expected_runtime"])
    base = spec["contract"]
    verify(
        base["objective"] == "joint"
        and base["coefficients"] == [1, 1]
        and base["normalization_years"] == 6
        and base["schedule"] == pair.parents.digest(tasks)
        and base["control_report"]
        and spec["parameters"] == 34512
        and spec["starting"]["step"] == 1450,
        "B27 verified parent controls",
    )
    planned = schedule(name, base["years"], tasks, list(extra), subset)
    middle, proof = {}, None
    files = SOURCES
    if name == "blend20":
        from . import bridge_coverage_reference as reference

        middle, proof = reference.sealed(root, spec["expected_runtime"], data)
        verify(
            proof["all_admitted"] is True
            and tuple(reference.SITES) == subset
            and set(middle) == set(subset)
            and reference.PLAN_SHA == PLAN_SHA
            and all(
                r["status"] == "admitted" and r["zero_control"] is True and set(r["arms"]["1.1"]) == set(SLOTS)
                for r in middle.values()
            ),
            "B27 fully verified 1.10 labels",
        )
        files = (*files, "bridge_coverage_reference")
    fields = dict(phase=name, rotation=name, control=control, source=scripts(files))
    contract = dict(base, **fields)
    contract.update(
        protocol=PLAN_SHA,
        prior_protocol=base["protocol"],
        prior_control=base["control_report"],
        b23_control=prior["control_report"],
        selection=prior["selection"],
        teacher=TEACHER,
        verification=VERIFIED,
        intermediate=proof,
        rotated_sites=list(subset),
        exposure=pair.parents.digest(planned),
        control_report=None,
    )
    result = dict(spec, **fields, contract=contract)
    if not control:
        contract["control_report"] = control_digest(root, result)
    return result, tasks, data, parent, {s: extra[s] for s in subset}, middle, planned


def check_record(path, r, spec, tasks, planned):
    pair.check_record(path, r, spec, tasks)
    verify(pair.parents.digest(planned) == r["contract"]["exposure"], "B27 changed exposure")
    for row, slot in zip(r["history"], planned[: r["completed"]], strict=True):
        verify_exposure(row, slot, r["contract"]["years"])


def verify_fit(root, path):
    folder = Path(path)
    name, seed = folder.parent.name, int(folder.name)
    verify(folder.resolve() == location(root, name, seed).resolve(), "B27 fit folder")
    receipt = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", receipt["run"])
    verify(
        not (folder / "failure.json").exists()
        and receipt == dict(run=receipt["run"], updates=232)
        and r["completed"] == 232,
        "B27 final M48 checkpoint",
    )
    spec, tasks, _, _, _, _, planned = definition(root, seed, name)
    check_record(folder, r, spec, tasks, planned)
    return r


class Source(pair.Source):
    def __init__(self, args):
        self.start, self.c = perf_counter(), process_time()
        self.root, self.name, self.cpu = args.root, args.name, args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        pair.parents.check_runtime(args, ids)
        self.spec, self.tasks, self.dataset, self.parent, self.extra, self.middle, self.schedule = definition(
            args.root, args.seed, args.name, args.control
        )
        self.years = self.spec["contract"]["years"]
        verify(
            self.runtime == self.spec["expected_runtime"]
            and list(self.dataset.rows) == list(self.years)
            and set(self.dataset.extended) == {s for s, y in self.years.items() if y == 24},
            "B27 actual catalog and runtime",
        )
        self.pre = False
        self.kernels = {}
        self.record = dict(**ids, **self.spec, runtime=self.runtime, checkpoints={}, history=[], builds={})

    def info(self):
        return dict(**super().info(), peak_private_mib=self.proc.memory_info().peak_pagefile / 2**20)


def checks(spec):
    """The original B10, B23 and B25 controls are also required in definition()."""
    c = spec["contract"]
    site = c["rotated_sites"][0]
    test = dict(short=(site, 1.0), high=(site, high.HIGH))
    if spec["phase"] == "high8":
        test["original"] = (next(s for s, n in c["years"].items() if n == 24), 1.0)
    else:
        for k in ("original", "added"):
            test[k] = (spec["sources_checked"]["samples"][k], 1.0)
    if spec["phase"] == "blend20":
        test["middle"] = (site, MID)
    return test


def validate(rows, spec):
    expected = checks(spec)
    verify(set(rows) == set(expected), "B27 real control grid")
    years = spec["contract"]["years"]
    for k, (site, factor) in expected.items():
        r = rows[k]
        verify(
            r["site"] == site
            and r["factor"] == factor
            and r["years"] == years[site]
            and r["keys"] == [[site, a] for a in SLOTS]
            and r["type"] == ("ordinary" if factor == 1 else "repeat")
            and r["discrete_equal"] is True
            and set(r["errors"]) == set(oracle.FIELDS)
            and r["max_abs"] == max(r["errors"].values())
            and all(0 <= v <= 1e-8 for v in r["errors"].values())
            and r["errors"]["counts"] == 0
            and 0 <= r["base_repeat"] <= 1e-8
            and all(np.isfinite(r[x]) and r[x] > 0 for x in ("norm", "update", "cotangent_norm")),
            "B27 real five-arm objective, gradients or update",
        )
        verify_exposure(dict(r, epoch=1, examples=[dict(key=x) for x in r["keys"]]), (1, site, factor), years)


def control_digest(root, spec):
    c = spec["contract"]
    path = location(root, spec["phase"], c["seed"], True)
    digest = sha(path / "run.json")
    r = read_json(path / "run.json", digest)
    expected = dict(spec, control=True, contract=dict(c, control=True, control_report=None))
    verify(
        read_json(path / "complete.json") == dict(run=digest)
        and not (path / "failure.json").exists()
        and all(r[k] == v for k, v in expected.items())
        and r["runtime"] == spec["expected_runtime"]
        and r["physics"] == pair.replay.PHYSICS
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and set(r["builds"]) == {"6", "24"}
        and set(r["checkpoints"]) == {"0"}
        and all(r["checkpoints"]["0"][k] == v for k, v in spec["initial"].items()),
        "B27 authenticated initial state and runtime",
    )
    validate(r["checks"], spec)
    pair.old.batch.check_files(path, r)
    return digest


def control(src, path, p, norm, state, update):
    r = src.record
    r["checks"] = {}
    for key, (site, factor) in checks(src.spec).items():
        if factor == 1:
            reference, first = measured(src.station, p, norm, site, "joint")
        else:
            reference, first = measured(batch(src, site, factor).evaluate, p, norm)
        trial, second = measured(batch(src, site, factor).evaluate, p, norm)
        detail = oracle.compare(reference, trial, p, state, update)
        arms = [(site, a) for a in SLOTS]
        row = dict(trial[0], step=1, epoch=1, cpu_s=0.0, wall_s=0.0, norm=detail["norm"], update=detail["update"])
        pair.check_row(row, 1, (1, arms), r["contract"])
        r["checks"][key] = dict(
            **detail,
            site=site,
            years=src.years[site],
            factor=factor,
            keys=[list(x) for x in arms],
            type="ordinary" if factor == 1 else "repeat",
            co2=row["co2"],
            reference=first,
            execution=second,
        )
        r.update(**src.info())
        write(path / "run.json", r)
        print(key, site, factor, detail["max_abs"], src.info(), flush=True)
    validate(r["checks"], src.spec)
    verify(sha(PLAN) == PLAN_SHA and scripts(tuple(r["source"])) == r["source"], "B27 control source")
    write(path / "complete.json", dict(run=sha(path / "run.json")))
    print("controlled", control_digest(src.root, src.spec), flush=True)


def run(args):
    import jax

    path = args.output
    verify(
        path.resolve() == location(args.root, args.name, args.seed, args.control).resolve()
        and not path.exists()
        and not (args.control and args.resume is not None),
        "B27 fresh output",
    )
    src = Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    step = 0
    try:
        p, norm, state, update = src.initial()
        p, state = pair.resume(args, src, p, norm, state)
        if args.resume is not None:
            check_record(args.resume, read_json(args.resume / "run.json"), src.spec, src.tasks, src.schedule)
        r["setup_cpu_s"] = process_time() - src.c
        src.prepare(p, norm)
        start = len(r["history"])
        expanded.save(src, path, start, p, norm, state)
        if args.control:
            return control(src, path, p, norm, state, update)
        for step, slot in enumerate(src.schedule[start:], start + 1):
            wall, cpu = perf_counter(), process_time()
            epoch, site, factor = slot
            record, g, _ = batch(src, site, factor).evaluate(p, norm)
            p, state, gn, dn = jax.block_until_ready(update(p, state, g))
            pair.finite((p, state, gn, dn))
            row = dict(
                **record,
                step=step,
                epoch=epoch,
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - wall,
            )
            pair.check_row(row, step, src.tasks[step - 1], r["contract"])
            verify_exposure(row, slot, src.years)
            r["history"].append(row)
            if pair.keep(step):
                expanded.save(src, path, step, p, norm, state)
        spec, tasks, _, _, _, _, planned = definition(args.root, args.seed, args.name)
        check_record(path, read_json(path / "run.json"), spec, tasks, planned)
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json"), updates=step))
        print("complete", args.name, args.seed, step, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(step=step, last_saved=r.get("completed"), reason=repr(exc), **src.info()))
        raise


if __name__ == "__main__":
    run(options())
