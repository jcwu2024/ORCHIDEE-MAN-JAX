"""Development-only comparison of continuous six- and 24-year gradients.

The daily model, objective, starting weights and case/arm order are shared.
Cutting a carry derivative does not replace the carry or reset the clock.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_joint as joint
from . import long_labels, long_panel, long_shared
from . import shared_assess as assess
from . import shared_data as data
from . import shared_fit as trainer
from .compact_run import interval
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = trainer.SOURCES + ("shared_assess", "long_panel", "long_labels", "long_shared", "long_fit")
YEARS = {"span6": 6, "cut24": 24, "span24": 24}
BLOCK = 6 * 365


def trajectory(p, norm, site, column, params, days, *, cut, block=BLOCK):
    """Checkpoint one contiguous block, and rematerialize the original daily step."""
    import jax

    from . import daily_reduced as model

    n = len(days.end_clock)
    if not n or block < 1 or n % block:
        raise ValueError("incomplete time block")
    chunks = jax.tree.map(lambda a: a.reshape((n // block, block, *a.shape[1:])), days)

    def advance(state, part):
        enc = model.encode(p, norm, part)
        end, (daily, pred, _) = model.scan(site, state, params, enc, p, norm, trace=True, remat=True)
        # No stop on the initial state, parameters, encoder or per-block outputs.
        carry = jax.tree.map(jax.lax.stop_gradient, end) if cut else end
        return carry, (daily.obs, daily.carbon.balance, pred)

    initial = model.begin(p, column)
    end, records = jax.lax.scan(jax.checkpoint(advance), initial, chunks)
    return end, jax.tree.map(lambda a: a.reshape((n, *a.shape[2:])), records)


def objective(p, norm, site, state, params, days, target, *, emphasis, cut):
    import jax.numpy as jnp

    _, (obs, balance, pred) = trajectory(p, norm, site, state, params, days, cut=cut)
    main = joint.carbon_terms(obs, target.obs)
    aux = fit.loss_terms(pred, target.end, norm, target.moisture, target.roots)
    null = obs[:, 0] == 0.0
    ref = target.obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            obs[:, 0].sum(),
            obs[:, 1].sum(),
            obs[-1, 2],
            obs[-1, 3],
            null.sum(),
            (null & ~ref).sum(),
            (~null & ref).sum(),
            jnp.max(jnp.abs(balance)),
        )
    )
    return main.mean() + emphasis * aux.mean(), (jnp.concatenate((main, aux)), stats)


def admitted(physical, folder, roster, *, rehash=True):
    """Verify the full denominator and receipts including the excluded physical site."""
    raw = (folder / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    sites = manifest["sites"]
    verify(
        manifest["physics"] == long_panel.PHYSICS
        and manifest["physical_manifest"] == long_panel.file_sha(physical / "manifest.json")
        and manifest["method"] == long_panel.file_sha(long_labels.__file__)
        and manifest["years"] == 24
        and manifest["days"] == long_labels.DAYS
        and set(sites) == set(long_panel.SITES)
        and manifest["status_counts"] == {"ok": 15, "physical_failed": 5}
        and long_labels.ARMS == fit.FIT_ARMS,
        "incomplete 24-year labels",
    )
    verify(roster["group"] == "train" and roster["prefix"] is None, "full training roster required")
    original = {r["site"]: r for r in roster["rows"] if r["status"] == "admitted"}
    rows = {}
    for code in long_panel.SITES:
        item = sites[code]
        duration, receipt = long_shared.fixed_physics(physical, code)
        verify(item["physical"] == receipt and code in original, "physical admission changed")
        if code not in long_labels.SITES:
            verify(duration is None and item["status"] == "physical_failed", "excluded site changed")
            continue
        case = physical / "cases" / code
        labels = folder / "labels" / code
        verify(
            duration == 48 and item["status"] == "ok" and set(item["arms"]) == set(fit.FIT_ARMS),
            "missing long training site or arm",
        )
        raw_report = (labels / "run.json").read_bytes()
        report = json.loads(raw_report)
        verify(
            report["origin"]["case"] == item["case"] == long_panel.file_sha(case / "case.json")
            and report["old_labels"] == original[code]["report"]
            and item["run"] == sha(raw_report)
            and report["method"] == manifest["method"]
            and report["days"] == long_labels.DAYS
            and report["arms"]["base"]["base_control"]["pass_all"],
            "training lineage",
        )
        arms = {}
        for arm in fit.FIT_ARMS:
            a = report["arms"][arm]
            verify(
                a["prefix"]["pass_all"]
                and a["prefix"]["source"]["daily"] == original[code]["arms"][arm]
                and a["readback"]["all_exact"]
                and a["sha"] == item["arms"][arm]["sha"]
                and item["arms"][arm]["status"] == "ok",
                "label admission",
            )
            if rehash:
                verify(long_panel.file_sha(labels / (arm + ".npz")) == a["sha"], "long label changed")
            arms[arm] = a["sha"]
        rows[code] = dict(site=code, case=item["case"], report=item["run"], arms=arms)
    verify(tuple(rows) == long_labels.SITES, "long training order")
    return dict(manifest=sha(raw), planned=list(long_panel.SITES), rows=rows)


def case_input(physical, row, ident, count):
    """Copy the chosen interval, releasing the unused portion of the forcing."""
    import jax

    verify(row["site"] in long_labels.SITES and count in (BLOCK, long_labels.DAYS), "time comparison subset")
    package_path = physical / "cases" / row["site"]
    (site, state, params, days, _, _), origin, met = package.load(package_path, ident, long_panel.PHYSICS)
    verify(origin["case"] == row["case"] and int(state.clock) == long_panel.CLOCK, "training case")
    verify([a["year"] for a in met["years"]] == list(range(1963, 2011)), "long forcing years")
    part = interval(days, int(state.clock), 0, count)
    part = jax.tree.map(lambda v: np.array(v, copy=True), part)
    return data.Case(site, state, params, part, origin)


def example(folder, row, case, arm):
    verify(arm in fit.FIT_ARMS, "not a long training arm")
    params, z = data.reference(folder, row, case, arm)
    s = fit.sample(case.site, case.state, case.days, z)
    return case.site, case.state, params, case.days, joint.Target(z["obs"], s.target, s.moisture, s.roots)


class Dataset:
    def __init__(self, args, ident, roster):
        self.args, self.ident, self.roster = args, ident, roster
        self.admission = admitted(args.physical, args.labels, roster)
        self.rows = self.admission["rows"]
        self.cases = {}

    def get(self, code, arm):
        verify(code in self.rows and arm in fit.FIT_ARMS, "outside long training roster")
        row = self.rows[code]
        if code not in self.cases:
            self.cases[code] = case_input(self.args.physical, row, self.ident, YEARS[self.args.mode] * 365)
        return example(self.args.labels, row, self.cases[code], arm)

    def recheck(self):
        current = data.roster(self.args.panel, "train")
        verify(admitted(self.args.physical, self.args.labels, current) == self.admission, "long admission changed")
        return current


def start(folder, roster, config):
    initial = json.loads((folder / "run.json").read_bytes())
    verify(
        initial["kind"] == "joint"
        and initial["source"] == scripts(trainer.SOURCES)
        and initial["network"] == config
        and initial["days"] == BLOCK
        and initial["completed"] == 730
        and initial["physics"] == long_panel.PHYSICS,
        "joint starting point",
    )
    expected = assess.provenance(folder, None, roster)
    p, norm, receipt = fit.load_fit(folder)
    verify(receipt == expected, "joint starting weights")
    return p, norm, receipt


def run(args):
    verify(
        args.fit is not None and args.step is None and args.prefix is None and args.years == 6,
        "requires the original full six-year fit",
    )
    proc, record, original, begin = trainer.setup(args)
    verify(record["physics"] == long_panel.PHYSICS, "physical implementation")
    p, norm, receipt = start(args.fit, original.roster, record["network"])
    ds = Dataset(args, record["runtime"], original.roster)
    cut = args.mode == "cut24"
    record.update(
        kind="time_comparison",
        source=scripts(SOURCES),
        starting=receipt,
        days=YEARS[args.mode] * 365,
        arms=list(fit.FIT_ARMS),
        components=joint.TERMS,
        summary=joint.SUMMARY,
        experiment=dict(mode=args.mode, cut=cut, block=BLOCK, training=ds.admission),
    )
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    fn = partial(objective, emphasis=args.emphasis, cut=cut)
    trainer.train(args, proc, record, ds, (p, norm), ds.get, fn, tasks, begin, sources=SOURCES, recheck=ds.recheck)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--mode", required=True, choices=tuple(YEARS))
    for name in ("physical", "labels"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
