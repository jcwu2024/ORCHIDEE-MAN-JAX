"""Matched-parameter training in two separate cohorts, never mixing development with panel."""

import argparse
import json
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_joint as joint
from . import paired_response as response
from . import panel_directions as directions
from . import shared_data as data
from . import shared_fit as trainer
from .compact_run import interval
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = trainer.SOURCES + ("shared_assess", "shared_score", "panel_directions", "paired_response", "paired_fit")
DEV_WEIGHT = "1b4cf6946ceec5f24ac57d40b4173554e19ac1c302a46e9bdbcaab43dc7f4cb5"


def dev_roster(compact):
    rows = []
    for site in directions.DEVELOPMENT:
        case = sha((compact / "cases" / site / "case.json").read_bytes())
        raw = (compact / "daily" / "long" / site / "run.json").read_bytes()
        r = json.loads(raw)
        verify(r["origin"]["case"] == case and r["days"] == 2190, "development case")
        rows.append(dict(site=site, case=case, report=sha(raw), arms={k: r["arms"][k]["sha"] for k in fit.FIT_ARMS}))
    return dict(group="development", rows=rows)


class Development:
    """Same 109/359 restarts and physical training trajectories as the matched controls."""

    def __init__(self, compact, ident, physics):
        self.compact = compact
        self.roster = dev_roster(compact)
        self.rows = {r["site"]: r for r in self.roster["rows"]}
        self.cases = {}
        self.examples = {}
        for site in self.rows:
            values, origin, _ = package.load(compact / "cases" / site, ident, physics)
            static, state, params, days, _, _ = values
            verify(origin["case"] == self.rows[site]["case"], "development provenance")
            self.cases[site] = data.Case(static, state, params, interval(days, int(state.clock), 0, 2190), origin)

    def case(self, site):
        return self.cases[site]

    def coupled(self, site, arm):
        verify(arm in fit.FIT_ARMS, "development arms")
        c = self.case(site)
        key = site, arm
        if key not in self.examples:
            z, proof = fit.labels(self.compact / "daily" / "long" / site, c.origin, arm, c.days)
            verify(proof["daily"] == self.rows[site]["arms"][arm], "arm provenance")
            par = c.params * np.asarray(ARMS[arm])
            np.testing.assert_array_equal(par, proof["parameters"])
            s = fit.sample(c.site, c.state, c.days, z)
            self.examples[key] = par, joint.Target(z["obs"], s.target, s.moisture, s.roots)
        par, y = self.examples[key]
        return c.site, c.state, par, c.days, y


def direction_records(folder, ds):
    """Additional arms are restricted to their actual parent cohort and the frozen prefix."""
    if folder is None:
        return {}
    raw = (folder / "design.json").read_bytes()
    plan = json.loads(raw)
    verify(
        plan["panel_selection"] == data.SELECTION and plan["arms"] == {k: list(v) for k, v in directions.ARMS.items()},
        "direction plan",
    )
    dev = ds.roster["group"] == "development"
    allowed = plan["development"] if dev else plan["train"]
    result = {}
    for site in ds.rows:
        if site not in allowed:
            continue
        path = folder / site
        receipt = json.loads((path / "receipt.json").read_bytes())
        verify(
            receipt["design"] == sha(raw)
            and receipt["site"] == site
            and receipt["role"] == ds.roster["group"]
            and receipt["status"] == "admitted",
            "training direction",
        )
        report = (path / "run.json").read_bytes()
        source = json.loads(report)
        verify(
            sha(report) == receipt["run_sha256"]
            and source["directions"]["base"]["daily"] == ds.rows[site]["arms"]["base"]
            and source["directions"]["base"]["report"] == ds.rows[site]["report"],
            "upstream base",
        )
        verify(set(receipt["arms"]) == set(directions.ARMS), "incomplete intervention set")
        result[site] = dict(report=sha(report), design=sha(raw), arms=receipt["arms"])
    verify(bool(result), "empty extra directions")
    return result


def extra(folder, meta, case, site, arm):
    verify(arm != "base" and arm in directions.ARMS, "supplementary arm")
    changed, params, _ = directions.intervene(case.site, case.params, arm)
    source = folder / site
    z, receipt = fit.labels(source, case.origin, arm, case.days)
    verify(receipt["report"] == meta["report"] and receipt["daily"] == meta["arms"][arm], "direction receipt")
    np.testing.assert_array_equal(params, receipt["parameters"])
    np.testing.assert_array_equal(changed.arjv, json.loads((source / "run.json").read_bytes())["arms"][arm]["arjv"])
    s = fit.sample(changed, case.state, case.days, z)
    return params, changed.arjv, joint.Target(z["obs"], s.target, s.moisture, s.roots)


def pair(ds, folder, meta, site, name):
    import jax

    c = ds.case(site)

    def one(k):
        if k in fit.FIT_ARMS:
            _, _, params, _, target = ds.coupled(site, k)
            return params, c.site.arjv, target
        return extra(folder, meta[site], c, site, k)

    a, b = one("base"), one(name)
    return c.site, c.state, c.days, jax.tree.map(lambda x, y: np.stack([x, y]), a, b)


def paired_steps(rows, extra_sites, epochs, seed, batch):
    """Balance sites and primary contrast arms. Rotate one additional intervention per enrolled site per epoch."""
    rng = np.random.default_rng(seed)
    additions = [a for a in directions.ARMS if a != "base"]
    cycles = {}
    for epoch in range(1, epochs + 1):
        pairs = [(s, a) for s in rows for a in fit.FIT_ARMS if a != "base"]
        for site in extra_sites:
            if not cycles.get(site):
                cycles[site] = rng.permutation(additions).tolist()
            pairs.append((site, cycles[site].pop()))
        rng.shuffle(pairs)
        for begin in range(0, len(pairs), batch):
            yield epoch, pairs[begin : begin + batch]


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(
        args.fit
        and args.years == 6
        and args.epochs > 0
        and args.batch >= 1
        and 0 < args.rate < 0.05
        and args.save_every > 0
        and args.weight >= 0
        and args.emphasis > 0,
        "paired settings",
    )
    p, norm, start = fit.load_fit(args.fit, args.step)
    record = dict(
        **identity(args),
        runtime=ident,
        network=start["network"],
        source=scripts(SOURCES),
        days=2190,
        starting=start,
        epochs=args.epochs,
        batch=args.batch,
        rate=args.rate,
        emphasis=args.emphasis,
        kind="paired",
        components=joint.TERMS + response.RESPONSE,
        summary=response.STATS,
    )
    if args.development:
        verify(args.prefix is None and start["weights"] == DEV_WEIGHT, "development initialization")
        ds = Development(args.panel.parent, ident, record["physics"])
    else:
        from .shared_assess import provenance

        ds = data.Training(args.panel, ident, record["physics"], 6, args.prefix, args.case_cache, args.example_cache)
        verify(start == provenance(args.fit, args.step, ds.roster), "panel initialization")
        parent = json.loads((args.fit / "run.json").read_bytes())
        verify(parent["kind"] in ("conditional", "joint") and parent["days"] == 2190, "panel starting point")
    extra_sites = direction_records(args.directions, ds)
    record.update(roster=ds.roster, experiment=dict(response_weight=args.weight, extra=extra_sites))

    def get(site, arm):
        return pair(ds, args.directions, extra_sites, site, arm)

    def objective(p, norm, *a):
        return response.objective(p, norm, *a, args.weight, args.emphasis)

    def recheck():
        verify(extra_sites == direction_records(args.directions, ds), "directions changed")
        return dev_roster(args.panel.parent) if args.development else data.roster(args.panel, "train", args.prefix)

    tasks = list(paired_steps(ds.rows, extra_sites, args.epochs, args.seed, args.batch))
    trainer.train(args, proc, record, ds, (p, norm), get, objective, tasks, (t, c), sources=SOURCES, recheck=recheck)


if __name__ == "__main__":
    from pathlib import Path

    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--directions", type=Path)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args())
