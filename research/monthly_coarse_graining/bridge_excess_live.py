"""B7b autonomous signed forecasts from the coupled humidity head. No physical labels enter forecast."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(43, 71), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import architecture_model, daily_boundary, signed_rooted
from . import bridge_excess as head
from . import bridge_excess_cache as cache
from . import bridge_excess_fit as fit
from . import bridge_floor as floor
from . import bridge_read as read
from . import bridge_trace as trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(fit.SOURCES + ("bridge_excess_live", "architecture_model")))
RECEIPTS = {
    43: "25113b767e19f1564002e3cc6787740a14f25e6219c383ab581d6a1953db9352",
    71: "f7d7e483ef9dac68020ec2d881e832e8c08879fcea4bec994d47011dd1e29818",
}


def switch_end(parameters, weather, canopy, initial_h, raw, norm, qair, enabled):
    """The input h is lagged *within* the day, with only its first value coming from the carry."""
    entering_h = jnp.concatenate((initial_h[None], raw.humrel[:-1]))
    candidate = head.emit(parameters, weather, canopy, entering_h, raw, norm, qair)
    return raw._replace(qsurf=jnp.where(enabled, candidate.qsurf, raw.qsurf))


def forecast(site, column, params, days, p, norm, parameters, enabled=True):
    """Keep the signed daily advance except for the last decoder output for qsurf."""
    model = signed_rooted.model
    encoded = model.encode(p, norm, days)
    weather = daily_boundary.atmosphere(days)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, inputs):
        day, w = inputs
        state = signed_rooted.daily_reduced.opening(site, old, day)
        roots = jnp.where(day.new_year, site.initial_roots, state.roots)
        plant = daily_boundary.dawn(site, state.plant, state.inundation, day.new_year)
        memory, pred = model.decoder.decode(p, norm, state.memory, roots, state.humrel, plant, day.code, day.air.qair)
        y = switch_end(parameters, w, plant, state.humrel, pred.end, norm, day.air.qair, enabled)
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(pred.end.qsurf))
            & jnp.all(pred.end.qsurf >= 0.0)
            & jnp.all(jnp.isfinite(y.qsurf))
            & jnp.all(y.qsurf >= 0.0)
            & jnp.all(jnp.logical_not(enabled) | (y.qsurf >= day.air.qair))
            & jnp.all(jnp.isfinite(y.humrel))
            & jnp.all(jnp.isfinite(pred.logit))
            & jnp.all(pred.roots >= 0)
            & (jnp.abs(pred.roots.sum() - 1.0) < 1e-10)
            & jnp.all((roots != 0.0) | (pred.roots == 0.0)),
            "invalid predicted profile, humidity or root support at {clock}",
            clock=day.end_clock,
        )
        fields = daily_boundary.inlet(y, state.humrel, state.qsurf)
        live, daily, canopy = architecture_model.signed_living(site, state, params, day, fields)
        new = model.State(live, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
        return new, (daily, y, pred.roots, canopy.gpp, canopy.assimilate)

    final, outputs = jax.lax.scan(jax.checkpoint(step), model.begin(p, column), (encoded, weather))
    return (final, *outputs)


class Compiler(trace.signed_audit.Compiler):
    def __init__(self, record, parameters):
        super().__init__(record)
        self.parameters = parameters
        self.enabled = False

    def run(self, name, fn, *values):
        if name == "trace":
            verify(fn is trace.trace, "unexpected trace path")
            return super().run("live", forecast, *values, self.parameters, np.asarray(self.enabled, dtype=bool))
        return super().run(name, fn, *values)


def candidate(root, seed, ck, sites):
    base = root / cache.BASE
    proof = {}
    for s in head.SEEDS:
        path = base / "fit" / str(s)
        r, digest = fit.sealed(path, s)
        inputs, origin = cache.sealed(base / "cache" / str(s), s)
        g = r["gate"]
        verify(
            digest == RECEIPTS[s]
            and r["cache"] == origin
            and r["checkpoint"] == inputs["checkpoint"]
            and r["sites"] == inputs["sites"] == sorted(sites)
            and g["pass"]
            and g["complete"]
            and g["level_rows"] == 290
            and g["response_rows"] == 232
            and g["coupled_level_mae"] < g["old_level_mae"]
            and g["coupled_response_mae"] < g["old_response_mae"],
            "B7a gate",
        )
        proof[str(s)] = dict(report=digest, gate=g)
        if s == seed:
            verify(ck == r["checkpoint"], "different backbone")
            saved = r["fits"]["coupled"]["final"]
            verify(saved["file"] == "coupled.npz", "not the coupled predictor")
            params = fit.restore(path, saved)
    return params, dict(parent=proof, file=saved)


def evaluate_site(site, data, origin, record, compiler, p, norm, path):
    case, folder, row, ticket = floor.b3_site(data, site, origin, record)
    path.mkdir(exist_ok=False)
    arms, base, carbon, old, new = {}, {}, {}, {}, {}
    for arm in cache.ARMS:
        params = case.params * np.array(trace.shared_data.ARMS[arm])
        try:
            pred, terminal, audit = trace.autonomous(compiler, case, params, p, norm, False)
        except checkify.JaxRuntimeError as exc:
            arms[arm] = dict(status="failed", reason=str(exc))
            continue
        actual, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(actual, params)
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < 1e-8, "teacher carbon")
        baseline = ticket["arms"][arm]
        verify(baseline["status"] == "ok", "original attempt")
        np.testing.assert_array_equal(baseline["params"], params)
        original = read.load_forecast(origin / site / f"{arm}.npz", baseline, case)
        proof = floor.floor_check(pred["qsurf"], terminal["column.qsurf"], case.days.air.qair, case.state.fast.qsurf)
        verify(proof["negative"] == 0 and proof["max_deficit"] == 0, "humidity lower bound")
        digest = trace.archive(path / f"{arm}.npz", pred, terminal, z, arm, base)
        arms[arm] = dict(status="ok", sha=digest, parent=baseline["sha"], lower=proof, params=params.tolist(), **audit)
        carbon[arm], old[arm], new[arm] = z["obs"], original["obs"], pred["obs"]
    scores = {}
    if len(new) == len(cache.ARMS):
        scores = {k: floor.b.error_channels(carbon, x)["metrics"] for k, x in (("old", old), ("coupled", new))}
    write(
        path / "site.json",
        dict(site=site, case=row["case"], reference=row["arms"], report=row["report"], arms=arms, scores=scores),
    )
    return sha(path / "site.json")


def sealed(folder, seed):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        r["seed"] == seed
        and r["protocol"] == sha(head.PLAN) == head.PROTOCOL
        and r["physics"] == trace.replay.PHYSICS
        and r["source"] == scripts(SOURCES)
        and r["sites"] == list(r["receipts"])
        and len(r["sites"]) == seal["sites"] == 58
        and r["mode"] == "coupled"
        and r["checkpoint"]["report"] == trace.REPORTS["extended", seed]
        and not (folder / "failure.json").exists(),
        "unsealed B7b",
    )
    return r, seal["run"]


def run(args):
    start, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(all(os.getenv(k) == v for k, v in trace.replay.ENV.items()), "runtime flags")
    data = trace.inputs(args.root, ident)
    p, norm, ck = trace.weights(args.root, ident, data, "extended", args.seed)
    origin = args.root / cache.fit.BASE / "trace/extended" / str(args.seed)
    record, proof = read.trace_receipt(origin, ident, data, "extended", args.seed, False)
    verify(record["checkpoint"] == ck, "B3 origin")
    params, head_proof = candidate(args.root, args.seed, ck, data.rows)
    r = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=head.PROTOCOL,
        seed=args.seed,
        mode="coupled",
        checkpoint=ck,
        trace=proof,
        head=head_proof,
        selection=data.evidence,
        sites=record["sites"],
        control={},
        receipts={},
        builds={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = Compiler(r["builds"], params)
    try:
        floor.zero_control(args, data, origin, record, compiler, p, norm, r, proc)
        compiler.enabled = True
        for i, s in enumerate(r["sites"], 1):
            r["receipts"][s] = evaluate_site(s, data, origin, record, compiler, p, norm, args.output / s)
            r.update(
                cpu_s=process_time() - start, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
            )
            verify(r["peak_mib"] < 2048 and proc.cpu_affinity() == [args.cpu], "resource bound")
            write(args.output / "run.json", r)
            if i % 5 == 0 or i == len(r["sites"]):
                print(args.seed, i, round(r["cpu_s"], 2), flush=True)
        verify(r["source"] == scripts(SOURCES) and sha(origin / "run.json") == proof, "changed parent")
    except Exception as e:
        write(args.output / "failure.json", dict(reason=repr(e), **r))
        raise
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), sites=len(r["sites"])))
    print("complete", sealed(args.output, args.seed)[1], flush=True)


if __name__ == "__main__":
    run(cli)
