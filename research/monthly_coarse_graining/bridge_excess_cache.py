"""Sample B7 predictor inputs from verified B3 trajectories, retaining all recurrent steps."""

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

from . import bridge_excess as head
from . import bridge_floor as floor
from . import bridge_read as read
from . import bridge_trace as trace
from . import bridge_train as fit
from . import daily_boundary, signed_rooted
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = fit.BASE / "excess"
SOURCES = tuple(dict.fromkeys(floor.SOURCES + fit.SOURCES + ("bridge_excess", "bridge_excess_cache")))
ARMS = read.ARMS


def traced_dawn(site, column, params, days, p, norm):
    """Repeat signed_rooted.scan, additionally returning the canopy *before* the daily transition."""
    model = signed_rooted.model
    encoded = model.encode(p, norm, days)
    if params.shape != (4,) or encoded.end_clock.shape != (head.N_DAYS,):
        raise ValueError("expected the six-year panel")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, day):
        new, (d, pred, x) = signed_rooted.advance(site, old, params, day, p, norm, trace=True)
        # The annual opening changes firstcall_season, not the canopy scalars.
        plant = daily_boundary.dawn(site, old.plant, d.inundation, day.new_year)
        return new, (d, pred.end, pred.roots, x.gpp, x.assimilate, plant)

    end, (daily, y, roots, gpp, active, plant) = jax.lax.scan(jax.checkpoint(step), model.begin(p, column), encoded)
    return (end, daily, y, roots, gpp, active), plant


class Compiler(trace.signed_audit.Compiler):
    """Preserve trace.autonomous and its normal public-entry comparison."""

    def run(self, name, fn, *values):
        if name == "trace":
            verify(fn is trace.trace, "unexpected forecast function")
            (out, plant), timing = super().run("dawn", traced_dawn, *values)
            self.plant = jax.device_get(plant)
            return out, timing
        return super().run(name, fn, *values)


def light_after(swdown):
    """There is no next forcing for the final interval."""
    daylight = np.asarray(swdown) > 1e-8
    return np.r_[daylight.ravel()[1:], False].reshape(daylight.shape)


def as_ends(values, terminal):
    return daily_boundary.Fields(
        *(floor.step_ends(values[k], terminal["column." + k]) for k in ("humrel", "qsurf")),
        values["growth"],
        values["stempdiag"],
        values["shumdiag"],
    )


def make_inputs(sample, pred, predicted_h, teacher_h, plant, norm, slots, swdown):
    """Current air and step-end states predict the humidity passed to the following interval."""
    index = np.arange(len(slots))[:, None], slots
    air = np.asarray(sample.qair)[index]
    weather = np.asarray(sample.weather)[index]

    def draw(fields, h, canopy):
        selected = jax.tree.map(lambda x: np.asarray(x)[index], fields)
        features = np.asarray(head.predictors(weather, canopy, h[index], selected, norm))
        return features, 1000 * (selected.qsurf - air)

    x, old = draw(pred, predicted_h, plant)
    teacher_x, target = draw(sample.target, teacher_h, sample.plant)
    np.testing.assert_array_equal(x[..., :13], teacher_x[..., :13])
    return dict(x=x, physical=teacher_x, old=old, target=target, lit=light_after(swdown)[index])


def validate_arrays(arrays, selected):
    verify(set(arrays) == {"slots", "x", "physical", "old", "target", "lit"}, "cache schema")
    np.testing.assert_array_equal(arrays["slots"], selected)
    shape = (len(ARMS), head.N_DAYS, 2)
    for k in ("x", "physical", "old", "target", "lit"):
        v = arrays[k]
        expected = shape + ((head.DIM,) if k in ("x", "physical") else ())
        verify(v.shape == expected and np.isfinite(v).all(), "sample shape or values")
        verify(v.dtype == (bool if k == "lit" else np.float64), "sample precision")
    verify(arrays["target"].min() >= -head.THRESHOLD, "physical lower bound")
    np.testing.assert_array_equal(arrays["physical"][..., :13], arrays["x"][..., :13])
    for v in (arrays["lit"], arrays["x"][..., :13]):
        np.testing.assert_array_equal(v, np.broadcast_to(v[:1], v.shape))


def site_cache(data, site, compiler, p, norm, selected, source, path):
    case, folder, row, ticket = floor.b3_site(data, site, *source)
    daily = np.asarray(case.days.air.swdown)
    samples, base, checks = [], {}, {}
    for arm in ARMS:
        params = case.params * np.asarray(trace.shared_data.ARMS[arm])
        pred, terminal, report = trace.autonomous(compiler, case, params, p, norm, site == trace.REFERENCE)
        plant = compiler.plant
        actual, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(params, actual)
        verify(z["carbon.valid"].all() and abs(z["carbon.balance"]).max() < 1e-8, "teacher carbon")
        old = ticket["arms"][arm]
        verify(old["status"] == "ok", "B3 failed arm")
        np.testing.assert_array_equal(params, old["params"])
        arrays = read.load_forecast(source[0] / site / f"{arm}.npz", old, case)
        payload = floor.trace_payload(pred, terminal, z, arm, base)
        result = trace.replay.compare_tree(arrays, payload)
        verify(result["pass_all"] and result["max_abs"] <= 1e-8, ("B3 carry changed", site, arm, result))
        sample = trace.shared_data.fit.sample(case.site, case.state, case.days, z)
        forecast = as_ends(pred, terminal)
        np.testing.assert_allclose(plant[0], sample.plant[0], atol=1e-8, rtol=0)
        features = make_inputs(sample, forecast, pred["humrel"], z["humrel"], plant, norm, selected, daily)
        samples.append(features)
        checks[arm] = dict(comparison=result, audit=report, forecast=old["sha"], teacher=row["arms"][arm])
    payload = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    payload["slots"] = selected
    validate_arrays(payload, selected)
    with path.open("xb") as stream:
        np.savez(stream, **payload)
    return dict(
        file=path.name, sha=sha(path), bytes=path.stat().st_size, arms=checks, case=row["case"], report=row["report"]
    )


def sealed(folder, seed):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        r["protocol"] == sha(head.PLAN) == head.PROTOCOL
        and r["source"] == scripts(SOURCES)
        and r["physics"] == trace.replay.PHYSICS
        and r["seed"] == seed
        and r["checkpoint"]["report"] == trace.REPORTS["extended", seed]
        and r["sampling_seed"] == head.SAMPLE_SEED
        and r["arms"] == list(ARMS)
        and r["sites"] == sorted(r["receipts"])
        and len(r["sites"]) == seal["sites"] == 58
        and not (folder / "failure.json").exists(),
        "invalid B7 cache receipt",
    )
    for site, row in r["receipts"].items():
        verify(row["file"] == site + ".npz" and list(row["arms"]) == list(ARMS), "site manifest")
        for a in row["arms"].values():
            verify(
                a["comparison"]["pass_all"]
                and a["comparison"]["max_abs"] <= 1e-8
                and max(a["audit"]["closure"].values()) < 1e-8,
                "replay failed",
            )
    return r, seal["run"]


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        all(os.getenv(k) == v for k, v in trace.replay.ENV.items()) and sha(head.PLAN) == head.PROTOCOL,
        "protocol or runtime",
    )
    data = trace.inputs(args.root, ident)
    p, norm, ck = trace.weights(args.root, ident, data, "extended", args.seed)
    path = args.root / fit.BASE / "trace/extended" / str(args.seed)
    origin, proof = read.trace_receipt(path, ident, data, "extended", args.seed, False)
    verify(origin["checkpoint"] == ck, "old checkpoint")
    sites = sorted(data.rows)
    selected = head.slots(sites)
    record = dict(
        **ids,
        protocol=head.PROTOCOL,
        source=scripts(SOURCES),
        runtime=ident,
        seed=args.seed,
        checkpoint=ck,
        trace=proof,
        sites=sites,
        arms=list(ARMS),
        sampling_seed=head.SAMPLE_SEED,
        receipts={},
        builds={},
    )
    compiler = Compiler(record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    for i, s in enumerate(sites, 1):
        try:
            record["receipts"][s] = site_cache(
                data, s, compiler, p, norm, selected[s], (path, origin), args.output / f"{s}.npz"
            )
        except Exception as e:
            write(args.output / "failure.json", dict(site=s, reason=repr(e), **record))
            raise
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        verify(record["peak_mib"] < 2048 and proc.cpu_affinity() == [args.cpu], "resource limit")
        write(args.output / "run.json", record)
        if i % 5 == 0 or i == len(sites):
            print(args.seed, i, round(record["cpu_s"], 2), flush=True)
    verify(record["source"] == scripts(SOURCES) and sha(path / "run.json") == proof, "changed code or trace")
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), sites=len(sites)))
    print("complete", sealed(args.output, args.seed)[1], flush=True)


if __name__ == "__main__":
    run(cli)
