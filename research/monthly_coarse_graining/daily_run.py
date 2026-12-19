"""Run a daily boundary/C3/STOMATE hybrid from an independent numeric case and frozen weights.

No teacher material is read. Year-end restarts contain the learned memory,
last supply and surface humidity, plant state, inundation and source clock.
Timings count every interval of the original forcing.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .daily_fit import load_fit
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = ("daily_run", "daily_fit", "daily_boundary", "daily_reduced", "daily_canopy")


def restore(initial, previous, digest):
    """Strict numeric schema. Never run code from a saved state."""
    from . import daily_reduced as model

    fields = package.read_npz(previous / "final.npz", digest)
    template = package.flatten(dict(column=initial))
    verify(set(fields) == set(template), "state fields")
    for k, x in fields.items():
        ref = template[k]
        verify(x.shape == ref.shape and x.dtype == ref.dtype and np.isfinite(x).all(), k)
    plant = initial.plant._replace(**{k: fields["column.plant." + k] for k in initial.plant._fields})
    return model.State(plant, *(fields["column." + k] for k in model.State._fields[1:]))


def prepare(args, ident, record):
    import jax

    from . import daily_reduced as model

    verify(not args.learned and args.repeats >= 1 and args.block > 0, "invalid model or execution settings")
    (site, column, params, days, _, _), met = read_case(args, ident, record)
    p, norm, receipt = load_fit(args.fit, args.step)
    state = model.begin(p, column)
    q = np.asarray(args.scale, dtype=np.float64)
    verify(
        q.shape == (4,) and np.isfinite(q).all() and np.all(q > 0) and params[2] * q[2] <= 0.8,
        "physical parameter multipliers",
    )
    params = params * q
    source = {**record["source"], **scripts(SOURCES)}
    contract = dict(
        case=record["origin"]["case"],
        mode="daily",
        source=source,
        weights=receipt["weights"],
        parameters=dict(zip(PARAMS, params.tolist(), strict=True)),
    )
    offset = 0
    if args.resume:
        raw = (args.resume / "run.json").read_bytes()
        old = json.loads(raw)
        verify(old["format"] == 1 and old["contract"] == contract, "incompatible continuation")
        state = restore(state, args.resume, old["final"])
        offset = old["offset"] + old["days"]
        verify(offset > 0 and int(state.clock) == old["last_clock"] == int(column.clock) + 48 * offset, "restart clock")
        record.update(previous=sha(raw))
    part = interval(days, int(state.clock), offset, args.days)
    record.update(
        origin={**record["origin"], "mode": "daily"},
        source=source,
        contract=contract,
        fit=receipt,
        multipliers=q.tolist(),
        days=len(part.end_clock),
        initial_clock=int(state.clock),
        offset=offset,
        year=met["years"][0]["year"],
        block=args.block,
    )
    return jax.block_until_ready(jax.device_put((site, state, params, part, p, norm)))


def audit(fields, initial, final):
    n = len(fields["clock"])
    obs = fields["obs"]
    verify(
        n > 0 and obs.shape == (n, 6) and all(len(v) == n and np.isfinite(v).all() for v in fields.values()),
        "daily fields",
    )
    np.testing.assert_array_equal(fields["clock"], int(initial.clock) + 48 * np.arange(1, n + 1))
    verify(int(final.clock) == fields["clock"][-1] and fields["carbon.valid"].all(), "clock or daily state")
    for i, k in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        np.testing.assert_array_equal(obs[:, i], fields["carbon." + k])
    live = fields["carbon.live_carbon"]
    np.testing.assert_allclose(final.plant.carbon[:12].sum(), live[-1], rtol=1e-14, atol=1e-10)
    change = np.diff(np.r_[initial.plant.carbon[:12].sum(), live])
    gap = change - obs[:, 1] + fields["carbon.death"] + fields["carbon.turnover"]
    closure = dict(
        live_gC=float(abs(gap).max()), npp_gC=float(abs(obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]).max())
    )
    verify(max(closure.values()) < 1e-8, ("carbon closure", closure))
    verify(
        np.all((fields["active"] >= 0) & (fields["active"] <= 48)) and (fields["min_q"] >= 0).all(),
        "invalid fast state",
    )
    return dict(
        closure=closure,
        last_clock=int(final.clock),
        zero_days=int(np.sum(obs[:, 0] == 0)),
        min_q=float(fields["min_q"].min()),
        min_predicted_diag_temperature_K=float(fields["min_soil"].min()),
        total=summarize(obs),
    )


def summarize(a):
    return dict(
        sums={OBS[i]: float(a[:, i].sum()) for i in (0, 1, 4, 5)}, endpoint={OBS[i]: float(a[-1, i]) for i in (2, 3)}
    )


def block(site, state, params, days, p, norm):
    from . import daily_reduced as model

    return model.scan(site, state, params, model.encode(p, norm, days), p, norm)


def simulated(values, length, repeats=1, cache=None):
    """Use fixed-length calls for memory control. No biological reset at the seams."""
    import jax

    site, initial, params, days, p, norm = values
    verify(length > 0 and repeats > 0 and len(days.end_clock) > 0, "segment size")
    if cache is None:
        cache = {}
    chunks = []
    builds = {}
    for start in range(0, len(days.end_clock), length):
        part = jax.tree.map(lambda x: x[start : start + length], days)
        # Also distinguish networks that differ in their leaf shapes.
        key = (len(part.end_clock), p["initial"][1].size, p["stem"][1].size)
        if key not in cache:
            cache[key], builds[str(key)] = compile_checked(block, site, initial, params, part, p, norm)
        chunks.append((cache[key], part))
    samples = []
    ref = None
    for _ in range(repeats):
        state = initial
        segments = []
        timings = []
        for exe, part in chunks:
            (state, out), tm = execute(exe, site, state, params, part, p, norm)
            segments.append(out)
            timings.append(tm)
        samples.append({k: sum(t[k] for t in timings) for k in ("cpu_s", "wall_s")})
        state, segments = jax.device_get((state, segments))
        fields = jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *segments)
        if ref is None:
            ref = state, fields
        else:
            jax.tree.map(np.testing.assert_array_equal, ref, (state, fields))
    return ref, dict(builds=builds, samples=samples, segments=len(chunks))


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    record = dict(**identity(args), format=1, obs=OBS)
    values = prepare(args, ident, record)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    record.update(load_cpu_s=process_time() - c, load_wall_s=perf_counter() - t)
    (state, daily), timings = simulated(values, args.block, args.repeats)
    fields = package.flatten(daily)
    record.update(**audit(fields, jax.device_get(values[1]), state), **timings)
    record.update(
        daily=package.save_npz(dest / "daily.npz", fields),
        final=package.save_npz(dest / "final.npz", package.flatten(dict(column=state))),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(
        record["days"],
        record["total"],
        record["zero_days"],
        record["closure"],
        record["samples"],
        record["peak_mib"],
        flush=True,
    )


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--scale", nargs=4, type=float, default=[1.0] * 4, metavar=PARAMS)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--block", type=int, default=1095)
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args())
