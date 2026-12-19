"""Run the rooted daily model from a numerical package, without any teacher observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_run as direct
from .compact_run import OBS, PARAMS, compile_checked, execute, inputs, interval, read_case
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = direct.SOURCES + ("root_replay", "rooted_boundary", "rooted_model", "rooted_run", "shared_fit")


def simulate(values, length, cache):
    import jax

    from . import rooted_model as model

    site, state, params, days, p, norm = values

    def block(site, state, params, part, p, norm):
        return model.scan(site, state, params, model.encode(p, norm, part), p, norm)

    verify(length > 0 and len(days.end_clock) > 0, "segment length")
    segments = []
    builds = {}
    times = []
    for i in range(0, len(days.end_clock), length):
        part = jax.tree.map(lambda a: a[i : i + length], days)
        key = (len(part.end_clock), p["initial"][1].size, p["stem"][1].size)
        args = (site, state, params, part, p, norm)
        if key not in cache:
            cache[key], builds[str(key)] = compile_checked(block, *args)
        (state, segment), timing = execute(cache[key], *args)
        segments.append(jax.device_get(segment))
        times.append(timing)
    samples = [{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}]
    daily = jax.tree.map(lambda *a: np.concatenate(a, axis=0), *segments)
    return (jax.device_get(state), daily), dict(samples=samples, builds=builds, segments=len(segments))


def restore(template, path, digest):
    import jax

    fields = package.read_npz(path / "final.npz", digest)
    expected = package.flatten(dict(column=template))
    verify(set(fields) == set(expected), "restart schema")
    for key, value in fields.items():
        ref = expected[key]
        verify(ref.dtype == value.dtype and ref.shape == value.shape and np.isfinite(value).all(), "restart field")

    def replace(path, _):
        return fields["column." + ".".join(a.name for a in path)]

    return jax.tree_util.tree_map_with_path(replace, template)


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import rooted_model as model
    from .rooted_boundary import load_fit

    verify(not args.learned and args.repeats >= 1 and args.block > 0, "runner options")
    record = dict(**identity(args), format=1, obs=OBS)
    (site, column, params, days, _, _), met = read_case(args, ident, record)
    p, norm, receipt = load_fit(args.fit, args.step)
    state = model.begin(p, column)
    scale = np.array(args.scale, dtype=np.float64)
    verify(
        scale.shape == (4,) and np.isfinite(scale).all() and np.all(scale > 0) and params[2] * scale[2] <= 0.8,
        "parameters",
    )
    params = params * scale
    source = {**record["source"], **scripts(SOURCES)}
    contract = dict(
        case=record["origin"]["case"],
        mode="rooted",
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
    values = jax.block_until_ready(jax.device_put((site, state, params, part, p, norm)))
    record.update(
        origin={**record["origin"], "mode": "rooted"},
        source=source,
        contract=contract,
        fit=receipt,
        offset=offset,
        initial_clock=int(state.clock),
        multipliers=scale.tolist(),
        days=len(part.end_clock),
        block=args.block,
        year=met["years"][0]["year"],
        load_cpu_s=process_time() - c,
    )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    cache = {}
    for i in range(args.repeats):
        result, times = simulate(values, args.block, cache)
        if i == 0:
            first = result
            record.update(times)
        else:
            jax.tree.map(np.testing.assert_array_equal, first, result)
            record["samples"].extend(times["samples"])
    end, daily = first
    fields = package.flatten(daily)
    verify(source == scripts(tuple(source)), "runner changed")
    record.update(
        **direct.audit(fields, state, end),
        daily=package.save_npz(dest / "daily.npz", fields),
        final=package.save_npz(dest / "final.npz", package.flatten(dict(column=end))),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(record["total"], record["zero_days"], record["closure"], record["samples"], flush=True)


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--block", type=int, default=1095)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scale", type=float, nargs=4, default=[1.0] * 4)
    run(parser.parse_args())
