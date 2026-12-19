"""Diagnose directional finite-difference disagreements without repeating AD.

Report both sides, switches and the full ladder of radii. A local match
does not invalidate an earlier failed physical response at a larger step.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .compact_run import PARAMS, compile_checked, execute, inputs, interval, read_case
from .compact_sensitivity import events, probe
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def discrepancy(a, b):
    gap = abs(a - b)
    allowed = 1.0e-6 + 1.0e-4 * np.maximum(abs(a), abs(b))
    return dict(max_abs=float(gap.max()), misses=int((gap > allowed).sum()), max_scaled=float(np.max(gap / allowed)))


def compare(axis, h, reference, base, low, high):
    a = base[0]
    left = (a - low[0]) / h
    right = (high[0] - a) / h
    center = (high[0] - low[0]) / (2 * h)
    return dict(
        axis=axis,
        h=h,
        lo_events=events(base[-1], low[-1]),
        hi_events=events(base[-1], high[-1]),
        lower=left.tolist(),
        upper=right.tolist(),
        central=center.tolist(),
        lower_gap=discrepancy(left, reference),
        upper_gap=discrepancy(right, reference),
        central_gap=discrepancy(center, reference),
    )


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    manifest = identity(args)
    data, _ = read_case(args, ident, manifest)
    raw = (args.previous / "run.json").read_bytes()
    old = json.loads(raw)
    verify(
        old["origin"] == manifest["origin"]
        and old["source"] == manifest["source"]
        and old["script"] == scripts(("compact_sensitivity",)),
        "different model",
    )
    verify(args.days in (None, old["days"]) and tuple(old["parameter_axes"]) == PARAMS, "different scope")
    verify(all(0 < h < 0.1 for h in args.steps) and len(set(args.steps)) == len(args.steps), "steps")
    site, state, params, days, p, norm = data
    part = interval(days, int(state.clock), 0, old["days"])
    values = jax.block_until_ready(jax.device_put((site, state, params, part, p, norm)))
    q = np.ones(4)
    args.output.mkdir(exist_ok=False, parents=True)
    exe, build = compile_checked(probe, q, *values)
    manifest.update(
        build=build,
        previous=sha(raw),
        steps=args.steps,
        rows=[],
        samples=[],
        script=scripts(("compact_local", "compact_sensitivity")),
        days=old["days"],
    )

    def predict(x):
        v, m = execute(exe, x, *values)
        manifest["samples"].append(m)
        return jax.device_get(v)

    base = predict(q)
    np.testing.assert_allclose(base[0], old["value"], rtol=1.0e-10, atol=1.0e-9)
    for i, key in enumerate(PARAMS):
        if key not in args.axes:
            continue
        reference = np.asarray(old["jacobian"][i])
        for h in args.steps:
            delta = np.eye(4)[i] * h
            row = compare(key, h, reference, base, predict(q - delta), predict(q + delta))
            manifest["rows"].append(row)
            print(key, h, row["lo_events"]["days"], row["hi_events"]["days"], row["central_gap"], flush=True)
            manifest.update(
                cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
            )
            write(args.output / "run.json", manifest)


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--axes", nargs="+", choices=PARAMS, default=PARAMS)
    parser.add_argument("--steps", nargs="+", type=float, default=[3.0e-7, 1.0e-7, 3.0e-8, 1.0e-8])
    run(parser.parse_args())
