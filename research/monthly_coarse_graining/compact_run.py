"""Run one compact PFT14 case with a physical or learned soil-water transition.

The day count starts at the supplied restart. A continuation inherits the
previous end column and cannot change its case, parameters or model. CPU
timings separate loading, graph construction, compilation and synchronized calls.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

OBS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
ENV = (
    "JAX_PLATFORMS",
    "JAX_ENABLE_X64",
    "XLA_FLAGS",
    "PJRT_NPROC",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
)


def inputs(parser):
    for name in ("root", "cache", "case", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--learned", action="store_true", help="use the decoder shipped with this case")
    parser.add_argument("--days", type=int, help="default is the full remaining forcing sequence")
    return parser


def measured(fn, *args):
    t, c = perf_counter(), process_time()
    x = fn(*args)
    return x, dict(cpu_s=process_time() - c, wall_s=perf_counter() - t)


def compile_checked(fn, *args):
    import jax
    from jax.experimental import checkify

    lowered, build = measured(jax.jit(checkify.checkify(fn)).lower, *args)
    executable, timing = measured(lowered.compile)
    return executable, dict(lower=build, compile=timing, temp_bytes=executable.memory_analysis().temp_size_in_bytes)


def execute(exe, *args):
    import jax

    (err, out), timing = measured(lambda: jax.block_until_ready(exe(*args)))
    err.throw()
    return out, timing


def interval(days, initial, offset, count):
    import jax

    n = len(days.end_clock)
    stop = n if count is None else offset + count
    verify(0 <= offset < stop <= n, "requested interval outside forcing")
    segment = jax.tree.map(lambda x: x[offset:stop], days)
    np.testing.assert_array_equal(segment.end_clock, initial + 48 * np.arange(1, stop - offset + 1))
    np.testing.assert_array_equal(segment.new_year, np.arange(offset, stop) % 365 == 0)
    return segment


def read_case(args, ident, record):
    data, origin, met = package.load(args.case, ident, record["physics"], learned=args.learned)
    record.update(
        origin=origin,
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=scripts(package.SOURCES + ("compact_run",)),
    )
    return data, met


def start(args, data, record):
    import jax

    site, state, params, days, p, norm = data
    q = np.asarray(args.scale, dtype=np.float64)
    verify(q.shape == (4,) and np.isfinite(q).all() and np.all(q > 0), "expected four positive multipliers")
    params = params * q
    verify(params[2] <= 0.8, "ALLOC_MIN outside supported range")
    contract = dict(
        case=record["origin"]["case"],
        mode=record["origin"]["mode"],
        parameters=dict(zip(PARAMS, params.tolist(), strict=True)),
        source=record["source"],
    )
    record.update(contract=contract, multipliers=q.tolist())
    offset = 0
    if args.resume:
        raw = (args.resume / "run.json").read_bytes()
        previous = json.loads(raw)
        verify(previous["format"] == 1 and previous["contract"] == contract, "incompatible continuation")
        restored = package.rebuild(package.read_npz(args.resume / "final.npz", previous["final"]))
        verify(set(restored) == {"column"}, "resume fields")
        new = restored["column"]
        for old, val in zip(jax.tree.leaves(state), jax.tree.leaves(new), strict=True):
            verify(old.shape == val.shape and old.dtype == val.dtype, "resume shape or dtype")
        offset = previous["offset"] + previous["days"]
        verify(
            offset > 0 and int(new.clock) == previous["last_clock"] == int(state.clock) + 48 * offset, "resume cursor"
        )
        state = new
        record.update(previous=sha(raw))
    segment = interval(days, int(state.clock), offset, args.days)
    record.update(offset=offset, days=len(segment.end_clock), initial_clock=int(state.clock))
    return jax.block_until_ready(jax.device_put((site, state, params, segment, p, norm)))


def audit(fields, initial, state, offset, year):
    """Recompute NPP and live carbon from observations, stocks and withdrawals."""
    a = fields["obs"]
    n = len(a)
    verify(
        a.shape == (n, 6) and n > 0 and all(len(x) == n and np.isfinite(x).all() for x in fields.values()),
        "daily fields",
    )
    np.testing.assert_array_equal(fields["clock"], int(initial.clock) + 48 * np.arange(1, n + 1))
    verify(state.clock == fields["clock"][-1] and fields["carbon.valid"].all(), "daily transition")
    carbon = fields["carbon.live_carbon"]
    np.testing.assert_allclose(state.plant.carbon[:12].sum(), carbon[-1], rtol=1e-14, atol=1e-10)
    delta = np.diff(np.r_[initial.plant.carbon[:12].sum(), carbon])
    residual = delta - a[:, 1] + fields["carbon.death"] + fields["carbon.turnover"]
    closure = dict(
        live_gC=float(abs(residual).max()),
        npp_gC=float(abs(a[:, 0] - a[:, 4] - a[:, 5] - a[:, 1]).max()),
        **{k: float(np.abs(fields["ledger." + k]).max()) for k in ("soil", "canopy", "evaporation", "energy")},
    )
    verify(all(v < (1e-7 if k == "energy" else 1e-8) for k, v in closure.items()), ("closure", closure))
    annual = []
    labels = (offset + np.arange(n)) // 365 + year
    for y in np.unique(labels):
        rows = labels == y
        x = a[rows]
        annual.append(
            dict(
                year=int(y),
                days=len(x),
                zero_gpp=int(np.sum(x[:, 0] == 0)),
                sums={OBS[j]: float(x[:, j].sum()) for j in (0, 1, 4, 5)},
                endpoint={OBS[j]: float(x[-1, j]) for j in (2, 3)},
                means=dict(zip(OBS, x.mean(axis=0).tolist(), strict=True)),
            )
        )
    return dict(
        closure=closure, annual=annual, last_clock=int(state.clock), min_soil_K=float(fields["ledger.heat_min"].min())
    )


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from .compact_model import integrate

    verify(args.repeats >= 1, "positive repeats required")
    record = identity(args)
    data, met = read_case(args, ident, record)
    values = start(args, data, record)
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    record.update(format=1, load_cpu_s=process_time() - c, load_wall_s=perf_counter() - t, obs=OBS)
    exe, record["build"] = compile_checked(integrate, *values)
    samples = []
    reference = None
    for rep in range(args.repeats):
        out, timing = execute(exe, *values)
        samples.append(timing)
        print(record["origin"]["mode"], record["days"], rep + 1, timing, flush=True)
        if reference is None:
            reference = out
        else:
            jax.tree.map(np.testing.assert_array_equal, out, reference)
    state, daily = jax.device_get(reference)
    fields = package.flatten(daily)
    metrics = audit(fields, jax.device_get(values[1]), state, record["offset"], met["years"][0]["year"])
    record.update(
        **metrics,
        samples=samples,
        daily=package.save_npz(dest / "daily.npz", fields),
        final=package.save_npz(dest / "final.npz", package.flatten(dict(column=state))),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(record["annual"][-1], record["closure"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--scale", nargs=4, type=float, default=[1.0] * 4, metavar=PARAMS)
    run(parser.parse_args())
