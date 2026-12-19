"""Source-gated daily actual bare evaporation and total root uptake."""

import jax
import jax.numpy as jnp

from .compact_water import WaterState, split_evaporation


def split(ae, limit_in, fraction, bare, humrel, transpir):
    """Return (actual bare evaporation, total root uptake), both 48-vectors.

    ``ae`` and ``fraction`` are entering-day scalars. ``limit_in``, ``bare``,
    ``humrel`` and ``transpir`` are source-step inlet/flux vectors. The final
    returned ae is the next day's initial ae. Fluxes remain signed; root
    uptake follows the strict entry-supply > 1e-8 gate of the single tile.
    """
    limit, bare, h, transp = (jnp.asarray(x, dtype=jnp.float64) for x in (limit_in, bare, humrel, transpir))
    ae, fraction = jnp.asarray(ae, dtype=jnp.float64), jnp.asarray(fraction, dtype=jnp.float64)
    if ae.shape != () or fraction.shape != () or any(x.shape != (48,) for x in (limit, bare, h, transp)):
        raise ValueError("expected scalar ae/fraction and four 48-step vectors")

    def step(previous, item):
        beta, incoming = item
        state = WaterState(None, None, beta, previous)
        actual = split_evaporation(state, incoming, fraction)
        return actual, actual

    _, actual_ae = jax.lax.scan(step, ae, (limit, bare))
    return actual_ae, jnp.where(h > 1e-8, transp, 0.0)


def _capture(site, initial, params, day):
    """Narrow physical source readout; no new trajectory is saved."""
    from .compact_model import advance

    end, (daily, detail) = advance(site, initial, params, day, trace=True)
    _, _, energy, water, _, _, column, _ = detail

    def inlet(first, exits):
        return jnp.concatenate((jnp.reshape(first, (1,)), exits[:-1]))

    fields = dict(
        ae_initial=initial.fast.soil.ae,
        fraction=1.0 - initial.plant.veget,
        limit=inlet(initial.fast.soil.limit, column.limit),
        humrel=inlet(initial.fast.humrel, water.humrel),
        bare=energy.bare,
        transpir=energy.transpir,
        actual_ae=water.ae,
        actual_transpir=water.transpiration,
        clock=daily.clock,
        gpp=daily.obs[0],
    )
    return end, fields


def _validate(args):
    import json
    import os
    import statistics
    import time

    import numpy as np

    from . import shared_data
    from .compact_run import compile_checked, execute
    from .delivery_capture import verify
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    begin = time.perf_counter()
    proc, ident = runtime(args)
    meta = identity(args)
    roster = shared_data.roster(args.panel, "train")
    row = next(r for r in roster["rows"] if r["site"] == "021.0-111.0")
    verify(row["status"] == "admitted" and 1 <= args.days <= 365, "training site or interval")
    case = shared_data.load_case(args.panel, ident, meta["physics"], row)
    _, labels = shared_data.reference(args.panel, row, case, "base")
    selected = jax.tree.map(lambda x: x[:args.days], case.days)
    site, state, params, days = jax.device_put((case.site, case.state, case.params, selected))
    first = jax.tree.map(lambda x: x[0], days)
    source, build = compile_checked(_capture, site, state, params, first)
    runner = jax.jit(split)
    details, first_inputs = [], None
    sums = dict(max_ae_error=0.0, max_transpir_error=0.0, max_input_error=0.0, max_clock_error=0,
                ae_zero_differences=0, transpir_zero_differences=0, negative_bare=0, negative_ae=0,
                negative_transpir=0, closed_supply_nonzero_demand=0, cross_day_ae_error=0.0,
                fast_ae_max_error=0.0, fast_ae_zero_differences=0, fast_ae_unequal=0)
    previous = None
    for i in range(args.days):
        day = jax.tree.map(lambda x: x[i], days)
        (state, physical), timing = execute(source, site, state, params, day)
        p = jax.device_get(physical)
        actual = jax.device_get(runner(p["ae_initial"], p["limit"], p["fraction"], p["bare"], p["humrel"], p["transpir"]))
        ea, et = (np.abs(actual[0]-p["actual_ae"]), np.abs(actual[1]-p["actual_transpir"]))
        sums["max_ae_error"] = max(sums["max_ae_error"], float(ea.max()))
        sums["max_transpir_error"] = max(sums["max_transpir_error"], float(et.max()))
        sums["ae_zero_differences"] += int(np.count_nonzero((actual[0] == 0) != (p["actual_ae"] == 0)))
        sums["transpir_zero_differences"] += int(np.count_nonzero((actual[1] == 0) != (p["actual_transpir"] == 0)))
        sums["max_input_error"] = max(sums["max_input_error"], *(float(np.max(abs(p[k] - labels[k][i]))) for k in ("humrel", "bare", "transpir")), abs(float(p["gpp"])-float(labels["obs"][i,0])))
        sums["max_clock_error"] = max(sums["max_clock_error"], abs(int(p["clock"]) - int(labels["clock"][i])))
        for key in ("bare", "actual_ae", "transpir"):
            sums["negative_" + ("ae" if key == "actual_ae" else key)] += int(np.count_nonzero(p[key] < 0))
        sums["closed_supply_nonzero_demand"] += int(np.count_nonzero((p["humrel"] <= 1e-8) & (p["transpir"] != 0)))
        if previous is not None:
            sums["cross_day_ae_error"] = max(sums["cross_day_ae_error"], abs(float(p["ae_initial"])-previous))
        previous = float(actual[0][-1])
        # A common tempting simplification ignores source ae/limit/fraction gates.
        fast = p["bare"]
        sums["fast_ae_max_error"] = max(sums["fast_ae_max_error"], float(np.max(abs(fast-p["actual_ae"]))))
        sums["fast_ae_zero_differences"] += int(np.count_nonzero((fast == 0) != (p["actual_ae"] == 0)))
        sums["fast_ae_unequal"] += int(np.count_nonzero(fast != p["actual_ae"]))
        if first_inputs is None:
            first_inputs = tuple(jnp.asarray(p[k]) for k in ("ae_initial", "limit", "fraction", "bare", "humrel", "transpir"))
        details.append(timing)
    verify(sums["max_ae_error"] < 1e-12 and sums["max_transpir_error"] < 1e-12 and sums["max_input_error"] < 1e-8 and sums["max_clock_error"] == 0 and sums["ae_zero_differences"] == sums["transpir_zero_differences"] == 0, ("physical discrepancy", sums))
    # Differentiate through signed fluxes and input state on the first source day.
    direction = tuple(jnp.ones_like(x) * s for x, s in zip(first_inputs, (0.1, 0.01, 0.01, 0.001, 0.001, 0.001), strict=True))
    def projection(*x):
        a, b = split(*x)
        return jnp.concatenate((a,b))
    primal, tangent = jax.jvp(projection, first_inputs, direction)
    _, pull = jax.vjp(projection, *first_inputs)
    grads = pull(jnp.ones_like(primal))
    dot = sum(float(jnp.vdot(x, y)) for x,y in zip(grads, direction, strict=True))
    gap = abs(dot - float(jnp.sum(tangent)))
    verify(np.isfinite(np.asarray(tangent)).all() and all(np.isfinite(np.asarray(x)).all() for x in grads) and gap < 1e-9, ("derivative",gap))
    runner(*first_inputs)[0].block_until_ready()
    timing = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(1000):
            jax.block_until_ready(runner(*first_inputs))
        timing.append((time.perf_counter()-t))
    names = ("compact_model", "compact_water", "daily_evap", "daily_labels", "shared_data", "flux_replay")
    result = dict(**meta, runtime=ident, selection=roster["selection"], site=row["site"], arm="base", receipt=row,
                  source=scripts(names), days=args.days, source_build=build, source_calls=details,
                  checks=sums, jvp_vjp_gap=gap, jvp_norm=float(np.linalg.norm(np.asarray(tangent))),
                  timing=dict(samples_ms_per_day=timing, median_ms_per_day=statistics.median(timing)),
                  wall_s=time.perf_counter()-begin, peak_mib=proc.memory_info().peak_wset/2**20,
                  environment={k:os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"run.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps({k:result[k] for k in ("checks", "jvp_vjp_gap", "timing", "wall_s", "peak_mib")}), flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--cpu", type=int, default=14)
    p.add_argument("--days", type=int, default=3)
    _validate(p.parse_args())
