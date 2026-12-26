"""D5 physical scale-JVP checks with two real paper years and an explicit phase event count."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import compact_sensitivity as sens
from research.monthly_coarse_graining import multisoil_grad as grad
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, phase_scan, phase_window, transition, unified

PREFIXES = (7, 28, 365, 367, 386, 394, 730)


def forward(q, start, first, tail):
    site, params = start["site"], start["params"] * q
    after, (one, _, _, _, _) = phase_scan.first(site, start["state"], params, start["seed"], first)
    final, (daily, stats, _, _, _) = phase_scan.integrate(site, after, params, tail)
    # Same branch counters as multisoil_grad.forward. Phase counts are
    # tracked separately so the original branch diagnostics keep their meaning.
    flags = jnp.column_stack(
        (
            daily.obs[:, 0] == 0,
            daily.ledger.water_available,
            daily.roots > 0,
            daily.carbon.limit_w < daily.carbon.limit_n,
        )
    )
    events = jnp.column_stack(tuple(stats[k + "_steps"] for k in ("thermal", "hydro", "surface")))
    return jnp.vstack((one.obs, daily.obs)), (flags, events, final.clock)


def tangent(v, *args):
    return jax.jvp(lambda q: forward(q, *args), (jnp.ones_like(v),), (v,), has_aux=True)


def compare_events(before, after):
    mask = before != after
    return {k: (np.flatnonzero(mask[:, i]) + 2).tolist() for i, k in enumerate(("thermal", "hydro", "surface"))}


def run(args, record):
    """This tests Compact through a natural year rollover. It does not test adjoints of full JAX."""
    case, start, met = phase_window.prepare(args.root, args.case, record)
    path, row = native_check.linked(args, args.candidate)
    series = unified.selected(path, args.candidate[1])
    verify(row["site"] == case.site and series.identity == case.identity and series.engine == "compact", "matched base")
    inputs = dict(
        site=start["site"], state=transition.warm_origin(start["column"]), seed=start["seed"], params=start["params"]
    )
    first = jax.tree.map(lambda a: a[0], met)
    tail = compact_run.interval(met, 48, 1, 729)
    arguments = jax.block_until_ready(jax.device_put((inputs, first, tail)))
    runs = {}
    record.update(
        station=args.candidate,
        parameters=list(compact_run.PARAMS),
        values=start["params"].tolist(),
        scores=list(sens.SCORES),
        prefix_days=list(PREFIXES),
        through=1962,
        last_clock=35040,
        builds={},
        calls=[],
        diagnostic=True,
        registered=False,
    )

    def invoke(fn, label, vector):
        values = (jax.device_put(vector), *arguments)
        name = fn.__name__
        if name not in runs:
            runs[name], record["builds"][name] = compact_run.compile_checked(fn, *values)
        out, timing = compact_run.execute(runs[name], *values)
        record["calls"].append(dict(label=label, **timing))
        flags, events, clock = out[-1]
        verify(int(clock) == 35040 and np.isfinite(out[0]).all(), label)
        return tuple(map(np.asarray, (out[0], flags, events, *out[1:-1])))

    base, flags, events = invoke(forward, "base", np.ones(4))
    np.testing.assert_allclose(base, series.days[:730, :6], atol=2e-9, rtol=1e-10)
    record["segmentation"] = float(abs(base - series.days[:730, :6]).max())
    record["events_from_day2"] = events.sum(0).tolist()
    record["base"] = grad.checkpoints(base, PREFIXES).tolist()
    derivative = []
    record["primal"] = {}
    for axis, v in zip(compact_run.PARAMS, np.eye(4), strict=True):
        primal, mask, counts, jvp = invoke(tangent, axis, v)
        record["primal"][axis] = dict(
            absolute=float(abs(primal - base).max()),
            flags_changed=int(np.sum(mask != flags)),
            phase_changes=compare_events(events, counts),
        )
        np.testing.assert_allclose(primal, base, atol=2e-9, rtol=1e-10)
        np.testing.assert_array_equal(mask, flags)
        np.testing.assert_array_equal(counts, events)
        verify(np.isfinite(jvp).all(), "non-finite " + axis)
        derivative.append(grad.checkpoints(jvp, PREFIXES))
    jvp = np.stack(derivative)
    record.update(jvp=jvp.tolist(), probes=[])
    for h in (1e-5, 1e-6):
        differences, changes, thermal = [], {}, {}
        for axis, v in zip(compact_run.PARAMS, np.eye(4), strict=True):
            pair = [invoke(forward, f"{axis} {s * h:g}", 1 + s * h * v) for s in (-1, 1)]
            differences.append(grad.checkpoints((pair[1][0] - pair[0][0]) / (2 * h), PREFIXES))
            changes[axis] = [sens.events(flags, z[1]) for z in pair]
            thermal[axis] = [compare_events(events, z[2]) for z in pair]
        fd = np.stack(differences)
        gap = grad.compare(jvp, fd, atol=1e-6, rtol=1e-4)
        record["probes"].append(
            dict(step=h, difference=fd.tolist(), events_from_day2=changes, phase_changes=thermal, gap=gap)
        )
        print(case.site, h, gap, flush=True)
    # The original rule accepts either step (try the finer one on failure).
    record["passed"] = any(p["gap"]["ok"] for p in record["probes"])
    record["both_steps"] = all(p["gap"]["ok"] for p in record["probes"])


if __name__ == "__main__":
    experiment.execute(run, cases=(phase_window.COLD, phase_window.WARM), candidate=True)
