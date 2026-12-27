"""Matched restart probes. Day 1 belongs to the fixed, engine-specific inlet."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, hybrid_run
from research.monthly_coarse_graining import multisoil_grad as grad
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_probes, experiment, native_check, phase_long, phase_scan, unified


def compact(root, row, case, start, days, record, restart):
    """Restore, don't re-establish or copy the other model's state."""
    if restart is None:
        source = row["files"]["compact_day1"]
        state = phase_long.restore(pkg.read_npz(root / source["path"], source["sha256"]), 48)
    else:
        folder, trace = restart
        prior = pkg.read_npz(folder / "base.npz", trace["files_by_call"]["base"])
        state = eco_probes.packet(prior, 367)
        record["opening_source"] = trace["files_by_call"]["base"]
    pin = row["files"]["station"]
    selected = unified.selected((root / pin["path"]).parent, pin["sha256"])
    verify(selected.engine == "compact" and selected.identity == case.identity, "compact reference")

    def forward(q, site, state, params, met):
        end, (daily, *_) = phase_scan.integrate(site, state, params * q, met)
        c = daily.carbon
        ledger = jnp.column_stack((daily.obs, c.live_carbon, jnp.zeros_like(c.live_carbon), c.death, c.turnover))
        return ledger, end.clock

    return forward, (start["site"], state, start["params"], days), selected.days


def run(args, record, *, engine="compact"):
    """Each engine compares with its own FD and its own nominal reference first."""
    protocol, row, case, start, met = ec.prepare(args, record)
    first = 2
    last = 365 if args.case == ec.CASES[1] else 28
    focus = row["focus"]
    restart = None
    if args.restart_trace:
        verify(args.case == ec.CASES[0], "second January is specific to 141")
        restart = native_check.linked(args, args.restart_trace)
        trace = restart[1]
        verify(
            trace["files"] == row["files"]
            and trace["site"] == args.case
            and trace["physics"] == record["physics"]
            and trace["controls"]["base"]["bits_changed"] == 0,
            "second January source",
        )
        first, last, focus = 367, 393, ["MAINT_RESP_SLOPE_C"]
        record["trace"] = args.restart_trace
    clock = 48 * (first - 1)
    days = compact_run.interval(met, clock, first - 1, last - first + 1)
    if engine == "full_jax":
        from .eco_native import native as loader
    else:
        verify(engine == "compact", "unknown probe")
        loader = compact
    forward, inputs, ref = loader(args.root, row, case, start, days, record, restart)
    target = ref[first - 1 : last]
    inputs = ec.device(*inputs)
    record.update(
        engine=engine,
        axes={},
        through=1961 + int(first > 365),
        first_clock=clock + 1,
        last_clock=48 * last,
        inlet_clock=clock,
        first_day=first,
        last_day=last,
    )
    invoke = ec.execute(record)

    def tangent(v, *a):
        return jax.jvp(lambda q: forward(q, *a), (jnp.ones_like(v),), (v,), has_aux=True)

    def sim(q, label, jvp=False):
        fn = tangent if jvp else forward
        out = invoke(fn.__name__, fn, label, jax.device_put(q), *inputs)
        verify(int(out[-1]) == 48 * last, "clock")
        arr = np.asarray(out[0])
        audit = hybrid_run.audit(arr, ref[first - 2, 6])
        record["calls"][-1]["closure"] = audit["closure"]
        verify(arr.shape == target.shape and not np.any(arr[:, 7]), "local carbon")
        return (arr, np.asarray(out[1])) if jvp else arr

    base = sim(np.ones(4), "base")
    record["archive_delta"] = ec.zero(base, target)
    record["zero"] = ec.zero(base, sim(np.ones(4), "zero"))
    verify(record["zero"]["bits_changed"] == 0, "repeat control")
    np.testing.assert_allclose(base, target, atol=1e-8, rtol=0)
    record["base"] = store.saved(args.output / "base.npz", dict(obs=base))
    print(engine, args.case, last, record["archive_delta"], flush=True)
    for axis in focus:
        v = np.eye(4)[compact_run.PARAMS.index(axis)]
        primal, jvp = sim(v, axis, True)
        np.testing.assert_allclose(primal, base, atol=2e-9, rtol=1e-10)
        result = record["axes"][axis] = dict(
            primal=ec.zero(primal, base),
            tangent=store.saved(args.output / f"{axis}.npz", dict(primal=primal, jvp=jvp)),
            probes=[],
        )
        for h in protocol["original_h"] + protocol["extra_h"]:
            pair = np.stack([sim(1 + s * h * v, f"{axis} {s * h:g}") for s in (-1, 1)])
            left, right, fd = ec.differences(pair[0], base, pair[1], h)
            scores = [grad.checkpoints(a[:, :6], [len(target)])[0] for a in (jvp, left, right, fd)]
            delta = ec.gap(scores[0], scores[3])
            result["probes"].append(
                dict(
                    h=h,
                    sha=store.saved(args.output / f"{axis}-{h:g}.npz", dict(obs=pair)),
                    window_jvp_left_right_central=np.stack(scores).tolist(),
                    window_scaled=delta.tolist(),
                    daily_max_abs=float(abs(jvp[:, :6] - fd[:, :6]).max()),
                )
            )
            print(engine, axis, h, float(delta.max()), flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES, restart_trace=True)
