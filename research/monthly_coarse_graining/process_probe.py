"""Reproduce the failed conditional replay without stepping the invalid carbon branch."""

import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import process_fit as fit
from .compact_run import compile_checked, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

FAILED = "cb4c1816464b17ae5ebe89a64e254fc35982f9e627376a4198e22423a6052d98"


def light(site, air, dawn, h, q):
    """Signed C3 contributions only. No update of the fixed teacher stock."""
    import jax

    from .daily_canopy import evaluate

    def one(item):
        a, p, water, surface = item
        return evaluate(site, p, a, p.inundation, water, surface).gpp

    return jax.lax.map(jax.checkpoint(one), (air, dawn, h, q))


def probe(p, norm, site, state, params, days, target, dawn):
    from . import rooted_model

    _, (d, pred, x) = rooted_model.integrate(site, state, params, days, p, norm, trace=True, remat=True)
    fields = fit.inlets(pred.end, state.fast.humrel, state.fast.qsurf)
    phys = fit.inlets(target.end, state.fast.humrel, state.fast.qsurf)
    h, q = fields.humrel, fields.qsurf
    return dict(
        joint=light(site, days.air, dawn, h, q),
        supply=light(site, days.air, dawn, h, phys.qsurf),
        surface=light(site, days.air, dawn, phys.humrel, q),
        physical=light(site, days.air, dawn, phys.humrel, phys.qsurf),
        autonomous=x.gpp,
        autonomous_gpp=d.obs[:, 0],
        valid=d.carbon.valid,
        sw=days.air.swdown,
        h=h,
        q=q,
    )


def inspect(out, z, error):
    # Checkify reports a failed scan after execution. Retain no output based
    # on an invalid dawn and no carbon update from the failing day.
    failed = np.flatnonzero(~out["valid"])
    n = int(failed[0] + 1) if failed.size else len(out["valid"])
    if failed.size:
        expected = f"unsupported plant transition at {int(z['clock'][n - 1])} gpp="
        verify(error is not None and error.startswith(expected) and out["autonomous_gpp"][n - 1] < 0, "unexpected gate")
    else:
        verify(error is None, "other trajectory failure")
    out = {k: v[:n] for k, v in out.items()}
    verify(all(np.isfinite(x).all() for x in out.values()), "nonfinite output")
    keys = ("joint", "supply", "surface", "physical", "autonomous")
    daily = {k: out[k].sum(axis=1) for k in keys}
    np.testing.assert_allclose(out["physical"], z["gpp"][:n], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(out["physical"] == 0, z["gpp"][:n] == 0)
    np.testing.assert_allclose(daily["autonomous"], out["autonomous_gpp"], rtol=0, atol=1e-8)
    bad = np.flatnonzero((daily["joint"] < 0) | (daily["autonomous"] < 0) | (z["clock"][:n] == 104784))
    events = []
    for i in bad:
        events.append(
            dict(
                day=int(i + 1),
                year=int(1963 + i // 365),
                doy=int(i % 365 + 1),
                clock=int(z["clock"][i]),
                gpp={k: float(daily[k][i]) for k in keys},
                half_hours={k: out[k][i].tolist() for k in (*keys, "h", "q", "sw")},
                teacher_h=z["humrel"][i].tolist(),
                teacher_q=z["qsurf"][i].tolist(),
            )
        )
    return dict(
        error=error,
        checked_days=n,
        negative={k: int(np.count_nonzero(x < 0)) for k, x in daily.items()},
        minimum={k: float(x.min()) for k, x in daily.items()},
        events=events,
    )


def run(args):
    proc, r, data, begin, _ = fit.pilot.matched(args)
    import jax

    from . import rooted_boundary

    failure = (args.failed / "failure.json").read_bytes()
    verify(sha(failure) == FAILED, "original process failure")
    info = json.loads(failure)
    raw = (args.failed / "run.json").read_bytes()
    record = json.loads(raw)
    verify(
        record["source"] == scripts(fit.SOURCES)
        and record["roster"] == data.roster
        and record["starting"] == r["starting"]
        and record["completed"] == info["last_saved"] == 5,
        "process origin",
    )
    src = fit.SOURCES + ("process_probe",)
    r.update(failed=FAILED, saved=sha(raw), key=info["key"], source=scripts(src), runs={})
    args.output.mkdir(parents=True, exist_ok=False)
    item, z = fit.labels(data, *info["key"])
    for step in (5, 0):
        p, norm, ck = rooted_boundary.load_fit(args.failed, step)
        x = jax.device_put((p, norm, *item))
        if step == 5:
            exe, r["build"] = compile_checked(probe, *x)
        (err, out), timing = measured(lambda: jax.block_until_ready(exe(*x)))
        detail = inspect(jax.device_get(out), z, err.get())
        r["runs"][str(step)] = dict(**detail, timing=timing, checkpoint=ck)
        print(step, detail["negative"], detail["minimum"], flush=True)
    verify(
        scripts(src) == r["source"] and sha((args.failed / "run.json").read_bytes()) == sha(raw), "probe input changed"
    )
    r.update(
        cpu_s=process_time() - begin[1], wall_s=perf_counter() - begin[0], peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = fit.pilot.parser()
    cli.add_argument("--failed", type=Path, required=True)
    run(cli.parse_args())
