"""Same day entry and 48 original exchanges. These local replays never feed a production run."""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, phase_window, transition
from . import mechanism, source


def one(folder, case, row, builds, cache):
    col, f = mechanism.observation(folder, case, row)
    # The legacy state has not yet entered the phase interval. This is not an annual restart.
    state = transition.warm_origin(col)
    _, days, _, pin = case.failed_year()
    day = row["day"] - 1 - int(row["year"] == 1961)
    met = jax.tree.map(lambda x: x[day : day + 1], days)
    verify(pin == row["source_restart"] and int(met.end_clock[0]) == int(col.clock) + 48, "source day")
    args = jax.device_put((case.start["site"], state, case.start["params"], met))
    static = row["usda"] == 2

    def apply(trace):
        name = ("static2" if static else "indexed") + ("_observed" if trace else "_plain")
        if name not in cache:
            func = partial(phase_scan.integrate, observe=trace)
            cache[name], builds[name] = compact_run.compile_checked(physical.bind2(func) if static else func, *args)
        err, result = jax.block_until_ready(cache[name](*args))
        end, (daily, stats, edge, detail, _) = jax.device_get(result)
        return err.get(), detail, pkg.flatten(dict(end=end, daily=daily, stats=stats, edge=edge)), daily, stats, end

    e1, _, ref, *_ = apply(False)
    e2, x, obs, daily, stats, end = apply(True)
    zero = control.delta(ref, obs)
    verify(e1 == e2, "trace changed rejection")
    if e1 is None:
        closure = compact_run.audit(pkg.flatten(daily), col, end.column, 0, row["year"])["closure"]
    else:
        closure = None
    heat = np.minimum(x["temperature"].min(axis=2), x["bare_temperature"].min(axis=2))
    threshold = float(transition.th.ZERO_CELSIUS + transition.th.FR_DT / 2)
    onset = np.flatnonzero(heat <= threshold)
    gpp = float(daily.obs[0, 0])
    delta = {}
    if f is not None:
        for k, name in (("gpp", "gpp"), ("vegstress", "growth"), ("shumdiag", "shumdiag"), ("stempdiag", "stempdiag")):
            v = x[name][0] - getattr(f, k)
            delta[k] = float(abs(v).max())
    return dict(
        identity=case.identity,
        step=row["step"],
        clock=row["clock"],
        kind=row["kind"],
        control=zero,
        first_phase_step=int(onset[0] + 1) if len(onset) else None,
        heat_at_event=float(heat[0, row["step"] - 1]),
        minimum_K=float(heat.min()),
        summary=phase_window.summarize(stats),
        gpp=gpp,
        legacy_forcing_max_abs=delta,
        obs=daily.obs[0].tolist(),
        balance=float(daily.carbon.balance[0]),
        valid=bool(daily.carbon.valid[0]),
        leaf=float(end.column.plant.carbon[0]),
        reserve=float(end.column.plant.carbon[7]),
        error=e1,
        closure=closure,
        local_pass=bool(
            e1 is None
            and zero["bits_different"] == 0
            and heat.min() > transition.th.ZERO_CELSIUS
            and (row["day"] != 365 or (heat[0, -1] > threshold and end.frozen.max() == 0))
        ),
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    folder, rows = mechanism.legacy(db, args.candidate)
    record.update(builds={}, usable_for_restart=False)
    cache = {}
    for s, r in rows.items():
        result = one(folder, source.Input(db, s), r, record["builds"], cache)
        record["sites"][s] = result
        print(
            s,
            r["kind"],
            result["error"],
            result["minimum_K"],
            result["summary"]["hydro_steps"],
            result["control"]["bits_different"],
            result["local_pass"],
            flush=True,
        )
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
