"""Locate the frozen failures in their last incomplete *legacy* year, without accepting a failed suffix."""

from time import perf_counter, process_time

import jax
import numpy as np

from jax_orchidee.sechiba import thermosoil as th
from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from . import source

HEAT = "new heat profile is outside warm branch"
PLANT = "unsupported daily plant transition"


def trace(site, state, params, days):
    def step(previous, day):
        new, (daily, detail) = compact_model.advance(site, previous, params, day, trace=True)
        _, x, e, w, t, *_ = detail
        f = carbon.CompactCarbonForcing(x.gpp, day.air.temp_air, w.growth, t.next_state.stempdiag[:, 0], w.shumdiag)
        return new, (daily, previous, f, t.next_state.ptn, e.temp_sol, e.snow, e.flood, w.feasible)

    return jax.lax.scan(step, state, days)[1]


def locate(valid, profile, threshold):
    """A daily update follows the last exchange. A heat rejection in that day comes first."""
    verify(profile.shape == (len(valid), 48, 1, 32, 2), "thermal layout")
    n = valid.size * 48
    t = np.flatnonzero((np.min(profile, axis=(2, 3, 4)) <= threshold).ravel())
    v = np.flatnonzero(~valid)
    heat = int(t[0]) if len(t) else n
    plant = int(v[0]) * 48 + 47 if len(v) else n
    verify(min(heat, plant) < n, "rejection absent")
    return (HEAT if heat <= plant else PLANT), min(heat, plant)


def one(db, s, folder, compiled):
    case = source.Input(db, s)
    f = case.bad
    events, weather = case.forcing()
    verify(not events, "unverified snow or cold input")
    prior, days, key, restart = case.failed_year()
    args = jax.device_put((case.start["site"], prior, case.start["params"], days))
    n = len(days.end_clock)
    cls = f["njsc"]
    template = ("static2" if cls == 2 else "indexed") + str(n)
    if template not in compiled:
        compiled[template], db.record["builds"][template] = compact_run.compile_checked(
            physical.bind2(trace) if cls == 2 else trace, *args
        )
    err, result = jax.block_until_ready(compiled[template](*args))
    verify(err.get() == f["reason"], "failure did not reproduce: " + str(err.get()))
    daily, old, forcing, temp, surface, snow, flood, feasible = jax.device_get(result)
    why, offset = locate(daily.carbon.valid, temp, float(th.ZERO_CELSIUS + th.FR_DT / 2))
    verify(why + " (`check` failed)" == f["reason"], "unmatched first failure")
    i, j = divmod(offset, 48)
    clock = int(prior.clock) + offset + 1
    year = 1961 + (clock - 1) // 17520
    doy = (clock - 1) % 17520 // 48 + 1
    verify(year == f["active"] and (clock - 1) % 48 == j, "clock")

    def through(x):
        return x.ravel()[: offset + 1]

    verify(
        through(feasible).all()
        and not through(snow).any()
        and not through(flood).any()
        and np.isfinite(through(surface)).all(),
        "other failure before classified event",
    )
    start = jax.tree.map(lambda x: x[i], old)
    verify(int(start.clock) == clock - j - 1 and daily.carbon.valid[:i].all(), "pre-event boundary")
    # Only observations through the first rejection are material. No failed state can be delivered.
    obs = dict(column=start)
    if i:
        compact_run.audit(pkg.flatten(jax.tree.map(lambda x: x[:i], daily)), prior, start, int(year == 1961), year)
    facts = dict(
        input=case.pins["input"],
        identity=case.identity,
        producer=f["git"],
        usda=cls,
        weather=weather,
        local_deck=case.local_deck_sha,
        deck=f["paper"]["deck"],
        original=db.rows[s]["physical-01"][1],
        year=year,
        day=doy,
        step=j + 1,
        clock=clock,
        entry_clock=int(start.clock),
        legacy=True,
        restart_name=key,
        source_restart=restart,
        reason=why,
        checked_zero=err.get(),
        template=template,
        preceding_zero_days=int(np.sum(daily.obs[:i, 0] == 0)),
        prior_min_K=float(start.fast.thermal.ptn.min()),
        air_K=float(days.air.temp_air[i, j]),
        surface_K=float(surface[i, j]),
        soil_K=float(temp[i, j].min()),
    )
    if why == HEAT:
        k, tile = np.unravel_index(temp[i, j, 0].argmin(), (32, 2))
        facts.update(
            kind="transition",
            level=int(k) + 1,
            pft=(1, 14)[tile],
            prior_step_K=float(temp[i, j - 1].min()) if j else facts["prior_min_K"],
        )
    else:
        force = jax.tree.map(lambda x: x[i], forcing)
        obs.update(forcing=dict(zip(force._fields, force, strict=True)))
        g = float(daily.obs[i, 0])
        facts.update(
            kind="negative" if g < 0 else "zero" if g == 0 else "other",
            gpp=g,
            reserve=float(start.plant.carbon[7]),
            negative_half=int(np.sum(force.gpp < 0)),
            positive_half=int(np.sum(force.gpp > 0)),
            active_carbon=bool(daily.carbon.valid[i]),
            raw_balance=float(daily.carbon.balance[i]),
            minimum_entry=float(start.plant.carbon.min()),
            peak_stress=float(force.vegstress.max()),
        )
    # Save only the observed entry and the plant diagnostic. These are not annual restarts.
    fields = pkg.flatten(obs)
    path = folder / (s + ".npz")
    facts["observations"] = store.saved(path, fields)
    fresh = pkg.read_npz(path, facts["observations"])
    verify(fields.keys() == fresh.keys() and all(fields[k].tobytes() == fresh[k].tobytes() for k in fields), "readback")
    return facts


def run(args, record):
    """One CPU, old pinned controller. No batch of perturbations, labels or training."""
    db = source.Snapshot(args.root, record)
    record.update(sites={}, builds={}, diagnostic=True, usable_for_restart=False)
    compiled = {}
    for s in db.failed:
        t, c = perf_counter(), process_time()
        row = one(db, s, args.output, compiled)
        row.update(wall_s=perf_counter() - t, cpu_s=process_time() - c)
        record["sites"][s] = row
        print(s, row["kind"], row["year"], row["day"], row["step"], row.get("gpp"), row["soil_K"], flush=True)
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)
