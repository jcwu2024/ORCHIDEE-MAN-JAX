"""Source-clock probes of two independent, already running columns.

Run only on a compute node. Interventions are single-step reads with discarded
outputs. The year under observation is never extended with replay state.
"""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, hybrid_run, multisoil_control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, verify

from .. import activity, native_capture, native_cycle, phase_scan
from ..renewal import annual, records, windows
from ..source_water import thermal
from ..winter import native

SIGNAL = ("gpp", "growth", "exit_humrel", "shumdiag", "stempdiag", "roots", "us", "liquid", "mc", "surface")


def picked(days, t0):
    """Choose entire source days, including the first read after a selected midnight."""
    d = np.asarray(days, np.int64)
    verify(d.ndim == 1 and d.size and (d >= 2).all() and (d <= 365).all() and np.all(np.diff(d) > 0), "window days")
    clocks = t0 + (d[:, None] - 1) * 48 + np.arange(1, 49)
    return np.union1d(clocks.ravel(), clocks[d < 365, -1] + 1)


def slow(previous):
    """Read the actual inlet once per selected non-January day (bridge_cold_audit.packet_fields)."""
    s = driver._previous_state_component_fields(previous, SLOW)
    return carbon.CompactCarbonState(
        jnp.concatenate((s["biomass"][0, 13, :, 0], s["age"][0, 13:14], s["leaf_age"][0, 13], s["leaf_frac"][0, 13])),
        s["moiavail_week"][0, 13],
        s["tsoil_month"][0],
        s["soilhum_month"][0],
        s["t2m_month"][0],
        s["lai"][0, 13],
        s["assim_param"][0, 13, 0],
        s["temp_growth"][0],
        s["height"][0, 13],
        s["veget"][0, 13],
        jnp.asarray(False),
    )


def daily_hook(dawns, plants, original):
    """Read slow state *before* the daily driver strips day-only fields from the fast carry.

    lax.cond traces both branches. A check for the first half-hour inside the
    fast scan cannot make a missing slow field available at steps 2–48.
    Use the dynamic absolute source clock, never the static day-2 template.
    """

    def collect(k, p):
        verify(int(k) not in plants, "nonunique slow clock")
        plants[int(k)] = jax.tree.map(lambda x: np.array(x, copy=True), p)

    def wrapped(*args, **kw):
        state = kw["previous_state"]
        k = state.source_clock_runtime.last_applied_istp + 1

        def keep():
            jax.debug.callback(collect, k, slow(state), ordered=True)

        jax.lax.cond(jnp.any(k == jnp.asarray(dawns)), keep, lambda: None)
        return original(*args, **kw)

    return wrapped


def full(ctx, days, meta, work, year, previous, select, wanted, table, endpoint):
    """Run full JAX from its own previous December. Instrumentation must match its archived native run."""
    native_cycle.release()
    info = meta["observed_native"] = {}
    p, state, one, _, initial = windows.first(ctx, year, previous, meta, work, watch=False)
    i = year - 1961
    weather = meta["input"]["weather"][i]
    anchor = driver._paper_compiled_forcing_day(p, year=year, start_tstep=0, steps_per_stomate=48)
    native.verify_weather(anchor, days, i * 365, 1)
    hybrid_run.check_year(anchor, year, weather["co2"])
    info.update(previous=initial, first=digest_state(state))
    print("full", year, "inlet", initial, flush=True)
    native_cycle.release()
    t0 = i * 17520
    dawns = t0 + 48 * (wanted - 1) + 1
    traces, plants = {}, {}
    target = "paper_1961_driver_later_day_runtime_result"
    with (
        patch.object(driver, target, daily_hook(dawns, plants, getattr(driver, target))),
        patch.object(native_capture, "hook", partial(thermal.native_hook, select, traces)),
    ):
        later, rows, end = native_capture.after_first(
            ctx.config_path,
            p,
            state,
            year,
            weather,
            days,
            info,
            observe=True,
            count=364,
            block=28,
            explicit=True,
        )
    obs = native_capture.stack(rows)
    np.testing.assert_array_equal(obs["clock"], t0 + 49 + np.arange(364 * 48))
    verify(sorted(traces) == select.tolist() and sorted(plants) == dawns.tolist(), "native observations")
    rec = np.vstack([one, later])
    info["daily"] = multisoil_control.delta({"days": table}, {"days": rec})
    info["end"] = digest_state(driver.previous_packet_from_fast_state(end))
    info["identical"] = endpoint == info["end"] and info["daily"]["bits_different"] == 0
    print("native control", info["identical"], info["daily"]["max_abs"], info["end"], flush=True)
    pre, extra = thermal.arrays([traces[int(k)] for k in select])
    ix = select - t0 - 49
    extra.update(
        {
            k: obs["moisture" if k == "mc" else k][ix]
            for k in (*thermal.DETAIL, "exit_qsurf", "exit_humrel")
            if k not in extra
        }
    )
    s = thermal.arrays([plants[int(k)] for k in dawns])

    def gather(a):
        return a.reshape((364, 48, *a.shape[1:]))[wanted - 2]

    forcing = carbon.CompactCarbonForcing(
        gather(obs["gpp"]),
        days.air.temp_air[365 * i + wanted - 1],
        gather(obs["growth"]),
        gather(obs["stempdiag"]),
        gather(obs["shumdiag"]),
    )
    d = {k: obs["moisture" if k == "mc" else k] for k in SIGNAL}
    d.update(humrel=obs["humrel"])
    np.testing.assert_array_equal(d["humrel"][1:], d["exit_humrel"][:-1])
    return pre, extra, s, forcing, d, rec


def compact(start, days, meta, year, previous, select, wanted, table, endpoint):
    """Only the Compact arm's preceding December may be used here."""
    native_cycle.release()
    log = meta["observed_compact"] = {}
    site = start["site"]
    t0 = (year - 1961) * 17520
    state = activity.restore(previous, t0, activity.origin(site, start["column"]))
    log["initial"] = records.tree_signature(previous)
    block = annual.frame(days, t0 // 48, t0 // 48 + 365)
    fn = partial(phase_scan.integrate, observe=True, labels=True, snapshots=True)
    args = jax.device_put((site, state, start["params"], block))
    run, log["build"] = compact_run.compile_checked(physical.bind2(fn) if int(site.heat.njsc[0]) == 2 else fn, *args)
    (end, out), log["calls"] = compact_run.execute(run, *args)
    daily, _, _, x, _ = jax.device_get(out)
    snap = x["snapshot"]
    log["daily"] = multisoil_control.delta({"obs": table[:, :6]}, {"obs": daily.obs})
    log["end"] = multisoil_control.delta(endpoint, pkg.flatten(end))
    log["identical"] = not (log["daily"]["bits_different"] or log["end"]["bits_different"])
    print("compact control", log["identical"], log["daily"]["max_abs"], log["end"]["max_abs"], flush=True)
    ix = select - t0 - 1

    def flat(v):
        return v.reshape((-1, *v.shape[2:]))

    def current(v):
        return flat(v)[ix]

    def lag(v):
        return flat(v)[ix - 1]

    inlet = thermal.Inlet(
        jax.tree.map(lag, snap["fast"]),
        lag(x["liquid"]),
        jax.tree.map(lag, snap["pack"]),
        thermal.Plant(*(current(getattr(snap["plant"], k)) for k in thermal.Plant._fields)),
        current(snap["inundation"]),
    )
    live = {k: current(x[k]) for k in (*thermal.DETAIL, "exit_humrel", "exit_qsurf", "gsmean")}
    live.update(
        limit=current(snap["fast"].soil.limit),
        store=current(snap["fast"].soil.store),
        grid_ae=current(x["ae_next"]),
        under=current(x["under_mcr"]),
    )
    state = jax.tree.map(lambda a: a[wanted - 1, 0], snap["plant"])
    forcing = jax.tree.map(lambda a: a[wanted - 1], snap["forcing"])
    verify(not state.firstcall_season.any(), "unexpected annual init")
    d = {k: flat(x[k])[48:] for k in SIGNAL}
    d["humrel"] = flat(x["humrel"])[48:]
    np.testing.assert_array_equal(d["humrel"][1:], d["exit_humrel"][:-1])
    return inlet, live, state, forcing, d, daily.obs
