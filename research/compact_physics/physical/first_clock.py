"""Strict observational controls at the first day after annual reinitialization.

HYDROL's new root profile is observed where the freshly launched executable
uses it. The compact observer records the carry *inside* the physical scan,
after the common annual operation. Neither arm is initialized by the other.
"""

from functools import partial
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_run, multisoil_control
from research.monthly_coarse_graining.delivery_capture import digest_state, verify

from .. import activity, native_capture, native_cycle, phase_scan
from ..renewal import records, windows
from ..source_water import thermal
from ..winter import native
from . import differential


def measure_full(ctx, days, meta, work, year, clocks, arm):
    prior, expected, finish = arm
    traces = {}
    native_cycle.release()
    with patch.object(native_capture, "hook", partial(thermal.native_hook, clocks, traces, annual_start=True)):
        p, state, one, rows, digest = windows.first(ctx, year, prior, meta, work, watch=True)
    control = meta["observed_native"] = {}
    ctrl = digest_state(state)
    control.update(initial=digest, first=ctrl, daily=multisoil_control.delta({"days": expected[0]}, {"days": one}))
    control["identical"] = finish == ctrl and not control["daily"]["bits_different"]
    weather = meta["input"]["weather"][year - 1961]
    f = windows.driver._paper_compiled_forcing_day(p, year=year, start_tstep=0, steps_per_stomate=48)
    native.verify_weather(f, days, (year - 1961) * 365, 1)
    hybrid_run.check_year(f, year, weather["co2"])
    obs = native_capture.stack(rows)
    np.testing.assert_array_equal(obs["clock"], clocks)
    verify(sorted(traces) == clocks.tolist(), "incomplete native January observation")
    pre, extra = thermal.arrays([traces[int(k)] for k in clocks])
    extra.update(
        {
            k: obs["moisture" if k == "mc" else k]
            for k in (*thermal.DETAIL, "exit_qsurf", "exit_humrel")
            if k not in extra
        }
    )
    np.testing.assert_array_equal(pre.fast.humrel, obs["humrel"])
    np.testing.assert_array_equal(pre.fast.soil.soil.roots[1:], extra["roots"][:-1])
    print("native annual control", control["identical"], ctrl, flush=True)
    return pre, extra


def observed(site, state, params, day):
    # The exact phase_scan.advance is traced. Retain its real, post-reset
    # incoming carry at each call without computing a second annual reset.
    original = phase_scan.interval

    def capture(site, plant, inundation, carry, air, **kwargs):
        result = original(site, plant, inundation, carry, air, **kwargs)
        small = thermal.Plant(*(getattr(plant, k) for k in thermal.Plant._fields))
        result[1][-1]["arrival"] = thermal.Inlet(*carry, small, inundation)
        return result

    with patch.object(phase_scan, "interval", capture):
        end, out = phase_scan.advance(site, state, params, day, observe=True)
    detail = out[3]
    pre = detail["arrival"]
    live = {k: detail[k] for k in (*thermal.DETAIL, "exit_humrel", "exit_qsurf", "gsmean")}
    live.update(under=detail["under_mcr"], store=detail["store_out"], grid_ae=detail["ae_next"])
    return end, out[0].obs, pre, live


def measure_compact(start, days, meta, year, arm):
    native_cycle.release()
    prior, expected, final = arm
    i = (year - 1961) * 365
    site = start["site"]
    verify(int(site.heat.njsc[0]) == 1, "January case texture")
    before = activity.restore(prior, i * 48, activity.origin(site, start["column"]))
    day = jax.tree.map(lambda v: v[i], days)
    verify(day.new_year and day.end_clock == i * 48 + 48, "not a January")
    control = meta["observed_compact"] = {}
    run = differential.measure(control, observed, site, before, start["params"], day)
    args = site, before, start["params"], day
    end, one, pre, live = run(*args)
    control["repeat"] = multisoil_control.delta(
        pkg.flatten(dict(end=end, day=one, pre=pre, actual=live)),
        pkg.flatten(dict(zip(("end", "day", "pre", "actual"), run(*args), strict=True))),
    )
    control.update(
        initial=records.tree_signature(prior),
        first=multisoil_control.delta(final, pkg.flatten(end)),
        daily=multisoil_control.delta({"obs": expected[0, :6]}, {"obs": one}),
    )
    control["identical"] = not any(control[k]["bits_different"] for k in ("first", "daily", "repeat"))
    np.testing.assert_array_equal(pre.fast.soil.soil.roots[1:], live["roots"][:-1])
    # Both boundary directions, including the last half-hour.
    live["limit"] = np.append(pre.fast.soil.limit[1:], end.column.fast.soil.limit)
    print("compact annual control", control["identical"], control["first"]["max_abs"], flush=True)
    return pre, live


def compare(home, start, days, ctx, m, work, year, full, own):
    clocks = (year - 1961) * 17520 + np.arange(1, 49)
    m["year"] = year
    m[str(year)] = {}
    x = measure_full(ctx, days, m, work, year, clocks, full)
    y = measure_compact(start, days, m, year, own)
    for name, trajectory, source in (("native", x, full), ("compact", y, own)):
        pre, live = trajectory
        np.testing.assert_array_equal(pre.fast.humrel[1:], live["exit_humrel"][:-1])
        records.save(home, m, name, pkg.flatten(dict(clock=clocks, full=pre, actual=live, daily=source[1][0])))
    with patch.object(thermal, "variants", differential.variants):
        thermal.paired(home, start["site"], days, m, year, clocks, *x, *y)
    native_cycle.release()
    result = differential.stress(start["site"], x, y, m)
    records.save(home, m, "supply", pkg.flatten(dict(clock=clocks, **result)))
    m["matched"] = all(
        m["observed_" + side]["identical"] and m["diagnostic"][side + "_control"]["bits_different"] == 0
        for side in ("native", "compact")
    )
    print("January read", year, m["matched"], flush=True)
