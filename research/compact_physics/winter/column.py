"""Bounded Compact trajectories. Every arm starts from its own empty column."""

from dataclasses import asdict
from functools import partial
from time import perf_counter

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_driver as cd
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, domain, phase_scan, transition

# End day (inclusive), and first/last half-hour readings, relative to the 1961 origin.
WINDOWS = {
    "warm": (421, 17377, 18912),
    "natural": (421, 17377, 18912),
    "neighbor": (421, 17377, 18912),
    "cross": (421, 17233, 19104),
    "repeat": (421, 17233, 19104),
    "shift089": (421, 17233, 19104),
    "plus": (10978, 525457, 525744),
    "snow319": (225, 9457, 9600),
    "snow329": (141, 6001, 6144),
}


def subset(tree, lo, hi):
    return jax.tree.map(lambda v: v[lo:hi], tree)


def bitwise(a, b):
    return control.delta(pkg.flatten(a), pkg.flatten(b))


def baseline_fields(daily, **states):
    """Daily fields already have dotted paths. Never flatten those paths twice."""
    values = pkg.flatten(states)
    verify(daily.keys().isdisjoint(values), "duplicate comparison fields")
    return {**daily, **values}


def save(out, log, name, values):
    path = out / (name + ".npz")
    pin = store.saved(path, values)
    log.setdefault("files", {})[name] = pin
    return pkg.read_npz(path, pin)


def restore(out, log, name, state, prototype):
    fields = save(out, log, name, pkg.flatten(state))
    if isinstance(prototype, transition.Phase):
        # Historical replay only. Never upgrade a legacy inlet to activity.State.
        other = transition.Phase(**pkg.rebuild(fields))
    else:
        other = activity.restore(fields, int(state.clock), prototype)
    exact = bitwise(state, other)
    verify(not exact["bits_different"], "restart bytes")
    log.setdefault("restores", {})[name] = exact
    return jax.device_put(other)


def trace(detail, data, start, stop):
    """Flatten only the selected window. Each k represents (k−1,k]."""
    rows = pkg.flatten(detail)
    clock = data.end_clock[:, None] - 47 + np.arange(48)
    mask = (clock >= start) & (clock <= stop)
    fields = {k: v[mask] for k, v in rows.items()}
    fields.update(
        clock=clock[mask],
        temp_air=data.air.temp_air[mask],
        rain=data.air.precip_rain[mask],
        precip_snow=data.precip_snow[mask],
    )
    return fields


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def start_arm(invoke, start, days, *, legacy, capture=False):
    site, params, seed, column = (start[k] for k in ("site", "params", "seed", "column"))
    origin = transition.warm_origin(column) if legacy else activity.origin(site, column)
    day = jax.tree.map(lambda a: a[0], days)
    args = jax.device_put((site, origin, params, seed, day))
    state, (daily, _, _, _, step) = invoke("cold_old" if legacy else "cold", phase_scan.first, args)
    pair = jax.device_get(state), jax.tree.map(lambda a: np.asarray(a)[None], daily)
    return (*pair, jax.device_get(step)) if capture else pair


def checkpoints(start_day, stop_day, end_day):
    """365 = 1 + 13*28. Restart before each year and keep the same block shapes."""
    lo = 1
    while lo < end_day:
        hi = min((lo // 365 + 1) * 365, lo + 28, end_day)
        yield lo, hi, lo < stop_day and hi > start_day
        lo = hi


def strip(state):
    return transition.Phase(state.column, state.liquid, state.frozen)


def run(name, out, start, days, log, invoke, *, legacy=False, carry_days=None, warm_replay=False):
    if warm_replay:
        verify(legacy and name == "warm" and carry_days is None, "bounded historical control")
    end_day, first_k, last_k = WINDOWS[name]
    if carry_days is not None:
        verify(
            not legacy
            and name in ("natural", "plus")
            and carry_days in (758, 18250)
            and end_day <= carry_days
            and "sunlight" in log,
            "unexpected long comparison",
        )
        end_day = carry_days
    pro = cd.Days(*days[:4]) if legacy else days
    log["legacy"] = legacy
    check_days = np.arange(1, end_day + 1)
    np.testing.assert_array_equal(pro.end_clock[:end_day], 48 * check_days)
    log["original_forcing"] = [
        asdict(event)
        for event in domain.forcing_events(
            days.end_clock[:end_day, None] - 47 + np.arange(48),
            days.air.temp_air[:end_day],
            days.precip_snow[:end_day],
        )
    ]
    if legacy:
        verify(not days.precip_snow[:end_day].any(), "historical path needs no snow")
    else:
        site = start["site"]
        start = dict(start, site=site._replace(snow=dict(site.snow, optics=start["optics"])))
    initial, first, *captures = start_arm(invoke, start, pro, legacy=legacy, capture=carry_days is not None)
    if carry_days is not None:
        ((fast, liq, ice),) = captures
        save(out, log, "step1", dict(**pkg.flatten(fast), liquid=liq, frozen=ice))
    starts = []
    site, params, state = jax.device_put((start["site"], start["params"], initial))
    history, windows, annual, controls = [pkg.flatten(first)], [], {}, []
    isolated = None
    snow_case = name.startswith("snow")
    midday_inputs = None
    maxima = dict(snow_balance=0.0, total_balance=0.0, snow_depth=0.0)
    before = perf_counter()
    for lo, hi, window in checkpoints((first_k - 1) // 48, last_k // 48, end_day):
        log["location"] = [48 * lo + 1, 48 * hi]
        batch = subset(pro, lo, hi)
        key = ("old" if legacy else "run") + str(hi - lo)
        args = (site, state, params, jax.device_put(batch))
        end, (daily, stats, edges, _, _) = invoke(key, phase_scan.integrate, args)
        plain = jax.device_get((end, daily, stats, edges))
        if not legacy:
            for k in maxima:
                maxima[k] = max(maxima[k], float(plain[2][k].max()))
        verify(int(end.clock) == hi * 48, "lost step")
        history.append(pkg.flatten(plain[1]))
        if carry_days is not None and lo % 365 == 0:
            starts.append({k: np.asarray(v[0]) for k, v in pkg.flatten(plain[3]).items()})
        annual_control = carry_days is not None and lo in (365, 730, 30 * 365, 35 * 365, 49 * 365)
        if (window or annual_control) and (not legacy or warm_replay):
            # Both comparisons have exactly the same before-state. The main
            # trajectory always continues from its own unobserved integration.
            fn = partial(phase_scan.integrate, observe=True, snapshots=snow_case)
            got, (v, s, e, detail, _) = invoke("watch" + str(hi - lo), fn, args)
            check = dict(first=lo * 48 + 1, last=hi * 48)
            a = dict(end=plain[0], days=plain[1], stats=plain[2], boundary=plain[3])
            b = dict(end=got, days=v, stats=s, boundary=e)
            check["watch"] = bitwise(a, b)
            restart = restore(out, log, f"before-{lo}", jax.device_get(state), initial)
            repeat, (v, s, e, detail2, _) = invoke("watch" + str(hi - lo), fn, (site, restart, params, args[-1]))
            check["reload"] = bitwise(
                dict(**b, trace=detail), dict(end=repeat, days=v, stats=s, boundary=e, trace=detail2)
            )
            controls.append(check)
            captured = jax.device_get(detail)
            if window:
                # The legacy scan has no snow field. Record the *actual* forcing
                # after checking it above, including for the zero-snow control.
                weather = subset(days, lo, hi) if warm_replay else batch
                windows.append(trace({k: v for k, v in captured.items() if k != "snapshot"}, weather, first_k, last_k))
            if snow_case and captured["snow_mass"].max() > 0:
                verify(midday_inputs is None, "expected one event block")
                midday_inputs = (batch, plain[1], captured)
            if name == "natural" and lo == 365 and carry_days is None:
                unchanged = dict(end=got, daily=b["days"], detail=detail)
                isolated = (site, state, params, args[-1], fn, invoke, unchanged)
            print(
                name, "window", lo, hi, check["watch"]["bits_different"], check["reload"]["bits_different"], flush=True
            )
        state = end
        if hi % 365 == 0:
            year = 1960 + hi // 365
            annual[year] = plain[0]
            print(
                name,
                year,
                float(plain[0].column.fast.thermal.ptn.min()),
                float(plain[0].frozen.max()),
                round(perf_counter() - before, 2),
                flush=True,
            )
    end = jax.device_get(state)
    fields = join(history)
    amount = float(start["seed"][:12].sum())
    log["audit"] = cold.audit("physical", fields, initial.column, end.column, amount)
    log["controls"] = controls
    log["original_rejections"] = []
    low_days = np.flatnonzero(fields["ledger.heat_min"] <= 273.15)
    log["original_soil_intervals"] = [[int(i * 48 + 1), int((i + 1) * 48)] for i in low_days]
    for y, q in annual.items():
        i = y - 1961
        try:
            domain.phase_extent(
                fields["ledger.heat_min"][i * 365 : (i + 1) * 365], q.column.fast.thermal.ptn, q.frozen, y
            )
        except domain.OutOfDomain as exc:
            log["original_rejections"].append(asdict(exc.event))
    common = baseline_fields(
        fields,
        terminal=strip(end),
        first=strip(initial),
        annual={"y" + str(y): strip(q) for y, q in annual.items()},
    )
    if not legacy or warm_replay:
        if not legacy:
            log["snow_maxima_after_first_day"] = maxima
        watched = join(windows)
        np.testing.assert_array_equal(watched["clock"], np.arange(first_k, last_k + 1))
        log["ctrl_exact"] = all(not row[k]["bits_different"] for row in controls for k in ("watch", "reload"))
        save(out, log, "window", watched)
        save(out, log, "daily", dict(**fields, days=cold.ledger(fields, amount)))
        save(out, log, "end", pkg.flatten(end))
        if annual:
            save(out, log, "years", pkg.flatten({"y" + str(y): q for y, q in annual.items()}))
        if carry_days is not None:
            from . import after

            def one_day(q, lo, hi):
                verify(hi == lo + 1, "January length")
                z, (daily, stats, edges, _, _) = invoke(
                    "run1", phase_scan.integrate, (site, q, params, jax.device_put(subset(pro, lo, hi)))
                )
                return z, daily, stats, edges

            checkpoint = [pkg.flatten(q) for q in annual.values()]
            dawn = after.january(one_day, initial, [], checkpoint, starts, fields, log)
            save(out, log, "dawn", {k: np.stack([v[k] for v in dawn]) for k in dawn[0]})
        if snow_case:
            from . import midday

            verify(midday_inputs is not None, "no snow event in requested window")
            log["location"] = "midday snow restart"
            log["in_snow"] = midday.audit(out, log, initial, invoke, site, params, *midday_inputs)
            log["ctrl_exact"] &= all(
                not row[k]["bits_different"] for row in log["in_snow"] for k in ("continuous", "reload", "decoded")
            )
    if isolated is not None:
        from . import roots

        log["location"] = "isolated annual operator"
        save(out, log, "isolated", roots.compare(*isolated))
    return common


def experiment(name, out, start, days, log, *, baseline=False, carry_days=None):
    timing = log["compact"] = dict(njsc=int(start["site"].heat.njsc[0]))
    invoke = physical.Kernels(timing)
    current = run(name, out, start, days, log, invoke, carry_days=carry_days)
    if baseline:
        old = run(name, out, start, days, log.setdefault("old", {}), invoke, legacy=True)
        log["old_vs_new"] = control.delta(old, current)
    calls = timing["calls"]
    timing["elapsed"] = {
        k: dict(count=len(rows), wall_s=sum(t["wall_s"] for t in rows), cpu_s=sum(t["cpu_s"] for t in rows))
        for k in timing["builds"]
        if (rows := [t for t in calls if t["kernel"] == k])
    }
    print(
        name, "controls", log["ctrl_exact"], "old changes", log.get("old_vs_new", {}).get("bits_different"), flush=True
    )


def historical_warm(out, start, days, log):
    """Observe the pre-extension phase interface independently from the empty column."""
    verify(log["input"]["site"] == "141.0-075.0" and log["input"]["name"] == "warm", "warm control")
    invoke = physical.Kernels(log.setdefault("compact", dict(njsc=int(start["site"].heat.njsc[0]))))
    run("warm", out, start, days, log, invoke, legacy=True, warm_replay=True)
    verify(log["ctrl_exact"] and len(log["controls"]) == 3, "historical observer or restart")
