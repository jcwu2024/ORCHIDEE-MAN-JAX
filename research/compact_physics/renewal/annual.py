"""One independent cold start per physical trial. A failed annual scan can never seed the next year."""

import time
from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity
from ..global_validation.routes import when
from ..phase_long import combine
from . import events, records

_POOL = {}


def kernel(site, state, params, segment, log, *, mode="events", seed=None, water_audit=None):
    """Cache executable by static argument layout, never a forcing or carry."""
    cold_start = seed is not None
    n = 1 if cold_start else len(segment.end_clock)
    verify(mode in ("plain", "events", "witness") and n in (1, 364, 365), "scan shape")
    cls = int(site.heat.njsc[0])
    physical.check_texture(site, cls)
    name = f"{mode}-{'fixed2' if cls == 2 else 'tables'}-{'day1' if cold_start else n}"
    if water_audit is not None:
        from ..source_water.contract import PaperWater

        verify(type(water_audit) is PaperWater and mode == "events", "water audit mode")
        verify(water_audit.deck == log["input"]["deck"], "water audit deck")
        # All decks have the identical static switches. Only disposition is static.
        name += "-source" if water_audit.source else "-watched"
    args = (site, state, params, seed, segment) if cold_start else (site, state, params, segment)
    args = jax.device_put(args)
    if name not in _POOL:
        print("build", name, flush=True)
        fn = partial(events.solve, mode=mode, water_audit=water_audit)
        exe, build = compact_run.compile_checked(physical.bind2(fn) if cls == 2 else fn, *args)
        _POOL[name] = exe
        log["builds"][name] = build
    exe = _POOL[name]
    (err, out), cost = compact_run.measured(lambda: jax.block_until_ready(exe(*args)))
    log["calls"].append(dict(kernel=name, clock=int(out[0].clock), **cost))
    end, part = out
    part = jax.device_get(part)
    if cold_start:
        part = (*jax.tree.map(lambda x: np.asarray(x)[None], part[:-1]), part[-1])
    return err.get(), end, part


def frame(days, start, stop):
    return jax.tree.map(lambda a: a[start:stop], days)


def starts(start, days, log, mode, *, water_audit=None):
    site = start["site"]
    q = activity.origin(site, start["column"])
    day = jax.tree.map(lambda v: v[0], days)
    message, z, part = kernel(
        site, q, start["params"], day, log, mode=mode, seed=start["seed"], water_audit=water_audit
    )
    return q, message, z, part


def initialize(log):
    log.update(builds={}, calls=[], through=1960, validated_days=0, restarts={}, status="short")


def scalar(x):
    return float(x) if np.isfinite(x) else str(x)


def diagnose(msg, part, previous):
    """No valid output is inferred from times after a failed check."""
    daily, edge, stats, water = part[:4]
    clocks = np.asarray(daily.clock)
    error = dict(message=msg, lo=int(clocks[0]) - 47, hi=int(clocks[-1]), reason="step_check", k=None)
    choices = []
    for name in events.BAD:
        bad = np.flatnonzero(events.flag(stats["bits"], name))
        if bad.size:
            choices.append((int(bad[0]), name))
    invalid = np.flatnonzero(~daily.carbon.valid | ~(np.abs(daily.carbon.balance) < 1e-8))
    if invalid.size:
        choices.append((int(invalid[0]) * 48 + 47, "carbon_transition"))
    if choices:
        idx, reason = min(choices, key=lambda x: x[0])
        day = idx // 48
        k = int(clocks[day]) - 47 + idx % 48
        error.update(reason=reason, k=k, **when(k))
        if reason == "carbon_transition":
            c = edge["carbon"][day]
            prior = edge["carbon"][day - 1] if day else previous.column.plant.carbon
            error.update(
                before=[scalar(v) for v in prior],
                after=[scalar(v) for v in c],
                gpp=scalar(daily.obs[day, 0]),
                balance=scalar(daily.carbon.balance[day]),
                valid=bool(daily.carbon.valid[day]),
                veget=scalar(edge["veget"][day]),
            )
        else:
            sample = {key: scalar(v[day]) for key, v in water.items()}
            verify(sample["step"] == idx % 48 + 1, "water failure step")
            error["terms"] = sample
    return error


def compare(a, b):
    return control.delta(pkg.flatten(a), pkg.flatten(b))


def packet(daily, stats, edge, amount):
    fields = pkg.flatten(daily)
    verify(len(fields) == 33 and fields["carbon.valid"].all(), "daily")
    ledger = cold.ledger(fields, amount)
    return dict(
        days=ledger,
        carbon=edge["carbon"],
        clock=daily.clock,
        heat_min=daily.ledger.heat_min,
        vegetation=edge["veget"],
        growth_water=daily.carbon.growth_water,
        uncut=daily.carbon.maintenance_uncut,
        soil=daily.ledger.soil,
        energy=daily.ledger.energy,
        active_roots=daily.ledger.active_roots,
        **stats,
    )


def rows(items):
    return {k: np.stack([x[k] for x in items]) for k in items[0]}


def run(home, start, days, log, *, deadline, water_trial=None):
    initialize(log)
    years = len(days.end_clock) // 365
    verify(len(days.end_clock) == years * 365 and 1 <= years <= 50, "physical scope")
    site = start["site"]
    amount = log["input"]["seed_gC"]
    policy = None if water_trial is None else water_trial.policy
    _, msg, state, part = starts(start, days, log, "events", water_audit=policy)
    if msg:
        log.update(status="physical_exit", exit=diagnose(msg, part, activity.origin(site, start["column"])))
        return
    first = jax.device_get(state)
    records.save(
        home, log, "first", pkg.flatten(dict(day=first, step=part[-1][0], liquid=part[-1][1], ice=part[-1][2]))
    )
    head = part[:5]
    history, metrics, edges, dec, jan = [], [], [], [], []
    for i in range(years):
        year = 1961 + i
        if deadline and deadline - time.time() < 160:
            log.update(halt="allocation reserve")
            break
        lo = max(i * 365, 1)
        hi = (i + 1) * 365
        segment = frame(days, lo, hi)
        verify(int(state.clock) == lo * 48, "predecessor")
        prev = jax.device_get(state)
        msg, z, part = kernel(site, state, start["params"], segment, log, water_audit=policy)
        if msg:
            failure = diagnose(msg, part, prev) if water_trial is None else water_trial.failure(msg, part, prev)
            log.update(status="physical_exit", exit=failure)
            if i:
                records.save(home, log, "last-safe", pkg.flatten(prev))
            break
        end = jax.device_get(z)
        verify(int(end.clock) == hi * 48, "endpoint")
        daily, edge, stats, _, extra = combine((head, part[:5])) if i == 0 else part[:5]
        if water_trial is None:
            check = compact_run.audit(pkg.flatten(part[0]), prev.column, end.column, int(i == 0), year)
        else:
            check = water_trial.review(year, part, prev, end, daily, stats, extra, log)
            if "unsupported_water" in check:
                log.update(status="physical_exit", exit=check["unsupported_water"])
                if i:
                    records.save(home, log, "last-safe", pkg.flatten(prev))
                break
        if i and (
            year in (1962, 1991, 1996, 2010)
            or (water_trial is not None and year in water_trial.recheck)
            or np.any(prev.pack.snow > 0)
            or np.any(prev.liquid < prev.column.fast.soil.soil.mc)
        ):
            # Record, restore from disk, redo the following year *without* using that replay to continue.
            saved = records.save(home, log, "cut-" + str(year - 1), pkg.flatten(prev))
            copy = activity.restore(saved, lo * 48, first)
            err, again, rerun = kernel(site, copy, start["params"], segment, log, water_audit=policy)
            delta = compare(
                dict(final=z, daily=part[0], edge=part[1], stats=part[2], dawn=part[-1]),
                dict(final=again, daily=rerun[0], edge=rerun[1], stats=rerun[2], dawn=rerun[-1]),
            )
            log["restarts"][str(year - 1)] = delta
            verify(err is None and delta["bits_different"] == 0, "changed restart")
            if water_trial is not None:
                water_trial.restart(start, copy, segment, part, rerun, year, log)
        verify(np.isfinite(stats["ice_peak"]).all() and stats["uptake_error"].max() < 1e-12, "uptake observation")
        state = z
        history.append(daily)
        metrics.append(stats)
        edges.append(edge)
        dec.append(pkg.flatten(end))
        dawn = first if not i else part[-1]
        verify(int(dawn.clock) == i * 17520 + 48, "first midnight")
        np.testing.assert_array_equal(dawn.column.plant.carbon, edge["carbon"][0])
        jan.append(pkg.flatten(dawn))
        log.update(through=year, validated_days=hi)
        if year % 5 == 0 or year in (1961, 1962, 1996):
            print(
                log["key"],
                "annual",
                year,
                daily.obs[-1, 2:4].tolist(),
                check["min_soil_K"],
                float(stats["ice_peak"].max()),
                log["calls"][-1]["wall_s"],
                flush=True,
            )
    if history:
        daily, stats, edge = combine(list(zip(history, metrics, edges, strict=True)))
        args = (pkg.flatten(daily), first.column, jax.device_get(state).column, amount)
        if water_trial is None:
            log["closure"] = cold.audit("physical", *args)
        else:
            log["closure"] = water_trial.finish(home, log, *args)
        verify(log["closure"]["last_clock"] == log["validated_days"] * 48, "archive endpoint")
        records.save(home, log, "dec", rows(dec))
        records.save(home, log, "jan", rows(jan))
        records.save(home, log, "history", packet(daily, stats, edge, amount))
        verify(log["through"] == 1960 + len(history), "committed years")
        if len(history) == years:
            log["status"] = "complete" if years == 50 else "probe"
    if "exit" in log:
        print("rejected", log["key"], log["exit"], flush=True)
