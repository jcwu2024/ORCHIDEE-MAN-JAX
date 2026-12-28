"""Same-inlet water diagnostics only. Never continue a rejected chain or supply training data."""

import math
from copy import copy
from functools import partial
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_model as old
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, transition
from ..atlas import native, source
from . import registry

BALANCES = {
    "181.0-097.0": "8c6476850701d510022ed14794c1e2af24a6be01f395b1bfa51b5c08cc6edcbe",
    "183.0-097.0": "367a8f23d72a3c719358e679a251ac00a15d5987135632923d8c1b0cac748920",
    "185.0-097.0": "14c35cdef706dee0aac1a50733c2c70ce9f0b0b5edb2b57c6c4ca3cd8c84068b",
}
LIMITS = dict(soil=1e-8, canopy=1e-8, evaporation=1e-8, energy=1e-7)
ERROR = "water or energy imbalance (`check` failed)"


def original(db, s, ledger):
    """Only attach the separately authenticated final failure to a private input lookup."""
    row = ledger[s]
    verify(
        s in BALANCES
        and row["reason"] == "water or energy imbalance"
        and row["last_update"] == "0"
        and row["soil"] == "1",
        "not a water case",
    )
    info = store.sealed(db.home / "balance" / s, BALANCES[s])[0]
    verify(
        info["failure"] == row["detail"]
        and info["year"] == int(row["failure_year"])
        and info["clock"] == (info["year"] - 1961) * 17520 + info["doy"] * 48
        and info["site"] == s
        and info["physics"] == source.PHYSICS
        and info["protocol"] == source.PLAN
        and info["limits"] == LIMITS
        and info["failed"] == ["soil"]
        and info["source"]["atlas_balance"] == "662c3ffe34a326abfd1850a657c24f82b58adc143033cac39f6b9815effdeef1",
        "D9 day gate",
    )
    scoped = copy(db)
    scoped.failed = [s]
    scoped.rows = {s: {"physical-01": ["failed", row["detail"]], "input-01": ["closed", info["inputs"]]}}
    with patch.object(source, "registration", partial(registry.registration, db.root)):
        case = source.Input(scoped, s)
    verify(
        case.bad["reason"] == ERROR
        and case.bad["active"] == info["year"]
        and case.bad["runtime"] == info["runtime"]
        and case.bad["water_thresholds"] == "indexed"
        and all(x["min_K"] > 274.15 for x in case.bad["years"].values()),
        "wrong warm restart",
    )
    return case, info


def first(daily, error):
    """A closed prefix, or a daily maximum. Do not interpret a day-end clock as a half-hour peak."""
    values = np.column_stack([getattr(daily.ledger, k) for k in LIMITS])
    refused = np.flatnonzero((values >= list(LIMITS.values())).any(axis=1))
    verify(error in (None, ERROR) and (error == ERROR) == bool(refused.size), "unexpected rejection")
    n = int(refused[0]) + 1 if refused.size else len(values)
    verify(
        np.isfinite(values[:n]).all() and (values[:n] >= 0).all() and np.all(daily.ledger.heat_min[:n] > 274.15),
        "ambiguous boundary",
    )
    return dict(
        day=n if error else None,
        through=int(daily.clock[n - 1]),
        peak=dict(zip(LIMITS, values[n - 1].tolist(), strict=True)) if error else {},
        largest_soil=float(values[:n, 0].max()),
    )


def observe(site, state, params, days):
    def one(c, day):
        new, daily = old.advance(site, c, params, day)
        return new, (daily, c)

    return jax.lax.scan(one, state, days)[1]


def candidate_entries(site, state, params, days):
    """Observe annual calls without substituting an isolated one-day executable."""

    def one(c, day):
        new, (daily, _, _, _, _) = phase_scan.advance(site, c, params, day)
        return new, (daily, c, new)

    return jax.lax.scan(one, state, days)[1]


def inside(site, state, air):
    col = state.column

    def one(c, row):
        new, (_, ledger, _, _, _) = phase_scan.interval(site, col.plant, col.inundation, c, row, observe=False)
        return new, (ledger.soil, ledger.canopy, ledger.evaporation, ledger.energy)

    return jax.lax.scan(one, (col.fast, state.liquid), air)[1]


def compare(site, params, state, days, fn):
    v = transition.warm_origin(state)
    e0, (_, d0) = fn(old.integrate, site, state, params, days)
    e1, (_, (d1, _, _, _, _)) = fn(phase_scan.integrate, site, v, params, days)
    f0, f1 = first(d0, e0), first(d1, e1)
    count = min(f0["day"] or len(d0.clock), f1["day"] or len(d1.clock))

    def left(d):
        return {k: v[:count] for k, v in pkg.flatten(d).items()}

    return dict(old=f0, candidate=f1, common_days=count, same_input=control.delta(left(d0), left(d1))), d0, d1


def decompose(site, state, air):
    """Return observational terms. Re-evaluate the actual uptake helper on its own inlet for cross-checking."""
    col = state.column

    def one(c, row):
        new, (_, ledger, ice, _, extras) = phase_scan.interval(site, col.plant, col.inundation, c, row, observe=True)
        a, b = c[0].soil, new[0].soil
        flux = extras["transpir"]
        return new, dict(
            ledger=ledger,
            rain=row.precip_rain,
            wet=extras["wet"],
            before=a.store,
            after=b.store,
            entering=a.soil.mc,
            exit=b.soil.mc,
            ae=b.ae,
            potential_in=c[0].humrel,
            transpir=flux,
            sink=transition.water.uptake(a.soil.us, flux),
            ice=ice,
        )

    return jax.lax.scan(one, (col.fast, state.liquid), air)


def terms(site, x, k):
    """An independent summation of measured changes in storage, canopy and outflows in mm/step."""
    a = jax.tree.map(lambda z: z[k], x)
    weights = np.asarray(transition.water.weights(site.water.dz))
    c = a["ledger"]
    storage = math.fsum(weights * (a["exit"] - a["entering"]))
    ground = math.fsum((a["before"], -a["after"], a["rain"], -a["wet"]))
    uptake = math.fsum(a["sink"])
    total = math.fsum((storage, -ground, a["ae"], uptake, c.runoff, c.drainage))
    return dict(
        entering=a["entering"].tolist(),
        exit=a["exit"].tolist(),
        storage_weights=weights.tolist(),
        layer_sink=a["sink"].tolist(),
        delta_storage=storage,
        ground=ground,
        evaporation=float(a["ae"]),
        sink=uptake,
        transpiration=float(a["transpir"]),
        humrel=float(a["potential_in"]),
        runoff=float(c.runoff),
        drain=float(c.drainage),
        from_terms=total,
        model=float(c.soil),
        difference=float(total - c.soil),
        simultaneous_above_limit=bool(abs(total) >= LIMITS["soil"]),
    )


def single(case, info, fn):
    prior, days, key, pin = case.failed_year()
    site, params = case.start["site"], case.start["params"]
    result, base, candidate = compare(site, params, prior, days, fn)
    checked = result["old"]
    n = info["doy"]
    verify(
        checked["day"] == n and checked["through"] == info["clock"] and checked["peak"] == info["residual"],
        "D9 reproduction",
    )
    result.update(
        previous=key,
        prior_pin=pin,
        balance=BALANCES[case.site],
        inputs=case.pins["input"],
        failure=info["failure"],
        year=info["year"],
    )
    error, (d, starts) = fn(observe, site, prior, params, days)

    def prefix(x):
        return {k: v[:n] for k, v in pkg.flatten(x).items()}

    result["observer"] = control.delta(prefix(base), prefix(d))
    if result["observer"]["bits_different"] or error != ERROR:
        result["day_evidence"] = "observer_not_identical"
        return result
    morning = jax.tree.map(lambda x: x[n - 1], starts)
    block = jax.tree.map(lambda x: x[n - 1 : n], days)
    verify(int(morning.clock) == info["clock"] - 48 and not block.new_year[0], "not an ordinary morning")
    local, d0, d1 = compare(site, params, morning, block, fn)
    local["control"] = control.delta({k: v[n - 1 : n] for k, v in pkg.flatten(base).items()}, pkg.flatten(d0))
    result["day"] = local
    local["unified_control"] = control.delta(
        {k: v[n - 1 : n] for k, v in pkg.flatten(candidate).items()}, pkg.flatten(d1)
    )
    if result["candidate"] != checked:
        return result
    # Require a fresh, bit-exact annual observer on the candidate itself. A one-day
    # trace can change a carbon reduction. It is never the authority for this clock.
    error, (observed, entries, exits) = fn(candidate_entries, site, transition.warm_origin(prior), params, days)
    annual = result["annual_trace"] = dict(control=control.delta(prefix(candidate), prefix(observed)))
    if error != ERROR or annual["control"]["bits_different"]:
        return result
    inlet, end = jax.tree.map(lambda x: x[n - 1], (entries, exits))
    verify(int(inlet.clock) == int(morning.clock) and int(end.clock) == info["clock"], "annual inlet")
    annual["dawn_delta"] = control.delta(pkg.flatten(transition.warm_origin(morning)), pkg.flatten(inlet))
    air = jax.tree.map(lambda x: x[0], block.air)
    error, traces = fn(inside, site, inlet, air)
    verify(error is None, "failed exchange")
    values = np.column_stack(traces)
    peaks = abs(values).max(axis=0)
    annual["trace_peak_equal"] = bool(np.array_equal(peaks, [checked["peak"][k] for k in LIMITS]))
    positive = np.flatnonzero(abs(values[:, 0]) >= LIMITS["soil"])
    err, ((last, liquid), extra) = fn(decompose, site, inlet, air)
    verify(err is None, "failed water observer")
    obs = np.column_stack([getattr(extra["ledger"], name) for name in LIMITS])
    annual["flux_control"] = control.delta(dict(residual=values), dict(residual=obs))

    def terminal(f, v, i):
        return pkg.flatten(dict(fast=f, liquid=v, frozen=i))

    annual["exit_control"] = control.delta(
        terminal(end.column.fast, end.liquid, end.frozen), terminal(last, liquid, extra["ice"][-1])
    )
    if (
        annual["trace_peak_equal"]
        and len(positive)
        and not annual["flux_control"]["bits_different"]
        and not annual["exit_control"]["bits_different"]
    ):
        k = int(positive[0])
        annual.update(
            first_step=k + 1,
            first_clock=int(inlet.clock) + k + 1,
            residual=float(values[k, 0]),
            above_limit_steps=(positive + 1).tolist(),
            first_terms=terms(site, extra, k),
        )
    return result


def run(args, r):
    db, ledger = registry.check_source(args, r)
    r.update(diagnostic=True, coverage="old_warm_entry_only", room=native.budget(), sites={}, builds={})
    cache = {}

    def apply(f, *a):
        name = f.__module__ + "." + f.__name__ + "-" + str(len(a[-1].end_clock) if hasattr(a[-1], "end_clock") else 48)
        x = jax.device_put(a)
        if name not in cache:
            cache[name], r["builds"][name] = compact_run.compile_checked(f, *x)
        error, data = jax.block_until_ready(cache[name](*x))
        return error.get(), jax.device_get(data)

    for s in BALANCES:
        case, info = original(db, s, ledger)
        result = single(case, info, apply)
        r["sites"][s] = result
        print(s, result["old"], result["candidate"], result.get("annual_trace", {}).get("first_step"), flush=True)
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)
