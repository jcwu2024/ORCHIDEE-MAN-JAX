"""Uninstrumented legacy production call against the event locator and same-dawn unified exchange.

After a checkify failure no state is usable. Only diagnostic comparisons through the
first rejection are made, with the last day's half-hours cut at the failed exchange.
"""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, transition
from . import census, locate, mechanism, source


def compare(ref, other):
    check = pairs.state_score(ref, other)
    different = {}
    beyond = {}
    for k, x in ref.items():
        d = np.abs(other[k] - x)

        def hit(mask):
            steps = np.flatnonzero(mask.reshape((len(d), -1)).any(axis=1))
            return int(steps[0]) + 1 if len(steps) else None

        different[k] = hit(d != 0)
        beyond[k] = hit(d > 1e-8 + 1e-10 * np.abs(x))
    return dict(score=check, first_different=different, first_beyond=beyond)


def changed_days(a, b):
    """Keep every observed prefix discrepancy, including the signs of exact zeros."""
    out = {}
    for key, x in a.items():
        y = b[key]
        mask = x != y
        if x.dtype.kind == "f":
            mask = mask | (np.signbit(x) != np.signbit(y))
        for j in np.flatnonzero(mask.reshape(len(x), -1).any(axis=1)):
            stamp = str(int(a["clock"][j]))
            row = out.setdefault(stamp, {})
            row[key] = dict(plain=x[j].tolist(), observed=y[j].tolist())
            if key in ("carbon.limit_n", "carbon.limit_w", "carbon.resource"):
                row["limitation"] = [
                    [float(values["carbon." + k][j]) for k in ("limit_w", "limit_n", "resource")] for values in (a, b)
                ]
    return out


def direct_event(call, initial, days, saved, normal, met, i, error):
    """Independently cut the original scan. Require the unobserved prefix, inlet and event to be bit exact."""
    changes = {}
    if i:
        prefix = jax.tree.map(lambda x: x[:i], days)
        problem, (state, temp) = call("plain", compact_model.integrate, initial, prefix)
        verify(problem is None, "unobserved prefix already failed")
        changes["previous_days"] = control.delta(pkg.flatten(jax.tree.map(lambda x: x[:i], normal)), pkg.flatten(temp))
    else:
        state = initial
    changes["entry"] = control.delta(pkg.flatten(state), pkg.flatten(saved))
    problem, (_, day) = call("plain", compact_model.integrate, state, met)
    verify(problem == error, "different event on original prefix")
    changes["event"] = control.delta(pkg.flatten(jax.tree.map(lambda x: x[i : i + 1], normal)), pkg.flatten(day))
    return changes, state


def plain_day(daily, reason, i):
    """Locate the day in the original, untouched integrate result even if the parallel observer changed a value."""
    heat = daily.ledger.heat_min[: i + 1] <= transition.th.ZERO_CELSIUS + transition.th.FR_DT / 2
    plant = ~daily.carbon.valid[: i + 1]
    hit = np.flatnonzero(heat | plant)
    verify(
        len(hit) == 1 and hit[0] == i and reason == (locate.HEAT if heat[i] else locate.PLANT), "unobserved failure day"
    )
    return int(daily.clock[i])


def one(db, folder, s, row, builds, cache):
    case = source.Input(db, s)
    saved, recorded = mechanism.observation(folder, case, row)
    initial, days, _, pin = case.failed_year()
    i = row["day"] - 1 - int(row["year"] == 1961)
    through = row["step"]
    verify(pin == row["source_restart"] and int(days.end_clock[i]) == row["entry_clock"] + 48, "weather and boundary")
    site = case.start["site"]
    params = case.start["params"]

    def call(key, fun, previous, met):
        static = case.weather["njsc"] == 2
        name = f"{key}-{len(met.end_clock)}-{int(static)}"
        values = jax.device_put((site, previous, params, met))
        if name not in cache:
            cache[name], builds[name] = compact_run.compile_checked(physical.bind2(fun) if static else fun, *values)
        err, value = jax.block_until_ready(cache[name](*values))
        return err.get(), jax.device_get(value)

    e1, (_, normal) = call("plain", compact_model.integrate, initial, days)
    e2, (watched, old, f, ptn, surface, *_) = call("locate", locate.trace, initial, days)
    verify(e1 == e2 == case.bad["reason"] == row["checked_zero"], "legacy domain reason")
    closing = plain_day(normal, row["reason"], i)
    verify(closing == row["entry_clock"] + 48, "unobserved source day")

    def before(daily):
        return pkg.flatten(jax.tree.map(lambda x: x[: i + 1], daily))

    ref, seen = before(normal), before(watched)
    zero = control.delta(ref, seen)
    entry = control.delta(pkg.flatten(saved), pkg.flatten(jax.tree.map(lambda x: x[i], old)))
    verify(not entry["bits_different"], "can no longer reproduce locator inlet")
    differences = changed_days(ref, seen) if zero["bits_different"] else {}
    # Do not certify a non-identical prefix. Recreate the unobserved prefix, state
    # and actual failed day separately, retaining both outcomes in the report.
    event = control.delta({k: x[-1:] for k, x in ref.items()}, {k: x[-1:] for k, x in seen.items()})
    verify(not event["bits_different"], "locator changed the event")
    force = jax.tree.map(lambda x: x[i], f)
    if recorded is not None:
        verify(control.delta(pkg.flatten(force), pkg.flatten(recorded))["bits_different"] == 0, "plant forcing")
    met = jax.tree.map(lambda x: x[i : i + 1], days)

    def observed(state):
        return call("observe", partial(phase_scan.integrate, observe=True), transition.warm_origin(state), met)

    e3, (final, (daily, _, _, detail, _)) = observed(saved)
    independent = {}
    sensitivity = {}
    if differences:
        independent, unobserved = direct_event(call, initial, days, saved, normal, met, i, e1)
        # Do not reclassify this run as a passing prefix or an identical inlet.
        # Record the response to each measured entry separately. No outputs feed back.
        problem, (end, (candidate, _, _, additional, _)) = observed(unobserved)
        sensitivity = dict(
            error=problem,
            daily=control.delta(pkg.flatten(daily), pkg.flatten(candidate)),
            exchanges=control.delta(detail, additional),
            end=control.delta(pkg.flatten(final), pkg.flatten(end)),
            plain_entry={
                k: x.tolist() for k, x in pkg.flatten(unobserved).items() if k in independent["entry"]["changed"]
            },
            watched_entry={
                k: x.tolist() for k, x in pkg.flatten(saved).items() if k in independent["entry"]["changed"]
            },
        )
    old_values = dict(
        temperature=ptn[i, :, 0, :, 1],
        bare_temperature=ptn[i, :, 0, :, 0],
        surface=surface[i],
        gpp=force.gpp,
        growth=force.vegstress,
        stempdiag=force.stempdiag,
        shumdiag=force.shumdiag,
    )
    checked = compare({k: v[:through] for k, v in old_values.items()}, {k: detail[k][0, :through] for k in old_values})
    active = detail["active"][0, :through]
    light = met.air.swdown[0, :through]
    humid = detail["humrel"][0, :through]
    g = detail["gpp"][0, :through]
    negative = np.flatnonzero(g < 0)
    return dict(
        identity=case.identity,
        clock=row["clock"],
        legacy=e1,
        error=e3,
        step=through,
        prefix_control=zero,
        prefix_exact=not bool(zero["bits_different"]),
        changed_days=differences,
        direct_cut=independent,
        direct_exact=not any(x["bits_different"] for x in independent.values()) if independent else None,
        local_response=sensitivity,
        plain_close=closing,
        event_control=event,
        entry_control=entry,
        exchanges=checked,
        legacy_trigger_gpp=float(normal.obs[i, 0]) if row["kind"] != "transition" else None,
        unified_balance=float(daily.carbon.balance[0]),
        active_steps=int(active.sum()),
        lai=float(saved.plant.lai),
        daylight=int((light > 1e-8).sum()),
        dry_daylight=int(((light > 1e-8) & (humid <= 1e-8)).sum()),
        negative=[
            dict(
                step=int(k + 1),
                gpp=float(g[k]),
                shortwave=float(light[k]),
                humrel=float(humid[k]),
                assimilate=bool(active[k]),
            )
            for k in negative
        ],
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    folder, rows = mechanism.legacy(db, ["legacy-01", census.LOCAL["legacy-01"]])
    after = store.sealed(args.root / source.OUT / "after-01", census.LOCAL["after-01"])[0]
    record.update(usable_for_restart=False, builds={}, matched=census.LOCAL["after-01"])
    cache = {}
    for s, row in rows.items():
        r = one(db, folder, s, row, record["builds"], cache)
        physical_row = after["sites"][s]
        verify(
            physical_row["identity"] == r["identity"]
            and r["error"] == physical_row["error"]
            and r["unified_balance"] == physical_row["balance"],
            "different local rerun",
        )
        record["sites"][s] = r
        print(
            s,
            r["prefix_control"]["bits_different"],
            r["event_control"]["bits_different"],
            r["exchanges"]["score"]["beyond"],
            r["active_steps"],
            r["dry_daylight"],
            flush=True,
        )
    record["nonidentical_prefixes"] = [s for s, x in record["sites"].items() if not x["prefix_exact"]]
    record["nonidentical_cuts"] = [s for s, x in record["sites"].items() if x["direct_exact"] is False]
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)
