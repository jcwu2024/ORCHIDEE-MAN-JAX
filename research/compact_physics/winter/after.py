"""Bounded follow-up of 249 columns. Only their own verified state is read."""

import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import activity, domain, phase_scan
from ..supply.quota import RT
from . import column

PRIOR = "e6a3cd2c3a18158cfd6b92e546327f14839e2a58"
SOURCE = RT / "outputs/research/compact-winter-99dea913"
CASES = ("natural", "cross", "plus")
REPEAT = "b02413aaaf7665dad47ce88e46c9b07828116a68"
REPEAT_PIN = "6ff388ce0ff63de2c19590a73d78586545880025cacddeaa6ca3a3ef3687bc93"
END = 18250


def bind(previous, current):
    """Run manifests differ only by the longer authenticated weather series."""
    m = previous["input"]
    name = m["name"]
    n = len(m["weather"])
    verify(
        name in (*CASES, "repeat")
        and m["site"] == "249.0-113.0"
        and previous["arm"] == name
        and previous["code"] == (REPEAT if name == "repeat" else PRIOR)
        and previous["finished"]
        and previous["ctrl_exact"]
        and not previous["release"],
        "ineligible prefix",
    )
    verify(
        n == (31 if name == "plus" else 2)
        and len(current["weather"]) == 50
        and [w["year"] for w in current["weather"]] == list(range(1961, 2011))
        and dict(current, weather=current["weather"][:n]) == m,
        "incompatible forcing or origin",
    )
    return column.WINDOWS[name][0]


def prefix(base, case, log):
    name = "repeat-02" if case == "repeat" else "column-" + case
    root = base / name
    verify(root.resolve() == root and case in (*CASES, "repeat"), "prefix path")
    pin = REPEAT_PIN if case == "repeat" else json.loads(Path(__file__).with_name("PARENTS.json").read_bytes())[case]
    raw = (root / "run.json").read_bytes()
    verify(sha(raw) == (root / "receipt").read_text().strip() == pin, "unsealed prefix")
    record = json.loads(raw)
    verify(record["arm"] == case and record["folder"] == str(root), "different experiment")
    n = bind(record, log["input"])
    verify(n * 48 == record["audit"]["last_clock"] and record["audit"]["days"] == n, "prefix clock")
    log["prefix"] = dict(label=name, sha=pin, days=n, revision=record["code"])

    def read(key):
        path = root / (key + ".npz")
        verify(path.resolve() == path, "prefix file")
        return pkg.read_npz(path, record["files"][key])

    return n, read


def suffix(n, stop):
    """Same year-aligned 28-day and 1-day blocks as the cold run."""
    steps = [(a, b) for a, b, _ in column.checkpoints(0, 0, stop) if a >= n]
    verify(steps and steps[0][0] == n and steps[-1][1] == stop and stop <= END, "suffix span")
    return steps


def exact(log, key, reference, new):
    delta = control.delta(reference, new)
    log.setdefault("exact", {})[key] = delta
    verify(not delta["bits_different"], "replay changed " + key)


def row(fields, index):
    return {k: np.asarray(a[index]) for k, a in fields.items()}


def decembers(fields, n):
    """Decode the sealed early Decembers once. No cross-engine restoration."""
    group = {}
    for path, array in fields.items():
        y, name = path.split(".", 1)
        group.setdefault(y, {})[name] = array
    keys = [f"y{1961 + i}" for i in range(n // 365)]
    verify(set(group) == set(keys), "wrong prefix years")
    return [group[k] for k in keys]


def january(integrate, first, prior, history, starts, days, log):
    """Replay each first day in isolation, compare it with the continuing run.

    The source for every December is this arm alone. This auxiliary run
    cannot overwrite a trajectory. Only the supplementary January profile
    is affected if a differently shaped executable changes a bit.
    """
    dawn = [pkg.flatten(first)]
    score = log["january_controls"] = {}
    for i, fields in enumerate(prior + history, 1):
        lo = i * 365
        if lo >= len(days["obs"]):
            break
        state = activity.restore(fields, lo * 48, first)
        z, day, _, edge = integrate(jax.device_put(state), lo, lo + 1)
        actual = row(pkg.flatten(day), 0)
        expected = row(days, lo)
        if i > len(prior):
            actual.update(row(pkg.flatten(edge), 0))
            expected.update(starts[i - len(prior) - 1])
        score[str(1961 + i)] = control.delta(expected, actual)
        dawn.append(pkg.flatten(z))
    verify(len(dawn) == (len(days["obs"]) - 1) // 365 + 1, "January span")
    log["january_exact"] = all(not z["bits_different"] for z in score.values())
    return dawn


def extend(folder, start, days, log, *, pilot):
    """Recreate day 1 and the final saved 28-day block, never the intervening years."""
    name = log["input"]["name"]
    n, read = prefix(folder.parent if name == "repeat" else SOURCE, name, log)
    end_day = 2 * 365 + 28 if pilot else END
    verify(not pilot or name == "natural", "pilot case")
    verify(len(days.end_clock) == END and np.all(days.precip_snow == 0), "expected 50 snow-free years")
    log["original_forcing"] = [
        asdict(e)
        for e in domain.forcing_events(
            days.end_clock[:, None] - 47 + np.arange(48), days.air.temp_air, days.precip_snow
        )
    ]
    site = start["site"]._replace(snow=dict(start["site"].snow, optics=start["optics"]))
    invoke = physical.Kernels(log.setdefault("compact", dict(njsc=int(site.heat.njsc[0]))))
    first, daily, (fast, liq, ice) = column.start_arm(invoke, dict(start, site=site), days, legacy=False, capture=True)
    column.save(folder, log, "step1", dict(**pkg.flatten(fast), liquid=liq, frozen=ice))
    prior = read("daily")
    old_days = prior.pop("days")
    amount = float(start["seed"][:12].sum())
    np.testing.assert_array_equal(old_days, cold.ledger(prior, amount))
    exact(log, "origin", {k: v[:1] for k, v in prior.items()}, pkg.flatten(daily))
    state = activity.restore(read("end"), n * 48, first)
    anchor = activity.restore(read(f"before-{n - 28}"), (n - 28) * 48, first)
    site, params = jax.device_put((site, start["params"]))

    def interval(q, lo, hi):
        log["location"] = [lo * 48 + 1, hi * 48]
        args = (site, q, params, jax.device_put(column.subset(days, lo, hi)))
        z, (day, stats, edge, _, _) = invoke("run" + str(hi - lo), phase_scan.integrate, args)
        verify(int(z.clock) == hi * 48, "execution clock")
        return z, day, stats, edge

    end, check, _, _ = interval(jax.device_put(anchor), n - 28, n)
    exact(log, "end", pkg.flatten(state), pkg.flatten(end))
    exact(log, "daily", {k: v[-28:] for k, v in prior.items()}, pkg.flatten(check))
    state = jax.device_put(state)
    checkpoints, history, stats, starts = [], [], [], []
    log.update(original_rejections=[], annual=[], pilot=pilot)
    annual_rows = [prior["ledger.heat_min"][-(n % 365) :]]
    for lo, hi in suffix(n, end_day):
        z, daily, extrema, edge = interval(state, lo, hi)
        if lo % 365 == 0:
            # Fresh annual firstcall from the in-memory state AND the re-read
            # bytes. Only the unobserved in-memory trajectory continues.
            y = 1960 + lo // 365
            starts.append({k: np.asarray(v[0]) for k, v in pkg.flatten(edge).items()})
            if y in (1991, 1995, 2009) or pilot:
                restored = column.restore(folder, log, f"dec-{y}", jax.device_get(state), first)
                again = interval(restored, lo, hi)
                fields = ("end", "daily", "stats", "edge")
                a, b = [pkg.flatten(dict(zip(fields, u, strict=True))) for u in ((z, daily, extrema, edge), again)]
                exact(log, "handoff-" + str(y), a, b)
        state = z
        history.append(pkg.flatten(daily))
        stats.append(pkg.flatten(extrema))
        annual_rows.append(history[-1]["ledger.heat_min"])
        if hi % 365 == 0:
            year = 1960 + hi // 365
            q = jax.device_get(state)
            try:
                domain.phase_extent(np.concatenate(annual_rows), q.column.fast.thermal.ptn, q.frozen, year)
            except domain.OutOfDomain as exc:
                log["original_rejections"].append(asdict(exc.event))
            checkpoints.append(pkg.flatten(q))
            log["annual"].append(year)
            annual_rows.clear()
            print(name, "annual", year, "through", hi, flush=True)

    tail = column.join(history)
    combined = column.join([prior, tail])
    log["audit"] = cold.audit("physical", combined, first.column, jax.device_get(state).column, amount)
    log["ctrl_exact"] = True
    for key, rows in (("dec", checkpoints), ("jan", starts)):
        column.save(folder, log, key, {k: np.stack([v[k] for v in rows]) for k in rows[0]})
    column.save(folder, log, "daily", dict(**tail, days=cold.ledger(combined, amount)[n:]))
    column.save(folder, log, "stats", column.join(stats))
    column.save(folder, log, "end", pkg.flatten(state))
    early = decembers(read("years"), n)
    dawn = january(interval, first, early, checkpoints, starts, combined, log)
    column.save(folder, log, "dawn", {k: np.stack([v[k] for v in dawn]) for k in dawn[0]})
    log["location"] = [n * 48 + 1, end_day * 48]
