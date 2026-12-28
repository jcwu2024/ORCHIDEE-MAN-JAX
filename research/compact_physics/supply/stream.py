"""One cold clock and three independent observation modes. No reference is passed into the integrator."""

from functools import partial
from time import perf_counter, process_time

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, expand_signed
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, phase_scan, phase_window, transition
from .. import phase_long as base
from ..atlas import forward
from ..readiness.windows import cut
from . import observe


def timer():
    return perf_counter(), process_time()


def duration(row):
    return dict(
        build={
            unit: sum(part[key][unit] for part in row["builds"].values() for key in ("lower", "compile"))
            for unit in ("wall_s", "cpu_s")
        },
        execute={unit: sum(c[unit] for c in row["calls"]) for unit in ("wall_s", "cpu_s")},
    )


def compare(home, runs, years):
    """The first check separates plain vs 54 from 54 vs 54 + side table."""
    if years == 50:
        return base.control_checks(home, runs)
    checks = {}
    for key in sorted(runs["plain"]["files"]):
        baseline = base.read(home / "plain", runs["plain"], key)
        measured = base.read(home / "labels", runs["labels"], key)
        checks[key] = control.delta(baseline, measured)
    verify(years == 2 and len(checks) == 7, "short control inventory")
    ref = base.read(home / "plain", runs["plain"], "daily")
    block = base.read(home / "labels", runs["labels"], "labels-1962")
    checks["labels-1962"] = control.delta(ref, {k: block[k] for k in ref})
    return dict(detail=checks, **control.summary(checks))


def annual(folder, start, days, n, mode, r, labels):
    """Pilot uses the 1/364/365 checked kernels. Full 50-year controls use phase_long.produce unchanged.
    The third pass saves checkpoints and the side table, without duplicating the 54-label mother.
    """
    verify(n in (2, 50) and len(days.end_clock) == 365 * n and mode in ("plain", "labels", "supply"), "diagnostic span")
    side = mode == "supply"
    trace = mode != "plain"
    verify(n == 2 or side, "use phase_long for both full controls")
    folder.mkdir()
    initial = transition.warm_origin(start["column"])
    amount = float(start["seed"][:12].sum())
    verify(int(initial.clock) == 0 and amount == r["amount"], "cold origin")
    begin = timer()
    site, state, params, seed, driver = jax.block_until_ready(
        jax.device_put((start["site"], initial, start["params"], start["seed"], days))
    )
    r.update(files={}, years={}, labels=trace, entry=store.elapsed(begin), observed={}, blocks={})
    invoke = physical.Kernels(r)
    delta = {}

    def keep(name, arrays):
        if side:
            expected = base.read(folder.parent / "labels", labels, name)
            delta[name] = control.delta(expected, arrays)
            verify(not delta[name]["bits_different"], "changed checkpoint " + name)
        return base.write_read(folder, name, arrays, r["files"])

    one = jax.tree.map(lambda x: x[0], driver)
    state, (daily, stats, boundary, extra, first) = invoke(
        "first", observe.captured if side else partial(phase_scan.first, labels=trace), (site, state, params, seed, one)
    )
    after = jax.device_get(state)
    fast, liquid, ice = first
    keep("step1", pkg.flatten(dict(fast=fast, liquid=liquid, frozen=ice)))
    keep("day1", pkg.flatten(after))
    parts = [jax.tree.map(lambda x: np.asarray(x)[None], (daily, stats, boundary, extra))]
    history, group, block = [], [], None
    for i, year in enumerate(store.YEARS[:n]):
        key = str(year)
        lo, hi = max(1, i * 365), (i + 1) * 365
        verify(int(state.clock) == 48 * lo, "nonconsecutive year")
        before = jax.device_get(state)
        state, (series, summary, edges, extra, _) = invoke(
            str(hi - lo),
            observe.captured if side else partial(phase_scan.integrate, labels=trace),
            (site, state, params, cut(driver, lo, hi)),
        )
        end, part = jax.device_get((state, (series, summary, edges, extra)))
        check = compact_run.audit(pkg.flatten(part[0]), before.column, end.column, int(i == 0), year)
        parts.append(part)
        daily, stats, edge, aux = base.combine(parts)
        parts = []
        fields = pkg.flatten(daily)
        verify(len(fields) == 33, "daily columns")
        np.testing.assert_array_equal(fields["clock"], 48 * np.arange(365 * i + 1, hi + 1))
        domain.phase_extent(fields["ledger.heat_min"], end.column.fast.thermal.ptn, end.frozen, year)
        history.append(fields)
        restored = base.restore(keep(key, pkg.flatten(end)), hi * 48)
        if trace:
            state = jax.device_put(restored)
        keep(
            "jan-" + key,
            {k: edge[k][0] for k in ("liquid", "frozen", "store", "us", "next_humrel", "next_qsurf", "carbon")},
        )
        r["years"][key] = dict(
            summary=phase_window.summarize(stats),
            closure=check["closure"],
            bare=float(1 - edge["veget"][-1]),
            first=int(fields["clock"][0]),
            last=int(end.clock),
        )
        if side:
            z = {**fields, **base.split(edge)}
            if block is None:
                block = base.read(
                    folder.parent / "labels", labels, "labels-" + str(1962 if n == 2 else 1965 + 5 * (i // 5))
                )
            offset = i % 5 * 365
            delta["labels-" + key] = control.delta({k: v[offset : offset + 365] for k, v in block.items()}, z)
            verify(len(z) == 54 and not delta["labels-" + key]["bits_different"], "changed label readout " + key)
            if i % 5 == 4:
                block = None
            met = days.air.precip_rain[i * 365 : hi]
            checks = observe.audit(aux, z, start["site"], initial.column if i == 0 else before.column, met)
            t = timer()
            stored = base.write_read(folder, "flux-" + key, {k: aux[k] for k in observe.SIDE}, r["files"])
            checks.update(
                readback=observe.side(stored, z),
                write_read=store.elapsed(t),
                compressed=(folder / f"flux-{key}.npz").stat().st_size,
            )
            r["observed"][key] = checks
        elif trace:
            group.append({**fields, **base.split(edge)})
        if i < 2 or year % 5 == 0:
            print(mode, year, int(end.clock), r["calls"][-1]["wall_s"], flush=True)
    daily = keep("daily", base.combine(history))
    r["audit"] = cold.audit("physical", daily, after.column, end.column, amount)
    if side:
        r["unchanged"] = dict(detail=delta, **control.summary(delta))
    elif trace:
        fields = base.write_read(folder, "labels-1962", base.combine(group), r["files"])
        verify(len(fields) == 54, "pilot labels")
        proof = origin.audit(fields, days.end_clock, initial.column, after.column, end.column, start["seed"])
        r["blocks"]["1962"] = dict(closure=proof["closure"], last_clock=proof["last_clock"])
    verify(int(state.clock) == n * 17520, "incomplete run")
    r["runtime"] = dict(total=store.elapsed(begin), **duration(r))


def signed(labels, start, days):
    p = start["params"]
    report = expand_signed.audit(
        labels, start["seed"], p[3], air=days.air.temp_air, slope=p[1], weights=start["site"].geometry.root_weights
    )
    verify(report["closed"] and not report["invalid"]["days"] and report["full_demand"], "signed carbon")
    return report


def produce(home, report, case, days):
    n, start = case.years, case.start
    home.mkdir()
    report.update(first_clock=1, last_clock=n * 17520, training_ready=False, diagnostic=True, arm="base", runs={})

    def mode(key):
        r = report["runs"][key] = dict(njsc=case.weather["njsc"], amount=case.weather["seed_gC"])
        annual(home / key, start, days, n, key, r, report["runs"].get("labels"))

    if n == 50:
        base.produce(home, report, case, start, days)
        report["signed"] = forward.signed(home, report, start, days)
        verify(report["signed"]["passed"] and report["signed"]["days"] == 18250, "50y signed ledger")
        for r in report["runs"].values():
            r["runtime"] = duration(r)
    else:
        mode("plain")
        mode("labels")
        report["control"] = compare(home, report["runs"], n)
        report["signed"] = signed(base.read(home / "labels", report["runs"]["labels"], "labels-1962"), start, days)
    verify(not report["control"]["bits_different"], "54-field observation changed trajectory")
    mode("supply")
    runs = report["runs"]
    for key, r in runs.items():
        verify(
            [v["clock"] for v in r["calls"]] == [48] + list(range(17520, n * 17520 + 1, 17520))
            and [v["kernel"] for v in r["calls"]] == ["first", "364"] + ["365"] * (n - 1)
            and r["labels"] == (key != "plain")
            and r["amount"] == case.weather["seed_gC"],
            "kernel contract",
        )
    verify(not runs["supply"]["unchanged"]["bits_different"], "supply instrumentation")
    # The original 50-year verifier has an exact file inventory; supply has a separate folder.
    verify(report["control"] == compare(home, runs, n), "changed controls")
