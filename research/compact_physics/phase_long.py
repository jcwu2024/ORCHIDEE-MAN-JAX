"""Independent 1961–2010 Compact phase runs, with and without label readout.

Both runs start independently from the same authenticated input. No native packet or daily
target is visible to either scan. Only the separate pair audit can admit it.
"""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_run as blocks
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import domain, experiment, phase_scan, phase_window, scope, transition


def restore(fields, clock):
    state = transition.Phase(**pkg.rebuild(fields))
    verify(int(state.clock) == clock and clock % 48 == 0, "phase restart time")
    mc = state.column.fast.soil.soil.mc
    liq, ice = state.liquid, state.frozen
    verify(
        mc.shape == liq.shape == ice.shape == (11,)
        and mc.dtype == liq.dtype == ice.dtype == np.float64
        and (liq > 0).all()
        and (liq <= mc).all()
        and (ice >= 0).all()
        and (ice <= 1).all(),
        "phase restart profiles",
    )
    verify(control.delta(fields, pkg.flatten(state))["bits_different"] == 0, "restart decode")
    return state


def combine(parts):
    return jax.tree.map(lambda *xs: np.concatenate(xs), *parts)


def write_read(folder, key, data, files):
    path = folder / (key + ".npz")
    verify(key not in files and not path.exists(), "duplicate payload")
    files[key] = store.saved(path, data)
    fields = pkg.read_npz(path, files[key])
    verify(control.delta(data, fields)["bits_different"] == 0, "phase write/read")
    return fields


def split(boundary):
    return {k: v for k, v in boundary.items() if k not in ("liquid", "frozen")}


def simulate(folder, start, days, row, *, labels):
    folder.mkdir()
    init = transition.warm_origin(start["column"])
    amount = float(start["seed"][:12].sum())
    verify(int(init.clock) == 0 and len(days.end_clock) == 18250 and row["amount"] == amount, "cold series")
    site, state, params, seed, days = jax.block_until_ready(
        jax.device_put((start["site"], init, start["params"], start["seed"], days))
    )
    invoke = physical.Kernels(row)
    files = row["files"] = {}
    row.update(years={}, blocks={}, labels=labels)
    day = jax.tree.map(lambda x: x[0], days)
    state, (daily, stats, boundary, _, step) = invoke(
        "first", partial(phase_scan.first, labels=labels), (site, state, params, seed, day)
    )
    first = jax.device_get(state)
    fast, liq, ice = step
    write_read(folder, "step1", pkg.flatten(dict(fast=fast, liquid=liq, frozen=ice)), files)
    write_read(folder, "day1", pkg.flatten(first), files)
    annual = [jax.tree.map(lambda x: np.asarray(x)[None], (daily, stats, boundary))]
    history, group, before = [], [], init
    for i, year in enumerate(store.YEARS):
        key = str(year)
        row["active"] = year
        lo, hi = max(i * 365, 1), (i + 1) * 365
        verify(int(state.clock) == 48 * lo, "previous clock")
        segment = jax.tree.map(lambda a: a[lo:hi], days)
        old = jax.device_get(state)
        state, (series, stat, edges, _, _) = invoke(
            str(hi - lo), partial(phase_scan.integrate, labels=labels), (site, state, params, segment)
        )
        end, part = jax.device_get((state, (series, stat, edges)))
        check = compact_run.audit(pkg.flatten(part[0]), old.column, end.column, int(i == 0), year)
        annual.append(part)
        daily, stats, edge = combine(annual)
        annual = []
        fields = pkg.flatten(daily)
        verify(len(fields) == 33 and len(fields["clock"]) == 365, "daily schema")
        np.testing.assert_array_equal(fields["clock"], 17520 * i + 48 * np.arange(1, 366))
        domain.phase_extent(fields["ledger.heat_min"], end.column.fast.thermal.ptn, end.frozen, year)
        history.append(fields)
        # Save before comparing any native data. Test a disk restart at every
        # year in the observed run against a continuous, in-memory control.
        archive = write_read(folder, key, pkg.flatten(end), files)
        restored = restore(archive, hi * 48)
        if labels:
            state = jax.device_put(restored)
        dawn = {
            k: v[0]
            for k, v in edge.items()
            if k in ("liquid", "frozen", "store", "us", "next_humrel", "next_qsurf", "carbon")
        }
        write_read(folder, "jan-" + key, dawn, files)
        row["years"][key] = dict(
            summary=phase_window.summarize(stats),
            closure=check["closure"],
            min_K=float(fields["ledger.heat_min"].min()),
            first_clock=int(fields["clock"][0]),
            last_clock=int(end.clock),
            bare=float(1 - edge["veget"][-1]),
        )
        if labels:
            group.append({**fields, **split(edge)})
            if year in store.ENDS:
                block = write_read(folder, "labels-" + key, combine(group), files)
                checks = blocks.check_block(
                    block,
                    before.column,
                    end.column,
                    first.column if i == 4 else None,
                    start["seed"],
                    dict(before=int(before.clock), after=hi * 48, first=year - 4),
                )
                row["blocks"][key] = checks
                group, before = [], end
                del block
        if year <= 1962 or year % 5 == 0:
            print(
                "readout" if labels else "control",
                year,
                fields["obs"][-1, 2:4],
                row["years"][key]["summary"]["hydro_steps"],
                row["calls"][-1]["wall_s"],
                flush=True,
            )
    del row["active"]
    daily = write_read(folder, "daily", combine(history), files)
    row["audit"] = cold.audit("physical", daily, first.column, end.column, amount)
    verify(
        row["audit"]["last_clock"] == 876000 and not group and len(row["blocks"]) == (10 if labels else 0), "open loop"
    )
    for name in ("cpu_s", "wall_s"):
        row["simulate_" + name] = sum(v[name] for v in row["calls"])
        row["build_" + name] = sum(v[k][name] for v in row["builds"].values() for k in ("lower", "compile"))


def read(folder, row, key):
    return pkg.read_npz(folder / (key + ".npz"), row["files"][key])


def control_checks(folder, runs):
    """Re-read both halves, including 50 cold-profile checkpoints and every label block."""
    main, trace = runs["plain"], runs["labels"]
    common = {"step1", "day1", "daily", *map(str, store.YEARS), *("jan-" + str(y) for y in store.YEARS)}
    verify(
        set(main["files"]) == common and set(trace["files"]) == common | {"labels-" + str(y) for y in store.ENDS},
        "run inventory",
    )
    checks = {}
    for key in sorted(common):
        ref = read(folder / "plain", main, key)
        observed = read(folder / "labels", trace, key)
        checks[key] = control.delta(ref, observed)
    ref = read(folder / "plain", main, "daily")
    for i, y in enumerate(store.ENDS):
        lab = read(folder / "labels", trace, "labels-" + str(y))
        verify(len(lab) == 54, "complete label block")
        checks["labels-" + str(y)] = control.delta(
            {k: v[1825 * i : 1825 * (i + 1)] for k, v in ref.items()}, {k: lab[k] for k in ref}
        )
    return dict(detail=checks, **control.summary(checks))


def produce(folder, record, case, start, days):
    """Same physical scan from clock zero with and without observing labels."""
    verify(record["first_clock"] == 1, "cold origin")
    record["runs"] = {}
    for mode in ("plain", "labels"):
        row = record["runs"][mode] = dict(njsc=case.weather["njsc"], amount=case.weather["seed_gC"])
        simulate(folder / mode, start, days, row, labels=mode == "labels")
    record["control"] = control_checks(folder, record["runs"])
    print("readout control", record["control"]["bits_different"], record["control"]["max_abs"], flush=True)


def run(args, record):
    case, start, days = phase_window.prepare(args.root, args.case, record, last=2010)
    events, record["weather"] = case.forcing()
    verify(not events, "snow or cold forcing: requires whole-site native")
    produce(args.output, record, case, start, days)


if __name__ == "__main__":
    experiment.execute(run, cases=scope.PANEL)
