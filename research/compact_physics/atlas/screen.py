"""Unpaired, label-free original-parameter domain probes, one train station at a time.

No diagnostic prefix, including a source-boundary failure, can become a restart or a teacher.
The only additional panel is the two named D5 risk controls with frozen original references.
"""

import os
from dataclasses import asdict
from functools import partial
from time import perf_counter, process_time

import jax
import numpy as np
import psutil

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, experiment, phase_long, phase_pair, phase_scan, phase_window, transition
from ..evidence import D6, Frozen, audit
from . import native, source

D5_RISK = ("221.0-087.0", "281.0-089.0")


def legacy_snapshot(case, key, fresh):
    """Both sides carry tile AE. Compare all common components without inventing ice in the legacy state."""
    verify(case.bad and key in case.bad["files"], "missing legacy prefix checkpoint")
    pin = case.bad["files"][key]
    old = pkg.read_npz(case.parent / "physical-01" / (key + ".npz"), pin)
    common = {k: v for k, v in fresh.items() if k not in ("liquid", "frozen")}
    if key == "step1":
        common = {k.removeprefix("fast."): v for k, v in common.items()}
    else:
        verify(int(old["column.clock"]) == int(common["column.clock"]), "prefix clock")
    check = pairs.state_score(old, common)
    return dict(
        pin=pin,
        fields=check["fields"],
        beyond=check["beyond"],
        worst=check["worst"],
        max_scaled=check["max_scaled"],
        failed=check["failed"],
    )


def reference(case, record, year, fields, edge, end, initial, first, step):
    i = year - 1961
    folder = case.paths["native"] / str(year)
    manifest = case.ref["years"]
    previous = manifest[str(year - 1)] if i else "-"
    meta, days, jan, dec = pairs.native_year(folder, year, case.weather, manifest[str(year)], previous, initial)
    if not i:
        fast, liq, ice = step
        record["origin"] = pairs.origin(
            folder, meta, case.weather, dict(step1=pkg.flatten(fast), day1=pkg.flatten(dict(column=first.column))), jan
        )
        ref = pairs.checkpoint(folder, "step1", meta["cold"]["first_half_hour_sha"], 1, 0, meta["njsc"])
        record["step_phase"] = pairs.state_score(phase_pair.profiles(ref), dict(liquid=liq, frozen=ice))
    at = 17520 * i
    pp = pairs.checkpoint(folder, "day1", meta["first_sha"], at + 48, 47, meta["njsc"])
    dd = pairs.checkpoint(folder, "final", meta["final"], at + 17520, 17519, meta["njsc"])
    inlet = pairs.january(jan)
    outputs = {**fields, **edge}
    j = pairs.state_score(inlet, {k: outputs[k][0] for k in inlet})
    projected, ae = pairs.projection(
        dec, audit.carried(pkg.flatten(dict(column=end.column))), float(1 - edge["veget"][-1])
    )
    summary = pairs.state_score(dec, projected)
    phase = [
        pairs.state_score(phase_pair.profiles(pp), {k: edge[k][0] for k in ("liquid", "frozen")}),
        pairs.state_score(phase_pair.profiles(dd), dict(liquid=end.liquid, frozen=end.frozen)),
    ]
    state = record["years"][str(year)]
    state.update(
        january=j,
        state=summary,
        ae=ae,
        phase=phase,
        native=days[-1, 2:4].tolist(),
        rstruct_difference=float(np.max(abs(dec["column.fast.rstruct"] - projected["column.fast.rstruct"]))),
    )
    return days


def station(case, start, days, log, cache, builds, *, paired, cold_observer=None):
    cls = case.weather["njsc"]
    site, params = start["site"], start["params"]
    physical.check_texture(site, cls)
    state = transition.warm_origin(start["column"])
    amount = float(start["seed"][:12].sum())
    verify(
        int(state.clock) == 0 and len(days.end_clock) == 18250 and amount == case.weather["seed_gC"], "unbroken origin"
    )
    log.update(
        years={},
        material=cls,
        identity=case.identity,
        input=case.pins["input"],
        through=1960,
        forward_completed=False,
        reference=case.pins["native"] if paired else None,
    )
    history, oracle = [], []

    def call(key, fn, args):
        name = ("static2-" if cls == 2 else "indexed-") + key
        arg = jax.device_put(args)
        if name not in cache:
            cache[name], builds[name] = compact_run.compile_checked(physical.bind2(fn) if cls == 2 else fn, *arg)
        err, v = jax.block_until_ready(cache[name](*arg))
        return err, jax.device_get(v)

    err, (first, (daily, stats, edge, _, step)) = call(
        "first", phase_scan.first, (site, state, params, start["seed"], jax.tree.map(lambda x: x[0], days))
    )
    err.throw()
    head = jax.tree.map(lambda x: x[None], (daily, stats, edge))
    if not paired:
        log["legacy"] = dict(
            step1=legacy_snapshot(case, "step1", pkg.flatten(dict(fast=step[0]))),
            day1=legacy_snapshot(case, "day1", pkg.flatten(first)),
        )
    state = first
    initial = 0.0
    for i, y in enumerate(store.YEARS):
        free, commit = native.room()
        if i and (free < 16 or commit < 8):
            log.setdefault("pauses", {})[str(y)] = native.budget()
        lo = max(1, i * 365)
        hi = (i + 1) * 365
        verify(int(state.clock) == lo * 48, "annual handoff")
        data = jax.tree.map(lambda x: x[lo:hi], days)
        err, (end, (daily, stats, edge, _, _)) = call(
            str(hi - lo), partial(phase_scan.integrate, labels=False), (site, state, params, data)
        )
        if err.get() is not None:
            if err.get() != "invalid carbon transition (`check` failed)":
                err.throw()
            bad = np.flatnonzero(~daily.carbon.valid)
            verify(len(bad) > 0, "carbon domain")
            k = int(bad[0])
            old = state.column.plant.carbon if not k else edge["carbon"][k - 1]
            new = edge["carbon"][k]
            verify(
                np.isfinite(new).all()
                and (daily.ledger.heat_min[: k + 1] > 273.15).all()
                and old[0] > 1e-8
                and 0 < new[0] <= 1e-8
                and daily.obs[k, 0] == 0
                and abs(daily.carbon.balance[k]) < 1e-8,
                "unclassified carbon boundary",
            )
            log["event"] = dict(
                reason="leaf_floor",
                year=y,
                day=k + 1 + int(not i),
                step=48,
                clock=int(daily.clock[k]),
                before=float(old[0]),
                after=float(new[0]),
                gpp=float(daily.obs[k, 0]),
            )
            return
        check = compact_run.audit(pkg.flatten(daily), state.column, end.column, int(not i), y)
        if not i:
            daily, stats, edge = phase_long.combine((head, (daily, stats, edge)))
        fields = pkg.flatten(daily)
        np.testing.assert_array_equal(fields["clock"], i * 17520 + 48 * np.arange(1, 366))
        try:
            domain.phase_extent(fields["ledger.heat_min"], end.column.fast.thermal.ptn, end.frozen, y)
        except domain.OutOfDomain as exc:
            event = exc.event
            info = asdict(event)
            if event.reason == "soil_at_or_below_zero":
                j = event.details["day"]
                # Recover only this diagnostic. Verify unchanged daily minima before trusting its clock.
                err, (_, (traced, _, _, detail, _)) = call(
                    "trace-" + str(hi - lo), partial(phase_scan.integrate, observe=True), (site, state, params, data)
                )
                err.throw()
                m = np.minimum(detail["temperature"].min(axis=-1), detail["bare_temperature"].min(axis=-1))
                np.testing.assert_array_equal(m.min(axis=1), traced.ledger.heat_min)
                np.testing.assert_array_equal(
                    traced.ledger.heat_min[: j - int(not i)], fields["ledger.heat_min"][int(not i) : j]
                )
                k = int(np.flatnonzero(m.ravel() <= 273.15)[0])
                info.update(clock=lo * 48 + k + 1, step=k % 48 + 1, at_K=float(m.ravel()[k]))
                if cold_observer is not None:
                    # The gate has already rejected this year. No callback result enters the model.
                    cold_observer(lo, k, history, fields, traced, detail)
            log["event"] = info
            return
        log["years"][str(y)] = dict(
            min_K=float(fields["ledger.heat_min"].min()),
            stats=phase_window.summarize(stats),
            closure=check["closure"],
            stocks=fields["obs"][-1, 2:4].tolist(),
        )
        if paired:
            ref = reference(case, log, y, fields, edge, end, initial, first, step)
            oracle.append(ref)
            initial = ref[-1, 6]
        elif y < case.bad["active"]:
            log["legacy"][str(y)] = legacy_snapshot(case, str(y), pkg.flatten(end))
        history.append(fields)
        state = end
        log["through"] = y
    daily = phase_long.combine(history)
    log.update(
        audit=cold.audit("physical", daily, first.column, state.column, amount),
        forward_completed=True,
        minimum_K=float(daily["ledger.heat_min"].min()),
        negative_gpp=int((daily["obs"][:, 0] < 0).sum()),
        zero_gpp=int((daily["obs"][:, 0] == 0).sum()),
        end=daily["obs"][-1, 2:4].tolist(),
    )
    if paired:
        test, ref = cold.ledger(daily, amount), np.concatenate(oracle)
        log.update(
            daily=audit.ten(ref, test),
            growth=phase_pair.growth(ref, test),
            max_abs_end=np.max(abs((test - ref)[364::365, 2:4]), axis=0).tolist(),
        )


def run(args, record):
    db = source.Snapshot(args.root, record)
    verify(
        len(set(args.sites)) == len(args.sites) and set(args.sites) <= set(db.failed) | set(D5_RISK),
        "fixed training cases",
    )
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    record.update(diagnostic=True, usable_for_restart=False, sites={}, builds={})
    cache = {}
    for s in args.sites:
        room = native.budget()
        start_time, work = perf_counter(), process_time()
        log = record["sites"][s] = dict(room=room)
        if s in D5_RISK:
            verify(not D6 and s in db.train, "D5 controls require original archive")
            case = Frozen(args.root, s)
            events, log["forcing"] = case.forcing()
            verify(not events, "input exclusion")
            start, days, _, _ = inputs.load(case.paths["input"], s, digest=case.pins["input"])
        else:
            case = source.Input(db, s)
            days, log["forcing"] = case.forcing(days=True)
            start = case.start
        station(case, start, days, log, cache, record["builds"], paired=s in D5_RISK)
        log.update(cpu_s=process_time() - work, wall_s=perf_counter() - start_time)
        folder = args.output / s
        folder.mkdir()
        experiment.write(folder, log)
        print(s, log["through"], log.get("event"), log.get("minimum_K"), log.get("negative_gpp"), flush=True)
        del days, case, start
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, sites=source.roster())
