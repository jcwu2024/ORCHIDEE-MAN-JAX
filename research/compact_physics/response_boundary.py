"""Isolated check of an unqualified December transition and just the next day.

The published result remains the independent native intervention. Only use
a snow-free, above-zero, ice-free December exit within the thermal band.
There is no path to a teacher, full Compact run or replacement checkpoint.
"""

from dataclasses import asdict
from functools import partial
from types import SimpleNamespace

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_native as native_model
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import (
    domain,
    experiment,
    heat_audit,
    native_capture,
    native_check,
    native_cycle,
    phase_long,
    phase_pair,
    phase_scan,
    phase_window,
    unified,
)
from . import native_response as arm
from .evidence import audit


def rejected_year(r):
    verify(
        r["selected"] == "full_jax"
        and not r["trajectory_passed"]
        and not r["full"]
        and not r["training_ready"]
        and "response" not in r
        and "batch" not in r,
        "requires a stopped intervention",
    )
    (event,) = r["events"]
    year = r["runs"]["plain"]["active"]
    verify(
        event["stage"] == "runtime"
        and event["reason"] == "icy_year_boundary"
        and 1962 <= year < 2010
        and event["clock"] == (year - 1960) * 17520
        and event["details"]["year"] == year
        and event["details"]["max_ice"] == 0.0,
        "only a rejected thermal boundary without hydrological ice",
    )
    return year


def window(call, state, start, weather, year, n, log, *, observe=False):
    offset = (year - 1961) * 365
    source = compact_run.interval(weather, offset * 48, offset, n)
    verify(int(state.clock) == offset * 48, "window clock")
    init = jax.block_until_ready(jax.device_put((start["site"], state, start["params"], source)))
    end, (values, stats, edge, steps, _) = call(
        "trace" if observe else str(n), partial(phase_scan.integrate, observe=observe), init
    )
    final, daily, edge = jax.device_get((end, values, edge))
    fields = pkg.flatten(daily)
    log["closure"] = compact_run.audit(fields, state.column, final.column, 0, year)["closure"]
    log["phase"] = phase_window.summarize(jax.device_get(stats))
    series = np.column_stack(
        (fields["obs"], fields["carbon.live_carbon"], np.zeros(n), fields["carbon.death"], fields["carbon.turnover"])
    )
    return end, fields, series, edge, jax.device_get(steps)


def endpoint(packet, state, edge):
    raw = audit.packet_fields(packet)
    candidate = phase_pair.column_only(pkg.flatten(state))
    projected, area = pairs.projection(raw, audit.carried(candidate), float(1 - edge["veget"][-1]))
    fields = pairs.state_score(raw, projected)
    ref = phase_pair.profiles(packet)
    profile = pairs.state_score(ref, dict(frozen=state.frozen, liquid=state.liquid))
    return dict(
        fields=fields,
        area=area,
        profile=profile,
        minimum_K=float(np.min(raw["column.fast.thermal.ptn"])),
        max_ice=float(np.max(ref["frozen"])),
    )


def run(args, record):
    """Probe one rejected thermal handoff. Do not publish the diagnostic as a continuation."""
    case, _, deck = arm.prepare(args, record)
    folder, prior = native_check.linked(args, args.candidate)
    year = rejected_year(prior)
    clock = (year - 1960) * 17520
    for k in ("identity", "site", "parameters", "inputs", "arjv", "physics", "runtime", "arm", "reference"):
        verify(prior[k] == record[k], "wrong response: " + k)
    for k in ("phase_scan.py", "phase_long.py", "transition.py", "domain.py", "response.py"):
        verify(prior["sources"][k] == record["sources"][k], "changed implementation: " + k)
    chain = SimpleNamespace(output=args.output, candidate=prior["segments"][-1])
    sources, years, _, _ = arm.chain(chain, record, case)
    verify(record["segments"] == prior["segments"], "wrong native arm chain")
    chosen = unified.selected(folder, args.candidate[1])
    chosen.check("full_jax", record["identity"])
    record.update(
        response_run=args.candidate,
        year=year,
        first_clock=clock - 17520 + 1,
        last_clock=clock + 48,
        through=year + 1,
        files={},
        rejection=prior["events"][0],
        admitted=False,
        selected_parent=prior["selection"],
    )
    cfg = dict(physics=record["physics"], runtime=record["runtime"])
    frozen, initial, weather = phase_window.prepare(args.root, case.site, cfg, last=2010)
    verify(frozen.identity == case.identity, "base")
    start = dict(initial, params=np.asarray(record["parameters"]))
    np.testing.assert_array_equal(start["site"].arjv, record["arjv"])
    old = prior["runs"]["plain"]
    q = phase_long.read(folder / "physical/plain", old, str(year - 1))
    prev = phase_long.restore(q, clock - 17520)
    log = record["compact"] = dict(njsc=case.weather["njsc"])
    call = physical.Kernels(log)
    state, fields, days, edge, _ = window(call, prev, start, weather, year, 365, log)
    stop = jax.device_get(state)
    try:
        domain.phase_extent(fields["ledger.heat_min"], stop.column.fast.thermal.ptn, stop.frozen, year)
    except domain.OutOfDomain as exc:
        verify(asdict(exc.event) == record["rejection"], "boundary decision changed")
    else:
        raise ValueError("could not reproduce the original rejection")
    files = record["files"]
    archive = phase_long.write_read(args.output, "diagnostic-dec", pkg.flatten(stop), files)
    restored = phase_long.restore(archive, clock)
    record["daily"] = audit.ten(chosen.days[clock // 48 - 365 : clock // 48], days)
    dec = sources[str(year)]
    prior_native = native_model.previous_state(dec.parent, year, years[str(year)], case.site)
    record["december"] = endpoint(prior_native, stop, edge)
    verify(
        record["december"]["max_ice"] == 0.0 and record["december"]["minimum_K"] > 273.15,
        "native boundary may be frozen",
    )

    # Two isolated calls to the real annual initializer from this engine's
    # own observed state. Do not extend, score or export a 50-year candidate.
    a, base, _, _, _ = window(call, state, start, weather, year + 1, 1, log.setdefault("memory", {}))
    b, observed, one, edge, detail = window(
        call, restored, start, weather, year + 1, 1, log.setdefault("disk", {}), observe=True
    )
    end = jax.device_get(b)
    log["control"] = control.delta(base, observed)
    log["end"] = control.delta(pkg.flatten(jax.device_get(a)), pkg.flatten(end))
    verify(
        not log["control"]["bits_different"] and not log["end"]["bits_different"], "observer or restart changed state"
    )
    phase_long.write_read(args.output, "diagnostic-jan", pkg.flatten(end), files)
    files["days"] = store.saved(args.output / "days.npz", dict(days=np.vstack((days, one))))
    native_cycle.release()
    native = SimpleNamespace(
        site=case.site, deck=deck, paths=dict(native=sources[str(year + 1)].parent), ref=dict(years=years)
    )
    for mode in ("plain", "observe"):
        book = record[mode] = {}
        _, _, packet, _, steps, daily = native_cycle.initialize(
            args.root, native, year + 1, prior_native, args.output, book, observe=mode == "observe"
        )
        np.testing.assert_array_equal(daily, chosen.days[clock // 48])
        verify(book["day1"]["identical"], "native observer changed day-one state")
        native_cycle.release()
    reference = native_capture.stack(steps)
    np.testing.assert_array_equal(reference["clock"], np.arange(clock + 1, clock + 49))
    verify(not reference["snowdz"].any(), "native snow")
    reference["mc"] = reference["moisture"]
    values = {k: v.reshape(reference[k].shape) for k, v in detail.items() if k in reference}
    record["january"] = endpoint(packet, end, edge)
    record["next_day"] = audit.ten(chosen.days[clock // 48 : clock // 48 + 1], one)
    record["steps"] = heat_audit.compare(reference, values, clock + 1)
    files["native"] = store.saved(args.output / "native.npz", reference)
    files["compact"] = store.saved(args.output / "compact.npz", values)
    print(case.site, year, record["rejection"], record["steps"]["beyond"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, sites=(phase_window.COLD,), cases=arm.ARMS, candidate=True)
