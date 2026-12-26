"""Observe the native 1961–62 paper cycle in a fresh, single-site CPU process.

Three controls use the real annual executable restart. The first two
originate at source clock zero. Only the third re-reads the observed
December carry, with the same authenticated in-memory schema.
"""

import gc
import json
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.driver import orchestration as d
from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
from research.monthly_coarse_graining import bridge_cold_native, hybrid_run, native_return
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, transition, verify

from . import experiment, native_check, phase_window, unified
from . import native_capture as capture
from .evidence import audit

PILOTS = (phase_window.COLD, phase_window.WARM)


def previous_clock(year):
    verify(1962 <= year <= 2010, "restart year outside the paper trajectory")
    return (year - 1961) * 17520


def initialize(root, case, year, previous, folder, log, *, observe):
    """Do not bypass the first 48 intervals of either executable year."""
    source = case.paths["native"] / str(year)
    row = json.loads(audit.checked(source / "year.json", case.ref["years"][str(year)]))
    verify(audit.checked(source / "used_run.def", row["deck_sha256"]) == case.deck, "native annual deck")
    verify((previous is None) == (year == 1961), "annual predecessor")
    if year == 1961 and observe:
        cfg, ctx, state, meta, steps, daily = capture.origin(root, case, log)
        verify(meta == row and log["origin"]["step1"]["identical"], "observed cold state")
    else:
        cfg = root / "configs/orchidee_man_250919.yaml"
        ctx = d.prepare_paper_1961_driver_context(
            cfg,
            year=year,
            used_run_def_path=source / "used_run.def",
            reference_run_dir=resolve_paper_landpoint_reference(root, case.site).output_dir,
        )
        verify(native_return.effective(ctx, row["parameters"], row["arjv"]) == row["before"], "annual parameters")
        steps = []
        if year == 1961:
            result, log["cold"] = bridge_cold_native.first_day(cfg, ctx, folder)
            step = pairs.checkpoint(folder, "step1", log["cold"]["first_half_hour_sha"], 1, 0, row["njsc"])
            original = pairs.checkpoint(source, "step1", row["cold"]["first_half_hour_sha"], 1, 0, row["njsc"])
            verify(capture.packet_control(step, original)["identical"], "plain cold state")
        else:
            verify(not d.driver_year_handoff_state_gaps(previous), "native restart fields")
            verify(
                int(previous.source_clock_runtime.last_applied_istp) == previous_clock(year)
                and row["initial_clock"] == previous_clock(year)
                and int(previous.tstep) == 17519,
                "year clock",
            )
            log["from_state"] = digest_state(previous)
            name = "_paper_1961_next_step_runtime_result_compact"
            manager = patch.object(d, name, capture.hook(getattr(d, name), steps)) if observe else nullcontext()
            with patch.dict(d._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
                result = transition(cfg, ctx, previous, year, 1)
                jax.effects_barrier()
            verify(result.ready_for_day_end_state, "native year restart")
        ctx, state = result.prepared_context, result.day_end_state
        daily = np.asarray(hybrid_run.daily(result))
    verify(len(steps) == (48 if observe else 0), "native day-one half-hours")
    verify(native_return.effective(ctx, row["parameters"], row["arjv"]) == row["after"], "day-one parameters")
    ref = pairs.checkpoint(source, "day1", row["first_sha"], row["initial_clock"] + 48, 47, row["njsc"])
    log["day1"] = capture.packet_control(state, ref)
    log["binding"] = str(ctx.run_def_path)
    log["annual_reference"] = case.ref["years"][str(year)]
    return cfg, ctx, state, row, steps, daily


def release():
    jax.effects_barrier()
    jax.clear_caches()
    gc.collect()


def year_run(args, case, weather, reference, previous, year, mode, log):
    observe = mode != "plain"
    segment = slice(365 * (year - 1961), 365 * (year - 1960))
    target = reference[segment]
    first, log["init"] = hybrid_run.measured(
        partial(initialize, observe=observe), args.root, case, year, previous, args.output, log
    )
    cfg, ctx, state, row, steps, one = first
    print(case.site, mode, year, "day one", log["day1"]["identical"], len(steps), flush=True)
    if mode == "observe":
        evidence = hybrid_run.source_year(args.root, ctx, year, row["initial_clock"])
        verify(all(row[k] == v for k, v in evidence.items()), "year forcing")
        log["forcing"] = evidence
    release()
    data, extra, carry = capture.after_first(
        cfg, ctx, state, year, row, weather, log, observe=observe, count=364, block=28
    )
    daily = np.vstack([one, data])
    initial = 0.0 if previous is None else float(np.asarray(previous.fields_by_component[SLOW]["biomass"])[0, 13].sum())
    np.testing.assert_allclose(initial, row["initial"], rtol=0, atol=1e-10)
    log["audit"] = hybrid_run.audit(daily, initial)
    log["historical"] = control.delta(dict(days=target), dict(days=daily))
    log["final"] = digest_state(d.previous_packet_from_fast_state(carry))
    log["matches"] = bool(
        log["day1"]["identical"] and not log["historical"]["bits_different"] and log["final"] == row["final_state"]
    )
    payload = dict(days=daily)
    if observe:
        trace = capture.stack(steps + extra)
        np.testing.assert_array_equal(trace["clock"], np.arange(row["initial_clock"] + 1, row["last_clock"] + 1))
        verify(not trace["snowdz"].any(), "unexpected snow")
        payload.update(trace)
    log["file"] = store.saved(args.output / f"{mode}-{year}.npz", payload)
    print(case.site, mode, year, log["matches"], log["historical"]["bits_different"], flush=True)
    return carry


def read(folder, record, mode, year):
    return pkg.read_npz(folder / f"{mode}-{year}.npz", record[mode][str(year)]["file"])


def controls(folder, record):
    """Compare streamed readings, daily ledgers and all block-end packet digests."""
    checks = {}
    for year in (1961, 1962):
        ref = read(folder, record, "observe", year)
        for mode in ("plain", "reload") if year == 1962 else ("plain",):
            values = read(folder, record, mode, year)
            compare = ref if mode == "reload" else dict(days=ref["days"])
            verify(mode != "reload" or len(compare) > 1, "missing readout control")
            delta = control.delta(compare, values)
            a, b = (record[key][str(year)] for key in ("observe", mode))
            clocks = [str((year - 1961) * 17520 + (n * 28 + 1) * 48) for n in range(1, 14)]
            mismatches = [k for k in ("day1", "final", *clocks) if a[k] != b[k]]
            checks[f"{mode}-{year}"] = dict(
                delta=delta,
                states_changed=mismatches,
                blocks=len(clocks),
                passed=bool(a["matches"] and b["matches"] and not mismatches and not delta["bits_different"]),
            )
    dec = record["observe"]["1961"]["final"]
    verify(
        record["restart"]["clock"] == 17520 and record["restart"]["state"] == dec == record["plain"]["1961"]["final"],
        "December control",
    )
    for key in ("observe", "reload", "plain"):
        verify(record[key]["1962"]["from_state"] == dec, "wrong annual predecessor")
    return checks


def run(args, record):
    """Two continuous native years, one additional restart year and an independent plain run."""
    case, _, weather = phase_window.prepare(args.root, args.case, record)
    events, record["weather"] = case.forcing()
    verify(not events, "pilot forcing changed")
    path, pilot = native_check.linked(args, args.candidate)
    verify(
        pilot["site"] == case.site
        and pilot["identity"] == case.identity
        and unified.selected(path, args.candidate[1]).engine == "compact",
        "requires paired station",
    )
    record["station"] = args.candidate
    reference = case.full().days[:730]
    record.update(through=1962, first_clock=1, last_clock=35040, diagnostic=True, registered=False)
    for mode in ("observe", "plain"):
        record[mode] = {}
        previous = None
        for year in (1961, 1962):
            log = record[mode][str(year)] = {}
            carry = year_run(args, case, weather, reference, previous, year, mode, log)
            if year == 1961:
                previous = d.previous_packet_from_fast_state(carry)
                if mode == "observe":
                    restored = capture.restart(carry, args.output, "restart", record)
                    replay = d.previous_packet_from_fast_state(restored)
                    verify(capture.packet_control(previous, replay)["identical"], "reload packet")
            release()
        if mode == "observe":
            record["reload"] = {"1962": {}}
            year_run(args, case, weather, reference, replay, 1962, "reload", record["reload"]["1962"])
            release()
    record["checks"] = controls(args.output, record)
    record["passed"] = all(v["passed"] for v in record["checks"].values())
    print(case.site, "year controls", record["passed"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=PILOTS, candidate=True)
