"""Independent full-JAX cold event. No Compact carry enters the reference."""

from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining import bridge_cold_native, hybrid_block, hybrid_check, hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, transition, verify

from .. import native_capture, native_cycle
from . import column

HOOK = "_paper_1961_next_step_runtime_result_compact"


def observed(original, rows, lo, hi):
    """Capture both sides of the actual water solve, not an inferred uptake from nroot."""

    def save(row):
        rows.append({k: np.array(v, copy=True) for k, v in row.items()})

    def read(*args, **kw):
        row = {}
        outlet = "_runtime_next_state_from_components"
        call = getattr(d, outlet)

        def harvest(**inputs):
            module = inputs["hydrol_module"]
            h = module.module_inputs
            split = module.module.split
            tile = module.module.soil.tile_results[3]
            row.update(
                wet=h["vevapwet"][0, 13],
                bare=h["vevapnu"][0],
                transpir=h["transpir"][0, 13],
                rootsink=split.rootsink[0, :, 3],
                roots_in=module.diagnostic_inputs["nroot"][0, 13],
                ground=split.precisol_ns[0, 3],
                ae=tile.surface.ae_ns[0],
                runoff=tile.solve.ru_ns_final[0],
                drainage=tile.solve.dr_ns_final[0],
            )
            return call(**inputs)

        with patch.object(d, outlet, harvest):
            result = original(*args, **kw)
        packet = result.next_state
        state = packet.fields_by_component
        before = kw["previous_state"]
        dif = d._previous_state_component_fields(before, "diffuco_previous_step_state")
        h = d._previous_state_component_fields(before, "hydrol_previous_step_state")
        t = d._previous_state_component_fields(before, "thermosoil_previous_step_state")
        temp = state["thermosoil_previous_step_state"]
        clock = kw.get("source_clock")
        k = packet.source_clock_runtime.last_applied_istp if clock is None else clock.istp
        ix = jnp.array([0, 13])
        row.update(
            **native_capture.exit_fields(packet, result.entry_payload),
            clock=k,
            humrel=dif["humrel"][0, 13],
            qsurf=dif["qsurf"][0],
            previous_mc=h["mc"][0, :, 3],
            previous_liquid=h["mcl"][0, :, 3],
            us_in=h["us"][0, 13, 3],
            store_in=dif["qsintveg"][0, 13],
            store_out=state["diffuco_previous_step_state"]["qsintveg"][0, 13],
            previous_ptn=jnp.take(t["ptn"], ix, axis=-1),
            bare_temperature=temp["ptn"][0, :, 0],
            wet_in=jnp.take(t["shum_ngrnd_permalong"], ix, axis=-1),
            wet_long=jnp.take(temp["shum_ngrnd_permalong"], ix, axis=-1),
        )

        def collect():
            jax.debug.callback(save, row, ordered=True)

        jax.lax.cond((k >= lo) & (k <= hi), collect, lambda: None)
        return result

    return read


def reading(result):
    slow = result.day_end_state.fields_by_component[SLOW]
    return jnp.concatenate((hybrid_run.daily(result), slow["altmax"][0, jnp.array([0, 13])]))


def verify_weather(series, days, offset, count):
    sl = slice(offset, offset + count)
    for k in days.air._fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(series, k)).reshape(count, 48), getattr(days.air, k)[sl], err_msg=k
        )
    np.testing.assert_array_equal(np.asarray(series.precip_snow).reshape(count, 48), days.precip_snow[sl])
    np.testing.assert_array_equal(
        np.asarray(series.source_clock.istp).reshape(count, 48), days.end_clock[sl, None] - 47 + np.arange(48)
    )
    np.testing.assert_array_equal(
        np.asarray((series.source_clock.month - 1) * 30 + series.source_clock.day).reshape(count, 48), days.dayno[sl]
    )


def blocks(cfg, first, year, days, record, *, watch, rows, span, count):
    ctx, state = first.prepared_context, first.day_end_state
    data, options = hybrid_block.admit(cfg, ctx, state, year, count)
    offset = (year - 1961) * 365 + 1
    verify_weather(data.forcing, days, offset, count)
    data = jax.block_until_ready(jax.device_put(data))
    carry = data.state
    fn = hybrid_block.evaluator(cfg, options, readout=reading if watch else hybrid_run.daily)
    manager = patch.object(d, HOOK, observed(getattr(d, HOOK), rows, *span)) if watch else nullcontext()
    series = []
    record.update(digests=[], timing=[])
    for i in range(0, count, 28):
        args = jax.block_until_ready((None, np.ones(4), None, hybrid_run.section(data, carry, i, 28)))
        if not i:
            with patch.dict(d._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
                run, record["build"] = hybrid_check.build(fn, args)
        (carry, out), timing = hybrid_run.measured(run, *args)
        jax.effects_barrier()
        k = (offset + i + 28) * 48
        verify(int(carry.source_clock_runtime.last_applied_istp) == k, "block clock")
        record["digests"].append(digest_state(d.previous_packet_from_fast_state(carry)))
        record["timing"].append(timing)
        series.append(np.asarray(out))
        print("full", year, watch, k, len(rows), flush=True)
    return carry, np.concatenate(series)


def full(folder, ctx, days, log, *, probe=False):
    """Unobserved forward, observed blocks and an independent readback at December."""
    cfg = ctx.config_path
    t0 = perf_counter()
    first, log["origin"] = bridge_cold_native.first_day(cfg, ctx, folder)
    opts = log["input"]
    verify(
        native_return.effective(first.prepared_context, opts["parameters"], opts["arjv"]) == opts["effective"],
        "effective parameters",
    )
    log["cold_s"] = perf_counter() - t0
    print("full cold", log["cold_s"], flush=True)
    first_day = np.asarray(reading(first))
    column.save(folder, log, "cold", dict(days=first_day))
    if probe:
        # Exercise the very same callback, compiled block and disk decoder
        # before a paid allocation. This is a disposable readback, no prefix.
        rows = []
        native_cycle.release()
        result, values = blocks(
            cfg, first, 1961, days, log.setdefault("block", {}), watch=True, rows=rows, span=(49, 96), count=28
        )
        decoded = native_capture.restart(result, folder, "restart", log)
        verify(int(decoded.source_clock_runtime.last_applied_istp) == 1392, "probe clock")
        fields = native_capture.stack(rows)
        np.testing.assert_array_equal(fields["clock"], np.arange(49, 97))
        log["audit"] = hybrid_run.audit(np.vstack((first_day, values))[:, :10], 0.0)
        column.save(folder, log, "sample", dict(**fields, daily=values))
        return
    parts = []
    captured = []
    dec = restored = None
    # Source 1961, then the first two ordinary blocks of 1962.
    for year, count in ((1961, 364), (1962, 56)):
        r = log[str(year)] = dict(plain={}, watch={})
        if year == 1962:
            verify(dec is not None and restored is not None, "missing native annual predecessor")
            cfg = ctx.config_path
            context = d.prepare_paper_1961_driver_context(
                cfg, year=year, used_run_def_path=ctx.run_def_path, reference_run_dir=ctx.reference_run_dir
            )
            dest = []
            for previous, watch in ((dec, False), (restored, True)):
                manager = (
                    patch.object(d, HOOK, observed(getattr(d, HOOK), captured, 17521, 17568))
                    if watch
                    else nullcontext()
                )
                with patch.dict(d._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
                    record = transition(cfg, context, previous, 1962, 1)
                    jax.effects_barrier()
                verify(
                    record.ready_for_day_end_state
                    and int(record.day_end_state.source_clock_runtime.last_applied_istp) == 17568,
                    "annual transition",
                )
                dest.append(record)
                print("full annual", watch, len(captured), flush=True)
            first = dest[0]
            first_day = np.asarray(reading(first))
            np.testing.assert_array_equal(first_day, np.asarray(reading(dest[1])))
            r["annual"] = native_capture.packet_control(first.day_end_state, dest[1].day_end_state)
            verify(r["annual"]["identical"], "annual restart or observer changed state")
            verify(
                native_return.effective(first.prepared_context, opts["parameters"], opts["arjv"]) == opts["effective"],
                "year-start parameters",
            )
        outputs = []
        for watch, tag in ((False, "plain"), (True, "watch")):
            native_cycle.release()
            carry, table = blocks(
                cfg, first, year, days, r[tag], watch=watch, rows=captured, span=(17233, 19104), count=count
            )
            outputs.append(table)
            if year == 1961 and watch:
                dec = d.previous_packet_from_fast_state(carry)
                verify(not d.driver_year_handoff_state_gaps(dec), "year handoff")
                replay = native_capture.restart(carry, folder, "restart", log)
                restored = d.previous_packet_from_fast_state(replay)
                verify(native_capture.packet_control(dec, restored)["identical"], "December serialization")
        r["compare"] = control.delta(dict(days=outputs[0]), dict(days=outputs[1][:, :10]))
        verify(
            not r["compare"]["bits_different"] and r["plain"]["digests"] == r["watch"]["digests"],
            "native observer changed trajectory",
        )
        part = np.vstack((first_day, outputs[1]))
        parts.append(part)
        column.save(folder, log, "year-" + str(year), dict(days=part))
        column.save(
            folder,
            log,
            "steps-" + str(year),
            native_capture.stack([x for x in captured if (int(x["clock"]) <= 17520) == (year == 1961)]),
        )
        native_cycle.release()
    trace = native_capture.stack(captured)
    np.testing.assert_array_equal(trace["clock"], np.arange(17233, 19105))
    daily = np.concatenate(parts)
    log["audit"] = hybrid_run.audit(daily[:, :10], 0.0)
    log["ctrl_exact"] = True
    column.save(folder, log, "daily", dict(days=daily[:, :10], altmax=daily[:, 10:]))
