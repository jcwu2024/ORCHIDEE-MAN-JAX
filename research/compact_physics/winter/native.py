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


def observe_snow(row, inputs):
    """Read at the write sites. In particular payload netrad is the BEGIN
    value, not the actual ENERBIL_FLUX value used by the snow energy balance.
    """
    hyd = inputs["hydrol_module"]
    m, q, p = hyd.module_inputs, hyd.snow_step, hyd.snow_state
    verify(q is not None and hyd.bucket_snow_step is None, "explicit snow only")
    e = inputs["enerbil_local"]
    h = inputs["thermosoil_module"].module
    cover = inputs["condveg_module"].module
    before = inputs["previous_state"]
    x = d._previous_state_component_fields(before, "hydrol_previous_step_state")
    a = d._previous_state_component_fields(before, "diffuco_previous_step_state")
    t = d._previous_state_component_fields(before, "thermosoil_previous_step_state")
    y = d._previous_state_component_fields(before, "driver_previous_step_state")
    row.update(
        skin_in=e.payload["temp_sol"][0],
        skin_energy=e.payload["temp_sol_new"][0],
        skin_begin=t["temp_sol_beg"][0],
        rain=m["precip_rain"][0],
        temp_air=e.payload["temp_air"][0],
        previous_snow=x["snow"][0],
        previous_snowdz=x["snowdz"][0],
        snow_mass=p.snow[0],
        density=p.snowrho[0],
        snowtemp=p.snowtemp[0],
        snowheat=p.snowheat[0],
        snowgrain=p.snowgrain[0],
        age=p.snow_age[0],
        snowliq=q.snowliq[0],
        melt=m["tot_melt"][0],
        melt_by_layer=q.melt_mass_by_layer[0],
        refreeze_by_layer=q.refreeze_mass_by_layer[0],
        percolation=q.liquid_percolation_by_interface[0],
        excess=q.liquid_excess_energy[0],
        melt_heat=q.melt_refreeze_energy[0],
        maxmass=q.snowmelt_from_maxmass[0],
        vbeta1=e.payload["vbeta1"][0],
        vevapsno=q.vevapsno[0],
        potential_sub=e.payload["vevapsno"][0],
        subsinksoil=q.subsinksoil[0],
        ae_next=hyd.diagnostics.ae_ns[0, 3],
        bare_charge=hyd.module.split.ae_ns[0, 3],
        gtemp_in=t["gtemp"][0],
        gtemp=h.final.gtemp[0],
        grndflux=q.grndflux[0],
        temp_sol_add=e.payload["temp_sol_add"][0],
        temp_sol_add_exit=q.temp_sol_add[0],
        phpsnow=e.payload["phpsnow"][0],
        pgflux=e.payload["pgflux"][0],
        swnet=e.payload["swnet"][0],
        netrad=e.step.flux.netrad[0],
        latent_flux=e.step.flux.fluxlat[0],
        sensible=e.step.flux.fluxsens[0],
        soilcap_in=e.payload["soilcap"][0],
        soilflx_in=e.payload["soilflx"][0],
        albedo_in=y["albedo"][0],
        albedo=cover.albedo[0],
        cover=cover.frac_snow_veg[0],
        cover_in=a["frac_snow_veg"][0],
        z0m=cover.z0m[0],
        z0m_in=a["z0m"][0],
        snowcap=h.coef.snowcap[0],
        snowflx=h.coef.snowflx[0],
        uncovered_cap=h.coef.soil.soilcap[0],
        uncovered_flx=h.coef.soil.soilflx[0],
        surfheat_incr=h.energy.surfheat_incr[0],
        coldcont_incr=h.energy.coldcont_incr[0],
    )


def observed(original, rows, lo, hi, *, snow=False, writer=None):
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
            if snow:
                observe_snow(row, inputs)
            return call(**inputs)

        with patch.object(d, outlet, harvest), writer() if writer else nullcontext({}) as tap:
            result = original(*args, **kw)
        if writer:
            verify("post_liq" in tap and "read_liq" in tap, "no writer data")
            row.update({"tap_" + k: v for k, v in tap.items()})
        if snow:
            # The driver sends the same forcing to HYDROL and the STOMATE
            # entry (orchestration.py:7438,6938). HYDROL's reduced soil
            # inputs retain the melt but omit snowfall (hydrol.py:10018).
            row["precip_snow"] = result.entry_payload["precip_snow"][0]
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


def blocks(cfg, first, year, days, record, *, watch, rows, span, count, snow=False, writer=None):
    ctx, state = first.prepared_context, first.day_end_state
    data, options = hybrid_block.admit(cfg, ctx, state, year, count)
    offset = (year - 1961) * 365 + 1
    verify_weather(data.forcing, days, offset, count)
    data = jax.block_until_ready(jax.device_put(data))
    carry = data.state
    fn = hybrid_block.evaluator(cfg, options, readout=reading if watch else hybrid_run.daily)
    manager = (
        patch.object(d, HOOK, observed(getattr(d, HOOK), rows, *span, snow=snow, writer=writer))
        if watch
        else nullcontext()
    )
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


def full(folder, ctx, days, log, *, probe=False, snow=False, writer=None):
    """Unobserved forward, observed blocks and an independent readback at December."""
    cfg = ctx.config_path
    t0 = perf_counter()
    first, log["origin"] = bridge_cold_native.first_day(cfg, ctx, folder)
    opts = log["input"]
    winter = opts["name"] == "shift089"
    verify(
        native_return.effective(first.prepared_context, opts["parameters"], opts["arjv"]) == opts["effective"],
        "effective parameters",
    )
    log["cold_s"] = perf_counter() - t0
    print("full cold", log["cold_s"], flush=True)
    first_day = np.asarray(reading(first))
    column.save(folder, log, "cold", dict(days=first_day))
    if snow:
        end, lo, hi = column.WINDOWS[opts["name"]]
        rows, runs = [], []
        for watch, key in ((False, "plain"), (True, "watch")):
            native_cycle.release()
            _, values = blocks(
                cfg,
                first,
                1961,
                days,
                log.setdefault(key, {}),
                watch=watch,
                rows=rows,
                span=(lo, hi),
                count=end - 1,
                snow=True,
                writer=writer,
            )
            runs.append(values[:, :10])
            if not watch:
                plain = np.vstack([first_day[:10], runs[0]])
                column.save(folder, log, "daily", dict(days=plain))
        log["observe_delta"] = control.delta(dict(days=runs[0]), dict(days=runs[1]))
        log["ctrl_exact"] = (
            not log["observe_delta"]["bits_different"] and log["plain"]["digests"] == log["watch"]["digests"]
        )
        trace = native_capture.stack(rows)
        np.testing.assert_array_equal(trace["clock"], np.arange(lo, hi + 1))
        column.save(folder, log, "window", trace)
        log["audit"] = hybrid_run.audit(plain, 0.0)
        verify(log["ctrl_exact"], "native snow observer effect")
        return
    if probe:
        # Exercise the very same callback, compiled block and disk decoder
        # before a paid allocation. This is a disposable readback, no prefix.
        rows = []
        native_cycle.release()
        result, values = blocks(
            cfg,
            first,
            1961,
            days,
            log.setdefault("block", {}),
            watch=True,
            rows=rows,
            span=(49, 96),
            count=28,
            snow=True,
            writer=writer,
        )
        decoded = native_capture.restart(result, folder, "restart", log)
        verify(int(decoded.source_clock_runtime.last_applied_istp) == 1392, "probe clock")
        fields = native_capture.stack(rows)
        np.testing.assert_array_equal(fields["clock"], np.arange(49, 97))
        log["audit"] = hybrid_run.audit(np.vstack((first_day, values))[:, :10], 0.0)
        column.save(folder, log, "sample", dict(**fields, daily=values))
        return
    _, window_first, window_last = column.WINDOWS[opts["name"]]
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
                    patch.object(d, HOOK, observed(getattr(d, HOOK), captured, 17521, 17568, snow=winter))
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
            if winter:
                forcing = d._paper_compiled_forcing_day(
                    first.prepared_context, year=year, start_tstep=0, steps_per_stomate=48
                )
                verify_weather(forcing, days, 365, 1)
                hybrid_run.check_year(forcing, year, log["january"][1]["co2"])
                r["first_weather_exact"] = True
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
                cfg,
                first,
                year,
                days,
                r[tag],
                watch=watch,
                rows=captured,
                span=(window_first, window_last),
                count=count,
                snow=winter,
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
    np.testing.assert_array_equal(trace["clock"], np.arange(window_first, window_last + 1))
    daily = np.concatenate(parts)
    log["audit"] = hybrid_run.audit(daily[:, :10], 0.0)
    log["ctrl_exact"] = True
    column.save(folder, log, "daily", dict(days=daily[:, :10], altmax=daily[:, 10:]))
