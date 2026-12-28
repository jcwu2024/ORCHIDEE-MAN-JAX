"""Short independent full-JAX block controls for D9 training events, including explicit snow."""

from contextlib import nullcontext
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining import bridge_cold_native, hybrid_block, hybrid_check, hybrid_run, native_return
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, prepare, verify

from .. import experiment, native_capture, native_cycle, sand_native
from . import binding, census, inlet, source


def read_day(result):
    s = result.day_end_state.fields_by_component[SLOW]
    h = result.day_end_state.fields_by_component["hydrol_previous_step_state"]
    return jnp.concatenate(
        (
            hybrid_run.daily(result),
            s["biomass"][0, 13, :, 0],
            s["age"][0, 13, None],
            s["leaf_age"][0, 13],
            s["leaf_frac"][0, 13],
            h["nroot"][0, 13],
            h["mc"][0, :, 3],
        )
    )


def observe(original, start, stop, rows, *, inlets, monitor=None):
    verify(not (inlets and monitor is not None), "choose one component observer")
    if inlets:
        monitor = inlet.monitored

    def save(clock, row):
        rows.append(dict(clock=int(clock), **{k: np.array(v, copy=True) for k, v in row.items()}))

    def wrap(*args, **kw):
        extra = {}
        target = "_runtime_next_state_from_components"
        tap = patch.object(d, target, monitor(getattr(d, target), extra, kw)) if monitor is not None else nullcontext()
        with tap:
            result = original(*args, **kw)
        state = result.next_state
        clock = result.entry_payload["source_clock"].istp
        f = state.fields_by_component
        row = native_capture.exit_fields(state, result.entry_payload)
        row.update(extra)
        hydro = f["hydrol_previous_step_state"]
        before = d._previous_state_component_fields(kw["previous_state"], "diffuco_previous_step_state")
        row.update(
            bare_temperature=f["thermosoil_previous_step_state"]["ptn"][0, :, 0],
            humrel=before["humrel"][0, 13],
            qsurf=before["qsurf"][0],
            snow=hydro["snow"][0],
            exit_snowdz=hydro["snowdz"][0],
            density=hydro["snowrho"][0],
            melt=hydro["snowmelt"][0],
            tile_liquid=hydro["mcl"][0],
            tile_mc=hydro["mc"][0],
        )

        def collect():
            jax.debug.callback(save, clock, row, ordered=True)

        jax.lax.cond((clock >= start) & (clock <= stop), collect, lambda: None)
        return result

    return wrap


def blocks(log, cfg, ctx, first, year, interval, *, expected=None, inlets=False, monitor=None):
    """Read one block sequence without observations and again with the same physical return value."""
    start, stop = interval
    origin = (year - 1961) * 17520
    count = 28 * ((stop - origin - 49) // (28 * 48) + 1)
    verify(origin + 48 < start <= stop <= origin + 17520 and 28 <= count <= 364, "event clock")
    data, options = hybrid_block.admit(cfg, ctx, first, year, count)
    if expected is not None:
        offset = (year - 1961) * 365 + 1
        for k in expected.air._fields:
            np.testing.assert_array_equal(
                getattr(data.forcing, k).reshape(count, 48),
                getattr(expected.air, k)[offset : offset + count],
                err_msg=k,
            )
        np.testing.assert_array_equal(data.forcing.precip_snow, 0)
    idx = slice(start - origin - 49, stop - origin - 48)
    met = {k: np.asarray(getattr(data.forcing, k)).ravel()[idx] for k in ("precip_snow", "temp_air")}
    data = jax.block_until_ready(jax.device_put(data))
    log.update(count=count, start=start, stop=stop)
    name = "_paper_1961_next_step_runtime_result_compact"
    rows = []
    for trace in (False, True):
        fn = hybrid_block.evaluator(cfg, options, readout=read_day if trace else hybrid_run.daily)
        manager = (
            patch.object(d, name, observe(getattr(d, name), start, stop, rows, inlets=inlets, monitor=monitor))
            if trace
            else nullcontext()
        )
        carry = data.state
        mode = "observed" if trace else "plain"
        info = log[mode] = dict(calls=[], digests=[])
        chunks = []
        for i in range(0, count, 28):
            inputs = jax.block_until_ready((None, np.ones(4), None, hybrid_run.section(data, carry, i, 28)))
            if i == 0:
                with patch.dict(d._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
                    run, info["build"] = hybrid_check.build(fn, inputs)
            (carry, daily), wall = hybrid_run.measured(run, *inputs)
            jax.effects_barrier()
            verify(int(carry.source_clock_runtime.last_applied_istp) == origin + (i + 29) * 48, "block clock")
            info["calls"].append(wall)
            info["digests"].append(digest_state(d.previous_packet_from_fast_state(carry)))
            chunks.append(np.asarray(daily))
            print(mode, year, i + 29, len(rows), flush=True)
        if not trace:
            baseline = np.concatenate(chunks)
        else:
            watched = np.concatenate(chunks)
        del run, fn, carry
        native_cycle.release()
    log["delta"] = control.delta(dict(days=baseline), dict(days=watched[:, :10]))
    verify(
        log["plain"]["digests"] == log["observed"]["digests"] and not log["delta"]["bits_different"],
        "observer changed full physics",
    )
    fields = native_capture.stack(rows)
    np.testing.assert_array_equal(fields["clock"], np.arange(start, stop + 1))
    j = (start - origin - 49) // 48
    daily_gpp = fields["gpp"].reshape(-1, 48).sum(axis=1)
    np.testing.assert_allclose(daily_gpp, baseline[j : j + len(daily_gpp), 0], atol=1e-13, rtol=1e-13)
    verify(all(np.isfinite(v).all() for v in fields.values()), "invalid half hour")
    verify(watched.shape[1] == 53, "10 daily values, 21 plant states and two 11-layer profiles")
    return dict(
        **fields, **met, days=baseline, stocks=watched[:, 10:31], end_roots=watched[:, 31:42], end_mc=watched[:, 42:]
    )


def run(args, record):
    case = binding.Bound(args.root, args.case, args.candidate)
    case.annotate(record)
    native = case.full()
    _, weather = case.inputs(2010)
    events = store.sealed(args.root / source.OUT / "legacy-01", census.LOCAL["legacy-01"])[0]["sites"]
    row = events[case.site]
    verify(row["identity"] == case.identity and row["year"] > 1961, "pinned event with a normal annual handoff")
    year = row["year"]
    cfg, ctx, first, annual, _ = sand_native.boundary(args.root, case, year)
    interval = (row["entry_clock"] - 47, row["entry_clock"] + 144)
    record.update(
        site=case.site,
        identity=case.identity,
        year=year,
        reference=args.candidate,
        legacy=census.LOCAL["legacy-01"],
        event=row["clock"],
        first=annual["first_sha"],
        diagnostic=True,
    )
    fields = blocks(record, cfg, ctx, first, year, interval, expected=weather)
    offset = (year - 1961) * 365 + 1
    record["native_control"] = control.delta(
        dict(days=native.days[offset : offset + record["count"]]), dict(days=fields["days"])
    )
    verify(
        not record["native_control"]["bits_different"]
        and not fields["snowdz"].any()
        and not fields["snow"].any()
        and not fields["exit_snowdz"].any(),
        "native trace or snow",
    )
    i = row["day"] - 2
    record.update(
        native_day=fields["days"][i].tolist(),
        entry=fields["stocks"][i - 1].tolist(),
        exit=fields["stocks"][i].tolist(),
        trace=store.saved(args.output / "trace.npz", fields),
    )
    case.db.finish()
    print(case.site, row["clock"], record["native_day"], flush=True)


def snow(args, record, *, monitor=None):
    """Original training-site cold start. No Compact or warm driver preprocessing."""
    db = source.Snapshot(args.root, record)
    s = args.case
    report = store.sealed(
        args.root / source.OUT / "weather-01", "567093ce8150a3c0b1c87c9a9f3b5f6c98025ee2ca4ff5c9342d9baba94423d9"
    )[0]
    event = report["sites"][s]["first_snow"]
    verify(s in db.train and event["year"] == 1961, "training cold start")
    with source.registration(s):
        proof, deck = source.common.paper(args.root, s)
    cfg, ctx, checks = prepare(args.root, args.output, proof, deck, 1.0)
    effective = native_return.effective(ctx, proof["parameter_readback"], proof["arjv"])
    first, entry = bridge_cold_native.first_day(cfg, ctx, args.output)
    record.update(
        site=s, paper=proof, checks=checks, effective=effective, initial=entry, warning=event, diagnostic=True
    )
    verify(
        entry["first_istp"] == 1
        and entry["initial_carbon"] == 0
        and native_return.effective(first.prepared_context, proof["parameter_readback"], proof["arjv"]) == effective,
        "cold origin",
    )
    old = first.day_end_state
    np.testing.assert_array_equal(
        old.fields_by_component["hydrol_previous_step_state"]["njsc"].ravel(), [int(db.train[s]["njsc"])]
    )
    start = (event["day"] - 2) * 48 + 1
    fields = blocks(record, cfg, first.prepared_context, old, 1961, (start, start + 143), monitor=monitor)
    snow_steps = fields["clock"][fields["precip_snow"] > 0]
    verify(int(snow_steps[0]) == event["clock"], "weather onset")
    mass = (fields["exit_snowdz"] * fields["density"]).sum(axis=-1)
    np.testing.assert_allclose(mass, fields["snow"], rtol=1e-10, atol=1e-8)
    verify(
        ctx.ok_explicitsnow
        and ctx.ok_freeze_cwrr
        and np.all(fields["exit_snowdz"] >= 0)
        and np.all(fields["snow"] >= 0),
        "snow controls or invalid mass",
    )
    daily = np.vstack((np.asarray(hybrid_run.daily(first)), fields["days"]))
    record.update(
        audit=hybrid_run.audit(daily, 0.0),
        min_air_K=float(fields["temp_air"].min()),
        peak_snow=float(fields["snow"].max()),
        max_mass_error=float(np.abs(mass - fields["snow"]).max()),
        peak_depth_m=float(fields["exit_snowdz"].sum(axis=-1).max()),
        input_mass=float(fields["precip_snow"].sum()),
        peak_melt=float(fields["melt"].max()),
        snow_inputs=snow_steps.tolist(),
        snow_depth_steps=fields["clock"][fields["exit_snowdz"].max(axis=-1) > 0].tolist(),
        stomate_depth_steps=fields["clock"][fields["snowdz"].max(axis=-1) > 0].tolist(),
        min_soil_K=float(fields["temperature"].min()),
        min_bare_K=float(fields["bare_temperature"].min()),
        max_ice=float(fields["frozen"].max()),
        trace=store.saved(args.output / "trace.npz", fields),
    )
    db.finish()
    print(s, record["peak_snow"], record["peak_depth_m"], record["min_soil_K"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=source.roster(), candidate=True)
