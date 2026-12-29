"""Extend one full-JAX intervention from its own observed December.

Only the verified native December can enter the annual driver. No Compact
trajectory or historical control value is available to this integration.
The original native 57-day overlap is checked *before* leaving that window.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver import orchestration as d
from jax_orchidee.runtime import AnnualLoadedBlock, process_mapping_count, reuse_year_start_lowerings
from research.monthly_coarse_graining import (
    bridge_cold_audit,
    bridge_cold_native,
    hybrid_block,
    hybrid_check,
    hybrid_run,
    native_return,
)
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, sha, transition, verify

from .. import native_capture
from ..supply.quota import RT
from . import column, native

PARENT = RT / "outputs/research/compact-winter-99dea913/study-full-cross"
PIN = "f6873b1a2c06bd1ed46f1e966ab2e557a6b188aceabd4058cfee976197946ced"
PREFIX_CODE = "320bd8b362763a2fcb1b9a5c5630852155e4689f"
STEP1 = "4b63bd7b0302641d17918277e3e06a4b6ddbd315be6b0356db646741c299de15"
RESTART = "4bce5dbb1aaab2b60e5027fcf7265e8d42738f33f912228df3b17ed4355dd058"
END = "fd1b4d822f4d85cbed069311f4210dd362b952eb93a6f1b5ee2b981f282410c7"


@dataclass(frozen=True)
class Prefix:
    name: str
    folder: Path
    code: str
    receipt: str


# Identical December bytes, distinct January weather, prefix states and daily values.
CROSS = Prefix("cross", PARENT, PREFIX_CODE, PIN)
REPEAT = Prefix(
    "repeat",
    RT / "outputs/research/compact-thaw-99dea913/follow-full-repeat",
    "b02413aaaf7665dad47ce88e46c9b07828116a68",
    "8fb93fb08761bcaf52929bdf9d0ced0ecadb5351a5615726721fed1b003288fc",
)


def equal(u, v, reason):
    a, b = np.asarray(u), np.asarray(v)
    verify(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), reason)


def unpack(schema, fields):
    """Like native_capture.restart, but require a byte buffer for every leaf."""
    leaves, tree = jax.tree.flatten(schema)
    verify(set(fields) == {"leaf" + str(i) for i in range(len(leaves))}, "wrong restart keys")
    decoded = []
    for i, sample in enumerate(leaves):
        v = np.asarray(sample)
        raw = fields["leaf" + str(i)]
        verify(v.dtype.kind in "fiub" and raw.dtype == np.uint8 and raw.shape == (v.nbytes,), "wrong restart layout")
        decoded.append(np.frombuffer(raw.tobytes(), dtype=v.dtype).reshape(v.shape))
    state = jax.tree.unflatten(tree, decoded)
    for key, raw in native_capture.freeze(state).items():
        equal(raw, fields[key], "changed restart")
    return state


def packet_key(p, year, day):
    """Numeric state and the independent absolute and executable cursors."""
    c = d.validate_source_clock_packet_cursor(p)
    verify(
        int(p.tstep) == day * 48 - 1
        and int(c.last_applied_istp) == ((year - 1961) * 365 + day) * 48
        and c.binding.dt == 1800
        and c.binding.date0 == 715765
        and c.binding.calendar == "noleap",
        "annual cursor",
    )
    if day == 365:
        verify(not d.driver_year_handoff_state_gaps(p), "incomplete December")
    return digest_state(p)


def parent_inputs(old, now, prefix=CROSS, *, years=50):
    weather = now["weather"]
    verify(
        prefix in (CROSS, REPEAT)
        and years in (2, 50)
        and now["site"] == "249.0-113.0"
        and now["name"] == old["name"] == prefix.name
        and now["intervention"]
        and [row["year"] for row in weather] == list(range(1961, 1961 + years))
        and not any(row["snow"] for row in weather)
        and now["executed"] == old["effective"]
        and {k: now[k] for k in old if k != "weather"} == {k: v for k, v in old.items() if k != "weather"}
        and old["weather"] == weather[:2],
        "changed parent conditions",
    )


def origin(ctx, folder, log, prefix=CROSS, *, years=50):
    verify(prefix in (CROSS, REPEAT), "unknown native prefix")
    files = [prefix.folder / name for name in ("run.json", "receipt", "restart.npz", "daily.npz", "cold.npz")]
    verify(all(f.resolve(strict=True) == f for f in files), "parent links")
    raw = files[0].read_bytes()
    verify(sha(raw) == files[1].read_text().strip() == prefix.receipt, "changed full-JAX prefix")
    m = json.loads(raw)
    verify(
        m["code"] == prefix.code
        and m["folder"] == str(prefix.folder)
        and m["arm"] == "full-" + prefix.name
        and m["finished"]
        and m["ctrl_exact"]
        and not m["release"]
        and m["runtime"]["runtime"] == log["runtime"]["runtime"]
        and m["runtime"]["launcher"] == log["runtime"]["launcher"]
        and m["restart"] == dict(file=RESTART, state=END, clock=17520, leaves=373)
        and m["1961"]["plain"]["digests"][-1] == m["1961"]["watch"]["digests"][-1] == END,
        "native anchor",
    )
    parent_inputs(m["input"], log["input"], prefix, years=years)
    log["prefix"] = dict(receipt=prefix.receipt, code=prefix.code, december=m["restart"], folder=str(prefix.folder))
    daily = pkg.read_npz(files[3], m["files"]["daily"])["days"]
    verify(daily.shape == (422, 10) and hybrid_run.audit(daily, 0.0) == m["audit"], "native prefix")
    original = bridge_cold_native.packet

    def capture(path, first):
        log["cold_step"] = native_capture.first_packet_digest(first)
        verify(log["cold_step"] == STEP1, "first-step fields")
        return original(path, first)

    t0 = time.perf_counter()
    with patch.object(bridge_cold_native, "packet", capture):
        cold, evidence = bridge_cold_native.first_day(ctx.config_path, ctx, folder)
    log.update(cold_s=time.perf_counter() - t0, origin=evidence)
    scientific = {k: v for k, v in evidence.items() if k != "first_half_hour_sha"}
    verify(scientific == {k: v for k, v in m["origin"].items() if k != "first_half_hour_sha"}, "cold fields")
    equal(native.reading(cold), pkg.read_npz(files[4], m["files"]["cold"])["days"], "cold output")
    # This run owns fresh path metadata, including its own run_id. No
    # numeric leaf, including either clock cursor, comes from that layout.
    layout = d.fast_state_from_previous_packet(cold.day_end_state)
    decoded = unpack(layout, pkg.read_npz(files[2], RESTART))
    dec = d.previous_packet_from_fast_state(jax.device_put(decoded))
    verify(packet_key(dec, 1961, 365) == END, "December 1961")
    log["binding"] = dec.source_clock_runtime.binding.run_id
    log["cold_day"] = packet_key(cold.day_end_state, 1961, 1)
    print("native parent verified", END, log["cold_s"], flush=True)
    return m, daily, cold.day_end_state, dec


def fields(p):
    """Read only. The established PFT14 and thaw-depth checks still apply."""
    s = p.fields_by_component
    h = s["hydrol_previous_step_state"]
    np.testing.assert_array_equal(h["snowdz"], 0)
    result = dict(
        bridge_cold_audit.packet_fields(p),
        liquid=h["mcl"][0, :, 3],
        frozen=h["profil_froz_hydro_ns"][0, :, 3],
        altmax=np.asarray(s[SLOW]["altmax"])[0, [0, 13]],
    )
    return {k: np.asarray(v) for k, v in result.items()}


def january(config, ctx, dec, year, days, log, cache):
    start = time.perf_counter()
    options = log["input"]
    record = log["january"][year - 1961]
    info = dict(year=year, prior=packet_key(dec, year - 1, 365))
    old = log["years"][str(year - 1)]
    verify(old["final"] == info["prior"], "previous year")
    retained = cache[AnnualLoadedBlock]
    retained.begin_year(year)
    with reuse_year_start_lowerings(cache):
        context = d.prepare_paper_1961_driver_context(
            config, year=year, used_run_def_path=ctx.run_def_path, reference_run_dir=ctx.reference_run_dir
        )
        first = transition(config, context, dec, year, 1)
    verify(first.ready_for_day_end_state, "annual restart refused")
    packet = first.day_end_state
    jax.block_until_ready(packet.fields_by_component)
    info["first"] = packet_key(packet, year, 1)
    active = first.prepared_context
    verify(
        not active.hydrol_tides and d._source_clock_setup(active).forcing_year == record["year"] == year,
        "specialization / forcing year",
    )
    for c in (context, active):
        verify(native_return.effective(c, options["parameters"], options["arjv"]) == options["effective"], "parameters")
    # Same checks as hybrid_run.source_year, using already authenticated raw columns.
    forcing = d._paper_compiled_forcing_day(active, year=year, start_tstep=0, steps_per_stomate=48)
    native.verify_weather(forcing, days, 365 * (year - 1961), 1)
    hybrid_run.check_year(forcing, year, record["co2"])
    verify(
        len(record["first_forcing"]) == 14
        and all(
            sha(np.ascontiguousarray(getattr(forcing, k)).tobytes()) == pin
            for k, pin in record["first_forcing"].items()
        ),
        "first-day weather",
    )
    info["day1"] = np.asarray(hybrid_run.daily(first))
    jax.effects_barrier()
    retained.observe_startup()
    d.release_driver_jit_caches(year=year, boundary="before_later_day_blocks")
    info["startup_s"] = time.perf_counter() - start
    print("first", year, info["first"], info["startup_s"], flush=True)
    return active, packet, info


def executable(config, options, block, cache, info):
    """Preserve hybrid_check.build's argument order and unmodified native daily scan.

    Match orchestration._compile_annual_clock_bound_kernel (11591–11625).
    Here the state lives inside a named block rather than argument zero.
    Only static compiler metadata can be rebound, after admit has checked
    the live source clock. Never replace the actual timestamps or payload.
    """
    context = options["context"]
    tables = options["prebound_hydrol_runtime_static_tables"]
    dispatch = tuple(sorted(options["daily_carbon_dispatch"].items()))
    identity = d._later_day_compilation_identity(context)
    key = (
        identity,
        str(config),
        int(tables.mineral.imin),
        int(tables.mineral.imax),
        dispatch,
        jax.config.jax_enable_x64,
        jax.config.jax_default_matmul_precision,
        jax.config.jax_default_device,
    )
    binding = block.state.source_clock_runtime.binding
    retained = cache[AnnualLoadedBlock]
    scale = np.ones(4)

    def inputs(part, target):
        if binding != target:
            part = part._replace(state=d._block_state_with_binding(part.state, target))
        return None, scale, None, part

    def layout(target):
        args, tree = jax.tree.flatten(inputs(block, target))
        return tree, tuple(jax.typeof(v) for v in args)

    before = time.perf_counter()
    saved = cache.get(executable)
    reuse = saved is not None and key == saved[0] and layout(saved[1]) == saved[2]
    if not reuse:
        cache.pop(executable, None)
        retained.clear("new_daily_specialization")
        predict = hybrid_block.evaluator(config, options, readout=hybrid_run.daily)
        lowered = jax.jit(checkify.checkify(predict)).lower(*inputs(block, binding))
        saved = cache[executable] = (key, binding, layout(binding), lowered)
    _, compiled_binding, _, lowered = saved
    middle = time.perf_counter()
    print("lower", info["year"], reuse, middle - before, identity.hex(), flush=True)
    fn = retained.select(lowered)
    info.update(
        build=dict(
            static=identity.hex(),
            reuse=reuse,
            lower_s=middle - before,
            load_s=time.perf_counter() - middle,
            retained=retained.executable is not None,
            rebound=binding != compiled_binding,
        )
    )

    def call(part):
        verify(part.state.source_clock_runtime.binding == binding, "invalid live binding")
        error, (state, value) = fn(*inputs(part, compiled_binding))
        error.throw()
        if compiled_binding != binding:
            state = d._block_state_with_binding(state, binding)
        return jax.block_until_ready((state, value))

    return call


def overlap(log, info, rows, parent, original, folder):
    """The prior full-JAX check has day one plus two complete blocks (422 days total)."""
    data = np.vstack(rows)
    verify(
        data.shape == (57, 10)
        and info["first"] == parent["1962"]["annual"]["actual"]
        and info["digests"] == parent["1962"]["plain"]["digests"],
        "native prefix states",
    )
    equal(data, original[365:], "native prefix days")
    saved = column.save(folder, log, "overlap", dict(days=data))
    equal(saved["days"], data, "overlap readback")
    log["overlap"] = dict(states=[info["first"], *info["digests"]], start=17521, end=20256, days=57)
    log["ctrl_exact"] = True
    print("verified overlap through 1962 day 57", flush=True)


def integrate(config, active, first, info, days, log, folder, parent, original, cache):
    year = info["year"]
    t0 = time.perf_counter()
    data, options = hybrid_block.admit(config, active, first, year, 364)
    verify(data.forcing.watchout is None and jax.device_count() == 1, "unexpected scan")
    native.verify_weather(data.forcing, days, 365 * (year - 1961) + 1, 364)
    hybrid_run.check_year(data.forcing, year, log["january"][year - 1961]["co2"])
    for key in ("salinity", "tide_height"):
        static = np.asarray(getattr(data.forcing, key)).reshape(364, 48, -1)
        verify(
            np.all(static == static[0])
            and sha(np.ascontiguousarray(static[0]).tobytes()) == log["january"][year - 1961]["first_forcing"][key],
            "static forcing " + key,
        )
    data = jax.block_until_ready(jax.device_put(data))
    carry = data.state
    info.update(admit_s=time.perf_counter() - t0, digests=[], timings=[])
    rows = [info.pop("day1")]
    for i in range(0, 364, 28):
        part = jax.block_until_ready(hybrid_run.section(data, carry, i, 28))
        if not i:
            run = executable(config, options, part, cache, info)
        (carry, out), timing = hybrid_run.measured(run, part)
        p = d.previous_packet_from_fast_state(carry)
        info["digests"].append(packet_key(p, year, i + 29))
        info["timings"].append(timing)
        rows.append(np.asarray(out))
        if year == 1963 and i == 0:
            # One ordinary, freshly lowered block outside the annual cache.
            # Neither this check nor its endpoint becomes a predecessor.
            del run
            cache[AnnualLoadedBlock].clear("unbound_control")
            d.release_driver_jit_caches(year=year, boundary="unbound_control")
            live, info["control_build"] = hybrid_check.build(
                hybrid_block.evaluator(config, options, readout=hybrid_run.daily), (None, np.ones(4), None, part)
            )
            (other, values), info["control_time"] = hybrid_run.measured(live, None, np.ones(4), None, part)
            equal(out, values, "unbound day values")
            info["control"] = native_capture.packet_control(p, d.previous_packet_from_fast_state(other))
            verify(info["control"]["identical"], "clock specialization affected state")
            del live, other, values
            d.release_driver_jit_caches(year=year, boundary="control_checked")
            run = executable(config, options, part, cache, info.setdefault("reopen", dict(year=year)))
            print("verified unbound 1963 day 2-29", flush=True)
        if year == 1962 and i == 28:
            overlap(log, info, rows, parent, original, folder)
    info["final"] = info["digests"][-1]
    return carry, np.vstack(rows)


def seal(folder, log, info, table, dawn, end, previous_live):
    """Write a complete native checkpoint and both endpoint projections per year.

    Reading bytes is compulsory. Continuation uses only the live native state.
    Each seal in the independent journal can be checked after a time limit.
    """
    import resource

    year = info["year"]
    verify(table.shape == (365, 10), "incomplete year")
    info["audit"] = hybrid_run.audit(table, previous_live)
    dec = d.previous_packet_from_fast_state(end)
    verify(packet_key(dec, year, 365) == info["final"], "last step changed")
    arrays = dict(days=table, **native_capture.freeze(end))
    for name, p in (("first", dawn), ("last", dec)):
        arrays.update({name + "." + k: v for k, v in fields(p).items()})
    key = f"y-{year}"
    saved = column.save(folder, log, key, arrays)
    decoded = unpack(end, {k: v for k, v in saved.items() if k.startswith("leaf")})
    verify(packet_key(d.previous_packet_from_fast_state(decoded), year, 365) == info["final"], "restart integrity")
    info["file"] = log["files"][key]
    info.update(rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, maps=process_mapping_count())
    log["years"][str(year)] = info
    log["through"] = year
    line = json.dumps(info, allow_nan=False, sort_keys=True)
    with (folder / "years.jsonl").open("a" if year > 1961 else "x", encoding="ascii") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print("sealed", year, info["file"], info["audit"]["endpoint"], info["rss_kib"], flush=True)
    return dec


def extend(folder, ctx, days, log, prefix=CROSS):
    config = ctx.config_path
    m, daily, cold, dec = origin(ctx, folder, log, prefix)
    log["years"] = {}
    info = dict(year=1961, first=log["cold_day"], final=END, prior=None, digests=m["1961"]["plain"]["digests"])
    dec = seal(folder, log, info, daily[:365], cold, d.fast_state_from_previous_packet(dec), 0.0)
    history = [daily[:365]]
    del cold
    d.release_driver_jit_caches(year=1961, boundary="prefix_checked")
    retained = AnnualLoadedBlock.on_single_linux_cpu()
    verify(retained is not None, "single CPU admission")
    cache = {AnnualLoadedBlock: retained}

    def left():
        return int(os.environ["WINTER_END"]) - time.time()

    for year in range(1962, 2011):
        budget = (
            480
            if year <= 1964
            else max(200, 1.65 * max(log["years"][str(y)]["cost_s"] for y in range(max(1963, year - 3), year)))
        )
        if left() < budget + 140:
            log["stop"] = dict(reason="preserve_time_for_readback", year=year, left=left(), need=budget + 140)
            break
        t0 = time.perf_counter()
        active, first, info = january(config, ctx, dec, year, days, log, cache)
        carry, table = integrate(config, active, first, info, days, log, folder, m, daily, cache)
        info["cost_s"] = time.perf_counter() - t0
        dec = seal(folder, log, info, table, first, carry, history[-1][-1, 6])
        history.append(table)
        del first, active, carry
        d.release_driver_jit_caches(year=year, boundary="annual_readback")
        print("seconds", year, time.perf_counter() - t0, "remaining", left(), flush=True)
    retained.clear("finish")
    verify(log.get("ctrl_exact") and log["through"] >= 1962, "unverified overlap")
    log["audit"] = hybrid_run.audit(np.concatenate(history), 0.0)
    log["complete_50"] = log["through"] == 2010
    log["journal"] = sha((folder / "years.jsonl").read_bytes())
    check(folder, log, prefix)


def verified_days(folder, log, prefix=CROSS):
    """Check each seal and cursor before an in-runtime or cross-host audit."""
    raw = (folder / "years.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    verify(
        sha(raw) == log["journal"]
        and log["ctrl_exact"]
        and prefix in (CROSS, REPEAT)
        and log["prefix"]["receipt"] == prefix.receipt
        and log["prefix"]["code"] == prefix.code
        # Receipts bind the exact Explore POSIX path, even with a Windows reader.
        and log["prefix"]["folder"] == prefix.folder.as_posix()
        and log["input"]["name"] == prefix.name
        and log["complete_50"] == (log["through"] == 2010)
        and 1962 <= log["through"] <= 2010
        and [r["year"] for r in rows] == list(range(1961, log["through"] + 1)),
        "journal",
    )
    prior = None
    history = []
    for row in rows:
        year = row["year"]
        key = f"y-{year}"
        verify(
            row == log["years"][str(year)]
            and row["prior"] == prior
            and row["file"] == log["files"][key]
            and row["digests"][-1] == row["final"]
            and len(row["digests"]) == 13,
            "handoff",
        )
        values = pkg.read_npz(folder / (key + ".npz"), row["file"])
        verify(
            int(values["first.column.clock"]) == (year - 1961) * 17520 + 48
            and int(values["last.column.clock"]) == (year - 1960) * 17520
            and values["days"].shape == (365, 10),
            "actual year",
        )
        history.append(values["days"])
        if year == 1963:
            verify(row["control"]["identical"] and row["control"]["actual"] == row["digests"][0], "live control")
        prior = row["final"]
    total = np.concatenate(history)
    equal(total[365:422], pkg.read_npz(folder / "overlap.npz", log["files"]["overlap"])["days"], "overlap drift")
    verify(sha((folder / "step1.pkl").read_bytes()) == log["origin"]["first_half_hour_sha"], "cold file")
    return total


def check(folder, log, prefix=CROSS):
    total = verified_days(folder, log, prefix)
    verify(log["audit"] == hybrid_run.audit(total, 0.0), "full readback")
    print("native chain read", log["through"], log["complete_50"], log["audit"]["endpoint"], flush=True)
