"""Minimal independent native supervision for the three missing research witnesses.

Use original full-JAX checkpoints only for the two non-contiguous leaf-decline
windows. Neither model is initialized with the other's state. No new cache.
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import bridge_cold_native, hybrid_run, multisoil_control, native_return
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, sha, transition, verify

from .. import native_capture as capture
from .. import native_cycle
from ..supply.quota import RT
from ..winter import native
from . import qualification, records

# Independent Linux years already authenticated in independent-01. These
# inputs are previous native December packets, never projected state vectors.
PREVIOUS = {
    1968: "b27a645fc6190813a0c11146c9f41c542c514e03c5af28884ff11dbae28ab3c2",
    1973: "d4051cab4e7f1f4c8cf6d0113c8170ce540200faf05969b4ad845197480cb270",
}
SOURCES = {
    "snow319": ("319.0-057.0", "effcfc6c54ba3fc479c7ae8ebcf95c2c04eedc8577ac661fc04649af08c0289e"),
    "snow329": ("329.0-053.0", "ae96a4757a9847cf4bdadbfb13bf58922ccb5e37df0feebfcc765b3436d951d3"),
    "leaf221": ("221.0-107.0", "ba78081589a020ea792d7947c4b65c8a64a3594a6a226fb8fca03ad7b9b2c276"),
}
PIN = "d8b081063ab274433cbd048d246061269ed1174b130a8ee406f78279e688a75d"
TRANSFER = RT / "transfer/compact-renew-7ad17f81/leaf-01"


def prepare(folder):
    """Read the local archive and copy only two digest-checked native predecessors."""
    from . import native_index as idx

    plan, origins = idx.inventory()
    site = qualification.LEAF
    entry = records.data(folder.parent.parent / "independent-01/index.json", PIN)[site]
    base, m = idx.references.resolve(idx.ROOT.parents[2], plan["sites"][site], origins)
    verify(
        entry["role"] == "train" and entry["platform"] == "Linux" and m["years"] == entry["annual"], "original chain"
    )
    verify(folder.resolve() == folder and folder.name == "leaf-01", "new transfer directory")
    folder.mkdir()
    for year, token in PREVIOUS.items():
        ref = str(year - 1)
        path = base / ref
        meta = records.data(path / "year.json", token)
        verify(entry["annual"][ref] == token and meta["site"] == site and meta["year"] == year - 1, "wrong leaf year")
        prev = pairs.checkpoint(path, "final", meta["final"], native_cycle.previous_clock(year), 17519, meta["njsc"])
        verify(digest_state(prev) == meta["final_state"], "previous final")
        out = folder / ref
        out.mkdir()
        for name, pin in (("year.json", token), ("final.pkl", meta["final"])):
            source = path / name
            verify(source.resolve() == source and sha(source.read_bytes()) == pin, "source changed")
            verify(records.write(out / name, source.read_bytes()) == pin, "written predecessor")
            print(pin, ref + "/" + name)


def load_previous(year, physical):
    directory = TRANSFER / str(year - 1)
    m = records.data(directory / "year.json", PREVIOUS[year])
    verify(m["site"] == qualification.LEAF and m["year"] == year - 1 and m["njsc"] == 2, "previous site")
    weather = physical["weather"][year - 1962]
    verify(
        m["last_clock"] == native_cycle.previous_clock(year)
        and m["before"] == m["after"] == physical["effective"]
        and m["deck_sha256"] == physical["deck"]
        and m["parameters"] == physical["parameters"]
        and m["arjv"] == physical["arjv"]
        and m["forcing_sha256"] == weather["original_sha"]
        and m["year"] == weather["year"],
        "different predecessor",
    )
    source = directory / "final.pkl"
    verify(source.resolve() == source and source.stat().st_size < 2**20, "annual input")
    packet = pairs.checkpoint(directory, "final", m["final"], native_cycle.previous_clock(year), 17519, 2)
    verify(not driver.driver_year_handoff_state_gaps(packet) and digest_state(packet) == m["final_state"], "handoff")
    return packet


def first(ctx, year, previous, log, folder, *, watch):
    """Use both native entry points. Do not use a daily table as a restart."""
    cfg = ctx.config_path
    if year == 1961:
        verify(previous is None, "cold start")
        if watch:
            result, packets, trace, one = capture.cold_observation(cfg, ctx)
            start = packets[0]
            state = result.first_day_end_state
            context = result.prepared_context
        else:
            result, log["origin"] = bridge_cold_native.first_day(cfg, ctx, folder)
            start = pairs.checkpoint(folder, "step1", log["origin"]["first_half_hour_sha"], 1, 0, log["input"]["njsc"])
            one = np.asarray(hybrid_run.daily(result))
            trace = []
            state = result.day_end_state
            context = result.prepared_context
        inlet = capture.first_packet_digest(start)
    else:
        verify(
            int(previous.source_clock_runtime.last_applied_istp) == native_cycle.previous_clock(year)
            and int(previous.tstep) == 17519
            and not driver.driver_year_handoff_state_gaps(previous),
            "previous clock",
        )
        inlet = digest_state(previous)
        setup = driver.prepare_paper_1961_driver_context(
            cfg, year=year, used_run_def_path=ctx.run_def_path, reference_run_dir=ctx.reference_run_dir
        )
        trace = []
        manager = (
            patch.object(driver, native.HOOK, capture.hook(getattr(driver, native.HOOK), trace))
            if watch
            else nullcontext()
        )
        with patch.dict(driver._COMPILED_SECHIBA_SCAN_CACHE, {}, clear=True), manager:
            result = transition(cfg, setup, previous, year, 1)
            jax.effects_barrier()
        verify(result.ready_for_day_end_state, "annual transition")
        state, context = result.day_end_state, result.prepared_context
        one = np.asarray(hybrid_run.daily(result))
    p = log["input"]
    verify(native_return.effective(context, p["parameters"], p["arjv"]) == p["effective"], "parameter drift")
    verify(
        int(state.source_clock_runtime.last_applied_istp) == (year - 1961) * 17520 + 48
        and len(trace) == (48 if watch else 0),
        "day one",
    )
    return context, state, one, trace, inlet


def year_run(folder, ctx, days, m, year, prev, *, watch, count):
    mode = "watch" if watch else "plain"
    record = m.setdefault(str(year), {}).setdefault(mode, {})
    native_cycle.release()
    p, state, one, trace, record["initial"] = first(ctx, year, prev, m, folder, watch=watch)
    startday = (year - 1961) * 365
    anchor = m["january"][year - 1961]
    verify(anchor["year"] == year, "wrong annual forcing")
    f = driver._paper_compiled_forcing_day(p, year=year, start_tstep=0, steps_per_stomate=48)
    hybrid_run.check_year(f, year, anchor["co2"])
    native.verify_weather(f, days, startday, 1)
    # The cold scaffold handles low wind in its own initialization. This
    # compares raw source-clock inputs, before any first-step transformation.
    record["first"] = digest_state(state)
    print("first", year, watch, record["first"], len(trace), flush=True)
    native_cycle.release()
    later, extra, carry = capture.after_first(
        ctx.config_path, p, state, year, anchor, days, record, observe=watch, count=count, block=28, explicit=True
    )
    ledger = np.vstack([one, later])
    initial = 0.0 if prev is None else float(np.sum(prev.fields_by_component[SLOW]["biomass"][0, 13]))
    record["closure"] = hybrid_run.audit(ledger, initial)
    record["daily"] = sha(ledger.tobytes())
    record["end"] = digest_state(driver.previous_packet_from_fast_state(carry))
    if watch:
        observed = capture.stack(trace + extra)
        np.testing.assert_array_equal(observed["clock"], startday * 48 + np.arange(1, len(ledger) * 48 + 1))
        return carry, ledger, observed
    return carry, ledger, None


def one_year(folder, ctx, days, m, year, left, right, *, sample=False):
    """Two independently advanced arms. The watched successor uses its own reread predecessor."""
    count = 28 if sample else 364
    if not sample:
        plain, daily, _ = year_run(folder, ctx, days, m, year, left, watch=False, count=count)
    watch, table, x = year_run(folder, ctx, days, m, year, right, watch=True, count=count)
    entry = m[str(year)]
    if not sample:
        p, q = entry["plain"], entry["watch"]
        digests = ["initial", "first", "daily", "end"] + [
            str((year - 1961) * 17520 + (i + 1) * 48) for i in range(28, count + 1, 28)
        ]
        delta = multisoil_control.delta(dict(days=daily), dict(days=table))
        entry["delta"] = delta
        entry["different"] = [k for k in digests if p[k] != q[k]]
        entry["identical"] = not delta["bits_different"] and not entry["different"]
        verify(entry["identical"], ("observer changed trajectory", year, entry["different"]))
    startday = (year - 1961) * 365
    targets, sl = qualification.select_targets(x, table, start_day=startday)
    verify(
        sl == slice(0, len(table))
        and len(targets) == 15
        and sum(v.size for v in targets.values()) == len(table) * 1235,
        "targets",
    )
    entry["snow_steps"] = int((x["snowdz"] > 0).any(1).sum())
    entry["terminal_supply"] = {k: float(x["exit_" + k][-1]) for k in ("humrel", "qsurf")}
    for key in ("humrel", "qsurf"):
        if str(year - 1) in m:
            np.testing.assert_array_equal(x[key][0], m[str(year - 1)]["terminal_supply"][key])
    small = {
        k: x[k]
        for k in (
            "clock",
            "soilflx",
            "soilcap",
            "surface",
            "snowdz",
            "gpp",
            "liquid",
            "frozen",
            "us",
            "temperature",
            "pcapa_en",
            "exit_humrel",
            "exit_qsurf",
        )
    }
    small.update(step_roots=x["roots"], step_mc=x["moisture"])
    # Save the observed values once. The reader sees explicit clocks and original native daily columns.
    records.save(folder, m, "native-" + str(year), dict(days=table, **targets, **small))
    print("captured", year, len(table), entry["snow_steps"], entry.get("identical"), flush=True)
    if year == 1961:
        fresh = capture.restart(watch, folder, "restart", m)
        return (
            None if sample else driver.previous_packet_from_fast_state(plain)
        ), driver.previous_packet_from_fast_state(fresh)
    return None, None


def measure(folder, ctx, days, m, *, late=False, sample=False):
    years = list(PREVIOUS) if late else [1961, 1962]
    left = right = None
    if late and sample:
        # Verify the second input too, without integrating it.
        load_previous(years[1], m["input"])
    for year in years[:1] if sample else years:
        if late:
            left, right = load_previous(year, m["input"]), load_previous(year, m["input"])
        left, right = one_year(folder, ctx, days, m, year, left, right, sample=sample)
    m["ctrl_exact"] = not sample and all(m[str(y)]["identical"] for y in years)
    m["test_only"] = sample


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    prepare(ap.parse_args().folder)
