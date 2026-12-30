"""Free CPU test only. Observe two windows of the signed df0319fd trajectories."""

import argparse
import gc
import os
import platform
import tempfile
import time
import zipfile
from pathlib import Path

import jax
import numpy as np

from research.compact_physics import activity, phase_long
from research.compact_physics.physical import core, inputs, station
from research.compact_physics.renewal import annual, events, records, witness
from research.compact_physics.supply import quota, remote
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, daily_labels, teacher50_source
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import sha, verify

PHYSICAL = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
CASES = {
    "005.0-069.0": (1961, "27a6e577c3f3a2dd16e88072eb068ea99037207885aa9ce00f89288519cea2d6"),
    "305.0-097.0": (1966, "e8ca417f065f02229f3a7d20e5421b9494d4950ff624a1f0bb49a86f6f4696b8"),
}
OUT = quota.RT / "outputs/research/compact-d16b-a9ecbc05"


def at(rows, i):
    return {k: np.asarray(v[i]) for k, v in rows.items()}


def source(site, record, folder):
    first, pin = CASES[site]
    offset = first - 1961
    archive = inputs.OUTPUT / "panel-01/train" / site / "column.zip"
    with station.bundle(archive, PHYSICAL, site, "train", expected=pin) as (m, read, _):
        verify(m["status"] == "complete" and m["strict_water"] and m["validated_days"] == 18250, "panel")
        dec, jan, history = read("dec"), read("jan"), read("history")
        verify(len(dec) == len(jan) == 70 and m["closure"]["last_clock"] == 876000, "signed annual restart")
    meta = {}
    assets = inputs.PaperAssets()
    verify(assets.scope[site]["role"] == "train", "train")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        static, drive = assets.bind(site, Path(tmp), meta, offset + 5)
    with zipfile.ZipFile(inputs.TR / "decks.zip") as z:
        deck = z.read(site + ".def")
    verify(core.binding(static, deck, meta) == m["initial"], "cold schema")
    verify(core.weather(drive) == offset + 5, "weather length")
    template = m["input"]
    for name in template.keys() - {"days_digest", "weather"}:
        verify(records.encode(meta[name]) == records.encode(template[name]), "cold " + name)
    verify(records.encode(meta["weather"]) == records.encode(template["weather"][: offset + 5]), "forcing origin")
    days = annual.frame(drive, offset * 365, (offset + 5) * 365)
    cold = activity.origin(static["site"], static["column"])
    start = cold if not offset else activity.restore(at(dec, offset - 1), offset * 17520, cold)
    record.update(
        physical=PHYSICAL,
        panel=pin,
        panel_journal=sha(records.encode(m)),
        reference=m["files"]["dec"],
        start_from="empty origin" if not offset else "dec[4] before 1966 firstcall",
        first=first,
        last=first + 4,
        before=int(start.clock),
        after=int(days.end_clock[-1]),
        input=meta,
    )
    lo, hi = offset * 365, (offset + 5) * 365
    reference = {k: v[lo:hi] for k, v in history.items()}
    return static, days, start, dec, jan, reference


def force(static, days, meta, first):
    weather = dict(
        days.air._asdict(),
        istp=days.end_clock[:, None] - np.arange(47, -1, -1),
        new_year=days.new_year,
        precip_snow=days.precip_snow,
        salinity=np.array([meta["salinity"]]),
        tide_height=static["site"].tide,
    )
    years = [
        dict(
            year=r["year"],
            co2=r["co2"],
            days=365,
            first=(r["year"] - 1961) * 17520 + 1,
            last=(r["year"] - 1960) * 17520,
            forcing_sha256=r["original_sha"],
            first_forcing=r["first_forcing"],
        )
        for r in meta["weather"][-5:]
    ]
    checked = teacher50_source.check_weather(weather, years, static, first_year=first)
    np.testing.assert_array_equal(checked.met, days.met)
    return weather, years


def strict(label, a, b, record):
    outcome = control.delta(a, b)
    record[label] = outcome
    verify(not outcome["bits_different"], (label, outcome))


def replay(site, state, params, segment, run, mode):
    msg, z, part = annual.kernel(site, state, params, segment, run, mode=mode)
    verify(msg is None, (mode, msg))
    return z, part


def control_fields(state, daily, edge, dawn):
    return dict(
        **pkg.flatten(daily),
        **{k: edge[k] for k in (*origin.END, "veget", "liquid", "frozen")},
        **pkg.flatten(dict(final=state, dawn=dawn)),
    )


def history_fields(daily, edge, stats, amount, establish):
    # annual.packet inserts the seed at its first row. For a mid-window the native
    # source is absent. Assemble the ten actual columns explicitly for either case.
    source = np.where(daily.clock == 48, amount, 0.0)
    verify(np.count_nonzero(source) == int(establish), "one establishment")
    ledger = np.column_stack((daily.obs, daily.carbon.live_carbon, source, daily.carbon.death, daily.carbon.turnover))
    return dict(
        days=ledger,
        carbon=edge["carbon"],
        clock=daily.clock,
        heat_min=daily.ledger.heat_min,
        vegetation=edge["veget"],
        growth_water=daily.carbon.growth_water,
        uncut=daily.carbon.maintenance_uncut,
        soil=daily.ledger.soil,
        energy=daily.ledger.energy,
        active_roots=daily.ledger.active_roots,
        **stats,
    )


def years(mode, home, record, static, days, start, dec, jan, history, controls):
    first = record["first"]
    state = start
    site, params = static["site"], static["params"]
    sets, rows = [], []
    uncut = None
    for j in range(5):
        year = first + j
        i = year - 1961
        cold = not i
        previous = jax.device_get(state)
        segment = annual.frame(days, j * 365, (j + 1) * 365)
        report = {"year": year}
        record[mode].append(report)
        if cold:
            _, err, state, part = annual.starts(static, days, record, mode)
            verify(err is None, ("establishment", err))
            start_day = jax.device_get(state)
            state, tail = replay(site, state, params, annual.frame(segment, 1, 365), record, mode)
            daily, edge, stats, _, extra = phase_long.combine([part[:5], tail[:5]])
            del part, tail
        else:
            state, part = replay(site, state, params, segment, record, mode)
            daily, edge, stats, _, extra, start_day = part
            del part
        end = jax.device_get(state)
        verify(int(end.clock) == 17520 * (i + 1) and int(previous.clock) == 17520 * i, "annual clock")
        data = control_fields(end, daily, edge, start_day)
        if mode == "plain":
            controls.append(data)
        else:
            strict("ordinary", controls[j], data, report)
            strict("january", at(jan, i), pkg.flatten(start_day), report)
            strict("december", at(dec, i), pkg.flatten(end), report)
            out = history_fields(daily, edge, stats, record["input"]["seed_gC"], cold)
            strict("history", {k: v[365 * j : 365 * (j + 1)] for k, v in history.items()}, out, report)
            for k in ("layer", "solid_input", "hydro_fraction", "thermal_fraction", *events.BAD):
                verify(not events.flag(stats["bits"], k).any(), "cold or invalid interval " + k)
            labels = dict(**pkg.flatten(daily), **phase_long.split(edge))
            verify(len(labels) == 54 and labels["ledger.heat_min"].min() > 274.15, "D16 schema or heat")
            if cold:
                origin.audit(labels, segment.end_clock, previous.column, start_day.column, end.column, static["seed"])
            else:
                daily_labels.validate(labels, segment.end_clock, previous.column)
                compact_run.audit(pkg.flatten(daily), previous.column, end.column, 0, year)
            report["balance"] = witness.balance(labels, extra, site, previous.column, segment)
            report.update(
                min_soil=float(daily.ledger.heat_min.min()),
                carbon=float(np.abs(daily.carbon.balance).max()),
                first_supply=float(labels["humrel"][0, 0]),
                first_qsurf=float(labels["qsurf"][0, 0]),
                roots_reset=float(np.max(abs(extra["roots_in"][0, 0] - previous.column.fast.soil.soil.roots))),
                signed_store=int((labels["store"] < -1e-8).sum()),
            )
            sets.append(labels)
            rows.append(pkg.flatten(end))
            # Restore from a file once at the first internal New Year, keep a
            # continuous arm for the other years and for the full plain control.
            if j == 0:
                saved = records.save(home, record, "cut", pkg.flatten(end))
                state = activity.restore(saved, (i + 1) * 17520, start)
                strict("restored", pkg.flatten(end), pkg.flatten(state), report)
            if j == 1:
                # Same label executable, same previous annual exit, no I/O.
                again, part = replay(site, uncut, params, segment, record, mode)
                strict(
                    "continued",
                    dict(**labels, **pkg.flatten(dict(final=end, jan=start_day, side=extra, stats=stats))),
                    dict(
                        **pkg.flatten(part[0]),
                        **phase_long.split(part[1]),
                        **pkg.flatten(dict(final=again, jan=part[5], side=part[4], stats=part[2])),
                    ),
                    report,
                )
                del part, again
            if j == 0:
                uncut = jax.device_put(end)
        print(mode, year, int(end.clock), daily.obs[-1, 2:4].tolist(), flush=True)
        del extra
    if sets:
        mother = phase_long.combine(sets)
        daily_labels.validate(mother, days.end_clock, start.column)
        records.save(home, record, "labels", mother)
        records.save(home, record, "annual", annual.rows(rows))


def trial(home, code, key):
    import resource
    import traceback

    tick = time.perf_counter()
    cpu = time.process_time()
    home.mkdir()
    record = dict(
        key=key,
        code=code,
        role="train",
        scope="two-window-test",
        status="error",
        release=False,
        teacher=False,
        gradient=False,
        assimilation=False,
        files={},
        builds={},
        calls=[],
        plain=[],
        witness=[],
    )
    try:
        record.update(runtime=remote.environment(), capacity=quota.capture(home, 900))
        static, days, start, dec, jan, history = source(key, record, home)
        w, yy = force(static, days, record["input"], record["first"])
        record["years"] = yy
        opt = static["site"]
        bare = opt._replace(snow={k: v for k, v in opt.snow.items() if k != "optics"})
        records.save(home, record, "origin", pkg.flatten(dict(static, site=bare)))
        records.save(home, record, "optics", pkg.flatten(opt.snow["optics"]))
        records.save(home, record, "weather", w)
        records.save(home, record, "start", pkg.flatten(start))
        record["prepared"] = time.perf_counter() - tick
        print("bound", key, record["before"], record["after"], record["prepared"], flush=True)
        controls = []
        for mode in ("plain", "witness"):
            t = time.perf_counter()
            years(mode, home, record, static, days, start, dec, jan, history, controls)
            record[mode + "_seconds"] = time.perf_counter() - t
            gc.collect()
        record["status"] = "probe"
    except Exception:
        record["error"] = traceback.format_exc()
        raise
    finally:
        record.update(
            wall_s=time.perf_counter() - tick,
            cpu_s=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        print("exit", key, record["status"], records.seal(home, record), flush=True)


def read(home, code, key):
    m, pin = records.read(home, code, key, "two-window-test", tables=True)
    verify(
        m["physical"] == PHYSICAL
        and m["panel"] == CASES[key][1]
        and m["first"] == CASES[key][0]
        and m["status"] == "probe"
        and not m["teacher"]
        and not m["gradient"]
        and len(m["witness"]) == 5,
        "reader identity",
    )
    z = records.load(home, m, "labels")
    a = records.load(home, m, "annual")
    start = records.load(home, m, "start")
    cuts = records.load(home, m, "cut")
    verify(len(start) == len(a) == 70 and len(z) == 54, "layout")
    np.testing.assert_array_equal(z["clock"], int(start["column.clock"]) + 48 * np.arange(1, 1826))
    for i in range(5):
        np.testing.assert_array_equal(z["carbon"][365 * i + 364], a["column.plant.carbon"][i])
    np.testing.assert_array_equal(a["column.clock"], z["clock"][364::365])
    verify(not control.delta(cuts, at(a, 0))["bits_different"], "read cut")
    print("verified", key, pin, records.tree_signature(z), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "read"))
    parser.add_argument("key", choices=tuple(CASES))
    parser.add_argument("code")
    parser.add_argument("serial", choices=("01", "02", "03"))
    args = parser.parse_args()
    verify(
        platform.node().split(".")[0] in {"ibtest01", "ibtest02", "ibtest03", "ibtest04"}
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and OUT.resolve(strict=True) == OUT,
        "free CPU only",
    )
    path = OUT / (args.key + "-" + args.serial)
    verify(path.resolve() == path, "no symlinks")
    (trial if args.mode == "run" else read)(path, args.code, args.key)
