"""One physical cold chain per station. Read one signed reference, never an Atlas state."""

import gc
import os
import tempfile
import time
import zipfile
from functools import partial
from pathlib import Path

import jax
import numpy as np

from research.compact_physics import activity, phase_long, phase_scan
from research.compact_physics.physical import core, inputs, station
from research.compact_physics.renewal import annual, campaign, events, records, witness
from research.compact_physics.source_water import contract, ledger
from research.compact_physics.supply import water
from research.monthly_coarse_graining import archive_panel, compact_run, daily_labels
from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as phys

from . import archive as ar
from .plan import FIRST, PHYSICAL, SAMPLE, require, sha

_AUDITED = {}


def reference(key, row):
    where = inputs.OUTPUT / "panel-01" / row["role"] / key / "column.zip"
    with station.bundle(where, PHYSICAL, key, row["role"], expected=row["panel"]) as (m, read, _):
        if row["role"] == "test":
            require(
                ar.VAULT in Path(os.environ["TMPDIR"]).parents and os.getenv("COMPACT_ROUTE") == "sealed",
                "sealed process",
            )
            row["days_digest"] = m["input"]["days_digest"]
        require(
            m["status"] == "complete"
            and m["validated_days"] == 18250
            and m["closure"]["last_clock"] == 876000
            and m["input"]["days_digest"] == row["days_digest"]
            and m["strict_water"] == row["strict_water"]
            and len(m["water_events"]) == row["warnings"]
            and m["input"]["njsc"] == row["njsc"],
            "reference",
        )
        require(
            all(x["passed"] and not x["bits_different"] for x in m["restarts"].values())
            and {"1961", "1990", "1995", "2009"} <= m["restarts"].keys(),
            "signed annual restart",
        )
        ref = {k: read(k) for k in ("history", "jan", "dec", "water")}
    h = ref["history"]
    vote = ledger.describe_all(ref["water"], h["bits"])
    require(vote["strict"] == m["strict_water"] and vote["warnings"] == row["warnings"], "historical audit")
    require(
        len(ref["jan"]) == len(ref["dec"]) == 70 and len(h) == 32 and h["days"].shape == (18250, 10), "signed schema"
    )
    np.testing.assert_array_equal(h["clock"], 48 * np.arange(1, 18251))
    np.testing.assert_array_equal(ref["dec"]["column.clock"], h["clock"][364::365])
    np.testing.assert_array_equal(ref["dec"]["column.plant.carbon"], h["carbon"][364::365])
    np.testing.assert_array_equal(ref["jan"]["column.plant.carbon"], h["carbon"][::365])
    return m, ref


def bind(home, assets, key, row, count, original):
    meta = {}
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        start, days = assets.bind(key, Path(tmp), meta, count)
    with zipfile.ZipFile(inputs.TR / "decks.zip") as z:
        deck = z.read(key + ".def")
    require(meta["role"] == row["role"] and core.binding(start, deck, meta) == original["initial"], "cold input")
    require(core.weather(days) == count, "source years")
    want = dict(original["input"])
    if count < 50:
        want["weather"] = want["weather"][:count]
        # The full digest is in the original journal, each individual year is pinned here.
        want["days_digest"] = meta["days_digest"]
    require(records.encode(meta) == records.encode(want), "resolved deck, parameters or input arrays")
    cold = activity.origin(start["site"], start["column"])
    opt = start["site"]
    site = opt._replace(snow={k: v for k, v in opt.snow.items() if k != "optics"})
    common = dict(
        origin=ar.packet(pkg.flatten(dict(start, site=site))), optics=ar.packet(pkg.flatten(opt.snow["optics"]))
    )
    return meta, start, days, cold, deck, common


def observations(site, state, params, days, *, policy):
    """Audit only a previously documented water-warning year, never admitted for fitting.

    The source observer runs all df0319fd finite and linear solve checks. Project
    its existing diagnostics, without enabling the strict label path or changing
    its disposition. Compare every signed residual to the original source run.
    """

    def step(s, d):
        z, (daily, _, edge, a, _) = phase_scan.advance(site, s, params, d, observe=True, water_audit=policy)
        stats, sample = events.summarize(site, d, a)
        edge.update({k: a[k] for k in (*origin.HALF_HOUR, *origin.PROFILES)})
        edge.update({k: a[k][0] for k in ("lai", "vcmax", "temp_growth")})
        return z, (daily, edge, stats, sample, {k: a[k] for k in events.SIDE}, z)

    end, history = jax.lax.scan(step, state, days)
    return end, (*history[:-1], jax.tree.map(lambda a: a[0], history[-1]))


def execute(model, old, days, log, deck, warn):
    site, params = model["site"], model["params"]
    if not warn:
        msg, z, part = annual.kernel(site, old, params, days, log, mode="witness")
        require(msg is None, ("strict physical exit", msg))
        return z, part
    require(len(days.end_clock) == 365 and int(old.clock) > 0, "unsupported cold-initial warning")
    policy = contract.PaperWater(deck, source=True)
    require(policy.deck == log["input"]["deck"], "water input")
    tag = "warning-fixed2" if int(site.heat.njsc[0]) == 2 else "warning-tables"
    args = jax.device_put((site, old, params, days))
    if tag not in _AUDITED:
        fn = partial(observations, policy=policy)
        fn = phys.bind2(fn) if tag == "warning-fixed2" else fn
        _AUDITED[tag], log["builds"][tag] = compact_run.compile_checked(fn, *args)
    (end, out), cost = compact_run.execute(_AUDITED[tag], *args)
    log["calls"].append(dict(kernel=tag, clock=int(end.clock), **cost))
    return end, jax.device_get(out)


def history(daily, edge, stats, amount):
    src = np.where(daily.clock == 48, amount, 0.0)
    days = np.column_stack((daily.obs, daily.carbon.live_carbon, src, daily.carbon.death, daily.carbon.turnover))
    return dict(
        days=days,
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


def compare(want, found):
    summary = control.delta(want, found)
    require(not summary["bits_different"], ("signed trajectory changed", summary))
    return dict(fields=summary["fields"], values=summary["values"], bits_different=0, passed=True)


def verify_balance(z, side, site, previous, period, known, stats):
    actual = {k: side[k] for k in contract.CHANNELS}
    proof = compare(known, actual)
    info = ledger.describe_all(actual, stats["bits"], int(previous.clock) + 1)
    # Source exceptions are always isolated. No replacement flux or clipped ledger.
    checks = {}
    if info["strict"]:
        b = witness.balance(z, side, site, previous.column, period)
        checks = {
            k: b[k]
            for k in ("max_supply_gap", "layer_residual", "grid_residual", "gate_disagrees", "energy_peak", "errors")
        }
        checks["factors"] = b["energy_factors"]["max_product_error"]
    else:
        for k in ("humrel", "qsurf"):
            np.testing.assert_array_equal(z[k].ravel()[1:], side["exit_" + k].ravel()[:-1])
            np.testing.assert_array_equal(z["next_" + k], side["exit_" + k][:, -1])

        def flat(k):
            return side[k].reshape((17520, *side[k].shape[2:]))

        sink = water.partition(
            z["transpir"].ravel(), flat("rootsink"), flat("us_in"), z["humrel"].ravel(), flat("area"), compact=True
        )
        checks = {k: sink[k] for k in ("max_supply_gap", "layer_residual", "grid_residual", "gate_disagrees")}
        checks["energy_peak"] = water.peak(side["energy_balance"])
        require(checks["energy_peak"] < 1e-7, "energy")
    return dict(**checks, water_signature=proof, warnings=info["warnings"], peak_mm=info["combined_balance"]["maximum"])


def full_first(site, state, params, seed, day, *, policy):
    """Bind the native CWRR readouts and the full inaugural day to the same scan.

    083 and 089 isolated one changed tsoil_month[10] when projecting a reduced
    label tuple inside the compiled cold step. Keep all source diagnostics here.
    Do not repair a result, replace a state or compute a second trajectory.
    """
    last, (daily, _, edge, d, initial) = phase_scan.advance(
        site, state, params, day, seed=seed, observe=True, water_audit=policy
    )
    stats, sample = events.summarize(site, day, d)
    return last, (daily, edge, stats, sample, contract.observations(day, d), initial), d


def extract_first(values, d):
    daily, edge, stats, sample, checks, initial = values
    side = {k: d[k] for k in events.SIDE}
    compare(checks["balances"], {k: side[k] for k in contract.CHANNELS})
    edge = dict(edge)
    edge.update({k: d[k] for k in (*origin.HALF_HOUR, *origin.PROFILES)})
    edge.update({k: d[k][0] for k in ("lai", "vcmax", "temp_growth")})
    return (*jax.tree.map(lambda a: np.asarray(a)[None], (daily, edge, stats, sample, side)), initial)


def establish(model, state, period, deck, log):
    policy = contract.PaperWater(deck, source=False)
    require(not policy.source and policy.deck == log["input"]["deck"] and int(state.clock) == 0, "strict establishment")
    site = model["site"]
    cls = int(site.heat.njsc[0])
    phys.check_texture(site, cls)
    day = jax.tree.map(lambda v: v[0], period)
    args = jax.device_put((site, state, model["params"], model["seed"], day))
    tag = "first-observed-fixed2" if cls == 2 else "first-observed-tables"
    if tag not in _AUDITED:
        fn = partial(full_first, policy=policy)
        _AUDITED[tag], log["builds"][tag] = compact_run.compile_checked(phys.bind2(fn) if cls == 2 else fn, *args)
    (end, values, d), cost = compact_run.execute(_AUDITED[tag], *args)
    log["calls"].append(dict(kernel=tag, clock=int(end.clock), **cost))
    return end, extract_first(jax.device_get(values), jax.device_get(d))


def capture_year(folder, ref, model, state, period, i, log, deck, prototype):
    idx = slice(i * 365, (i + 1) * 365)
    known = {k: v[idx] for k, v in ref["water"].items()}
    target = {k: v[idx] for k, v in ref["history"].items()}
    warn = bool(ledger.warnings(known, target["bits"]).any())
    prev = jax.device_get(state)
    require(int(prev.clock) == i * 17520, "start year")
    if i == 0:
        require(not warn, "unseen establishment warning")
        q, head = establish(model, state, period, deck, log)
        dawn = jax.device_get(q)
        compare(ar.take(ref["jan"], 0), pkg.flatten(dawn))
        state, tail = execute(model, q, annual.frame(period, 1, 365), log, deck, False)
        daily, edge, stats, _, side = phase_long.combine((head[:5], tail[:5]))
        del head, tail
    else:
        state, part = execute(model, state, period, log, deck, warn)
        daily, edge, stats, _, side, dawn = part
        del part
    end = jax.device_get(state)
    fields = pkg.flatten(end)
    require(int(end.clock) == (i + 1) * 17520 and int(dawn.clock) == i * 17520 + 48, "end year")
    note = dict(
        year=1961 + i,
        source_observation_only=warn,
        january=compare(ar.take(ref["jan"], i), pkg.flatten(dawn)),
        december=compare(ar.take(ref["dec"], i), fields),
        history=compare(target, history(daily, edge, stats, log["input"]["seed_gC"])),
    )
    labels = dict(**pkg.flatten(daily), **phase_long.split(edge))
    require(len(labels) == 54, "label count")
    daily_labels.validate(labels, period.end_clock, prev.column)
    if not i:
        origin.audit(labels, period.end_clock, prev.column, dawn.column, end.column, model["seed"])
    elif warn:
        ledger.physical(pkg.flatten(daily), prev.column, end.column)
    else:
        compact_run.audit(pkg.flatten(daily), prev.column, end.column, 0, 1961 + i)
    note["balance"] = verify_balance(labels, side, model["site"], prev, period, known, stats)
    note.update(
        first_supply=labels["humrel"][0, 0],
        first_qsurf=labels["qsurf"][0, 0],
        roots_reset=float(np.max(abs(side["roots_in"][0, 0] - prev.column.fast.soil.soil.roots))),
        min_soil=labels["ledger.heat_min"].min(),
        carbon=np.max(abs(labels["carbon.balance"])),
    )
    if i in (1, 35):
        # Detached replay from an actual disk round-trip, never injected into the forward scan.
        raw, ack = ar.packet(pkg.flatten(prev))
        cut = folder / f"restart-{i}.npz"
        ar.write(cut, raw)
        copy = activity.restore(ar.decode(cut.read_bytes(), ack), i * 17520, prototype)
        again, r = execute(model, copy, period, log, deck, warn)

        def trace(z, d, e, a, x, first):
            return pkg.flatten(dict(final=z, day=d, edge=e, bits=a, side=x, jan=first))

        note["continued"] = compare(
            trace(state, daily, edge, stats, side, dawn), trace(again, r[0], r[1], r[2], r[4], r[5])
        )
    return state, labels, fields, note


def cover_weather(days, static, meta, first):
    rows = meta["weather"]
    years = [
        dict(
            year=v["year"],
            co2=v["co2"],
            days=365,
            first=1 + (v["year"] - 1961) * 17520,
            last=(v["year"] - 1960) * 17520,
            forcing_sha256=v["original_sha"],
            first_forcing=v["first_forcing"],
        )
        for v in rows
    ]
    w = dict(
        days.air._asdict(),
        istp=days.end_clock[:, None] - np.arange(47, -1, -1),
        new_year=days.new_year,
        precip_snow=days.precip_snow,
        salinity=np.array([meta["salinity"]]),
        tide_height=static["site"].tide,
    )
    archive_panel.verify_first_fields(w, years)
    require(years[0]["year"] == first and len(years) == 5, "weather window")
    return w, years


def assess(key, first, start, aux, w, labels, static):
    mask = aux["bits"]

    def seen(*keys):
        return any(bool(events.flag(mask, k).any()) for k in keys)

    flags = dict(
        solid_input=seen("solid_input"),
        snow=seen("in_snow", "layer", "liquid_snow")
        or bool(np.any(start["pack.snow"] > 0))
        or bool(np.any(start["pack.snowdz"] > 0)),
        freeze=seen("hydro_fraction", "thermal_fraction") or bool(np.any(start["frozen"] > 0)),
        cold=bool(w["temp_air"].min() <= 273.15 or aux["heat_min"].min() <= 274.15),
        water_warning=seen("bad_soil", "bad_snow", "bad_combined"),
        independent_restriction=key in ar.HOLDS,
        dry_review=key == "331.0-067.0" and first == 1976,
    )
    require(not seen(*ledger.FATAL_BITS) and flags["solid_input"] == bool(w["precip_snow"].any()), "invalid interval")
    r = static["site"].water
    weights = (r.dz + np.r_[r.dz[1:], 0.0]) / 2
    storage = np.r_[
        start["column.fast.soil.soil.mc"] @ weights + start["column.fast.soil.store"],
        labels["moisture"] @ weights + labels["store"],
    ]
    flux = np.stack([labels[k] for k in ("wet", "bare", "transpir")], axis=-1)
    routes = np.stack([labels["ledger.runoff"], labels["ledger.drainage"]], axis=-1)
    residual = np.diff(storage) + flux.sum((1, 2)) + routes.sum(1) - w["precip_rain"].sum(1)
    peak = water.peak(residual)
    require(np.isfinite(peak), "rain ledger")
    rejected = []
    if peak >= 1e-8:
        rejected.append("rain_only_ledger")
    if np.max(abs(labels["us"].sum(1) - labels["next_humrel"])) > 1e-12:
        rejected.append("supply_sum")
    return flags, peak, rejected


def collect(path, folder, context, key, row, assets, deadline):
    tick = time.perf_counter()
    cpu = time.process_time()
    role = row["role"]
    kind = context["kind"]
    require((role == "test") == (ar.VAULT in path.parents) and role == assets.scope[key]["role"], "split route")
    firsts = FIRST if kind == "production" else FIRST[: (SAMPLE[key] - 1956) // 5]
    count = len(firsts) * 5
    original, ref = reference(key, row)
    meta, model, days, cold, deck, common = bind(folder, assets, key, row, count, original)
    require(meta["njsc"] == row["njsc"] and row["role"] == meta["role"], "role")
    static = dict(
        **context,
        key=key,
        role=role,
        njsc=row["njsc"],
        panel=row["panel"],
        panel_days=row["days_digest"],
        panel_journal=sha(records.encode(original)),
        establishment="strict_native_projection",
        fit_authorized=False,
        independent_certified=False,
    )
    m = dict(
        **static,
        windows=[],
        prepared_s=time.perf_counter() - tick,
        builds={},
        calls=[],
        water_events=original["water_events"],
        strict_water=original["strict_water"],
        input=meta,
        initial=original["initial"],
    )

    def progress(*args):
        if role != "test":
            print("progress", key, *args, round(time.perf_counter() - tick, 2), flush=True)

    progress("bound")
    state = cold
    restored = None
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z:
        for first in firsts:
            if deadline and deadline - time.time() < 105:
                raise TimeoutError("allocation reserve")
            i0 = first - 1961
            sl = slice(i0 * 365, (i0 + 5) * 365)
            start = pkg.flatten(jax.device_get(state))
            if restored is not None:
                compare(restored, start)
            window_meta = dict(meta, weather=meta["weather"][i0 : i0 + 5])
            climate, years = cover_weather(annual.frame(days, sl.start, sl.stop), model, window_meta, first)
            notes, series, ends = [], [], []
            for i in range(i0, i0 + 5):
                period = annual.frame(days, 365 * i, 365 * (i + 1))
                state, obs, exit_state, note = capture_year(folder, ref, model, state, period, i, m, deck, cold)
                notes.append(note)
                series.append(obs)
                ends.append(exit_state)
            labels = phase_long.combine(series)
            del series
            aux = {
                k: ref["history"][k][sl]
                for k in (
                    "bits",
                    "heat_min",
                    "air_min",
                    "swe_peak",
                    "swe_end",
                    "ice_peak",
                    "melt",
                    "refreeze",
                    "sub",
                    "water_peak",
                    "uptake",
                    "uptake_error",
                    "roots_first",
                    "supply_first",
                    "supply_end",
                )
            }
            flags, peak, rejected = assess(key, first, start, aux, climate, labels, model)
            reasons = ar.reasons(role, flags, rejected)
            warnings = [e for e in m["water_events"] if i0 * 17520 < e["k"] <= (i0 + 5) * 17520]
            require(
                len(warnings) == sum(v["balance"]["warnings"] for v in notes)
                and bool(warnings) == flags["water_warning"],
                "signed warning list",
            )
            report = dict(
                **static,
                status="complete",
                input=window_meta,
                first=first,
                last=first + 4,
                before=i0 * 17520,
                after=(i0 + 5) * 17520,
                years=years,
                flags=flags,
                eligible=not reasons,
                technical=True,
                reasons=reasons,
                rejected=rejected,
                rain_residual_mm=peak,
                water_events=warnings,
                strict_water=not warnings,
                start_from="empty origin" if not i0 else f"own cold chain through {first - 1}, before firstcall",
                end=ar.signature(ends[-1]),
                witness=notes,
                verified_history=True,
                full_site_water=row["strict_water"],
                negative_gpp_days=int((labels["obs"][:, 0] < 0).sum()),
                signed_store_days=int((labels["store"] < -1e-8).sum()),
            )
            # Always continue directly with this station's own state. An independent
            # read of the just-serialized checkpoint is a comparison, not an injection.
            data = dict(
                **common,
                weather=ar.packet(climate),
                start=ar.packet(start),
                cut=ar.packet(ends[0]),
                labels=ar.packet(labels),
                annual=ar.packet(annual.rows(ends)),
                aux=ar.packet(aux),
            )
            restored = ar.take(ar.decode(*data["annual"]), -1)
            compare(restored, ends[-1])
            if kind == "production" or first == SAMPLE[key]:
                m["windows"].append(ar.stage(z, report, data))
            else:
                m["sample_prefix"] = dict(first=first, last=first + 4, end=report["end"], witness=notes)
            del data, labels, obs, aux, climate
            progress(first + 4, len(reasons))
        require(int(state.clock) == count * 17520, "final clock")
        m.update(
            status="complete",
            through=1960 + count,
            wall_s=time.perf_counter() - tick,
            cpu_s=time.process_time() - cpu,
            rss_kib=campaign.usage(),
            technical=True,
        )
        m.pop("input")
        raw = ar.encode(m)
        z.writestr("station.json", raw)
        z.writestr("receipt", sha(raw) + "\n")
    with path.open("rb") as f:
        os.fsync(f.fileno())
    del ref, days, model
    gc.collect()
    return ar.verify_shard(path, key, row, kind, context["code"])
