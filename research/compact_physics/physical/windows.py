"""Re-enter an established source day after a true half-hour cut.

Independent two-year forward evidence is required first. The observed daily
scan, standalone full day, split day and file round trip are separate controls.
"""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, multisoil_control, multisoil_physical
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, phase_scan
from ..renewal import annual, records
from . import packets

CUTS = {
    "141.0-075.0": (17554,),
    "319.0-057.0": (9538,),
    "249.0-113.0": (18532,),
    "329.0-053.0": (9538,),
    "221.0-107.0": (22642,),
}
OBS = (
    "shumdiag",
    "stempdiag",
    "gpp",
    "roots",
    "us",
    "rootsink",
    "exit_humrel",
    "transpir",
    "mc",
    "liquid",
    "frozen",
    "snow_mass",
    "snowdz",
    "snowliq",
    "melt",
    "vevapsno",
    "soil_balance",
    "drainage",
    "runoff",
    "snow_balance",
    "energy_balance",
    "combined_balance",
    "store_out",
    "surface",
    "soilcap",
    "soilflx",
    "gsmean",
    "roots_in",
    "under_mcr",
)
_CACHE = {}


def view(detail):
    return {k: detail[k] for k in OBS}


def span(site, state, params, days):
    def step(s, d):
        z, (daily, _, _, detail, _) = phase_scan.advance(site, s, params, d, observe=True)
        return z, (z, daily.obs, view(detail))

    return jax.lax.scan(step, state, days)


def piece(site, state, params, day, prefix, *, stop=None):
    end, x = phase_scan.advance(site, state, params, day, observe=True, prefix=prefix, stop=stop)
    if stop is not None:
        return end, x[0], view(x[1])
    return end, x[0], view(x[3])


def execute(log, key, fn, site, *args):
    fixed = int(site.heat.njsc[0]) == 2
    handle = key + ("-fixed" if fixed else "-table")
    args = jax.device_put((site, *args))
    if handle not in _CACHE:
        f = multisoil_physical.bind2(fn) if fixed else fn
        _CACHE[handle], info = compact_run.compile_checked(f, *args)
        log.setdefault("window_builds", {})[handle] = info
    out, timing = compact_run.execute(_CACHE[handle], *args)
    log.setdefault("window_calls", []).append(dict(kernel=handle, **timing))
    return jax.device_get(out)


def cut_control(folder, log, start, days, clock):
    idx, n = divmod(clock, 48)
    verify(n and idx > 0, "intraday")
    day = jax.tree.map(lambda x: x[idx], days)
    site, params = start["site"], start["params"]
    prototype = activity.origin(site, start["column"])
    year, offset = divmod(idx, 365)
    dec, jan, hist = (records.load(folder, log, name) for name in ("dec", "jan", "history"))

    def read(rows, i):
        return {k: v[i] for k, v in rows.items()}

    def pick(rows, i):
        return jax.tree.map(lambda x: x[i], rows)

    def state(rows, i, k):
        return activity.restore(read(rows, i), k, prototype)

    def exact(x, y):
        return annual.compare(x, y)

    controls = {}
    witness = None
    if offset:
        lo = year * 365 + 1
        dawn = state(jan, year, lo * 48)
        segment = annual.frame(days, lo, lo + 364)
        last, (all_states, obs, all_steps) = execute(log, "observed", span, site, dawn, params, segment)
        controls["december"] = multisoil_control.delta(read(dec, year), pkg.flatten(last))
        controls["days"] = exact(dict(obs=hist["days"][lo : lo + 364, :6]), dict(obs=obs))
        previous = dawn if offset == 1 else pick(all_states, offset - 2)
        target = pick(all_states, offset - 1)
        witness = pick(all_steps, offset - 1)
    else:
        previous = state(dec, year - 1, idx * 48)
        target = state(jan, year, idx * 48 + 48)
    verify(int(previous.clock) == idx * 48 and int(target.clock) == (idx + 1) * 48, "window anchor")
    before = records.save(folder, log, "pre-" + str(clock), pkg.flatten(previous))
    prior = activity.restore(before, idx * 48, prototype)
    controls["previous"] = exact(previous, prior)
    direct, daily, steps = execute(log, "direct", piece, site, prior, params, day, None)
    controls["accepted_state"] = exact(target, direct)
    controls["accepted_day"] = exact(dict(obs=hist["days"][idx, :6]), dict(obs=daily.obs))
    if witness is not None:
        controls["accepted_steps"] = exact(witness, steps)
    cut, prefix, left = execute(log, "left-" + str(n), partial(piece, stop=n), site, prior, params, day, None)
    args = (start, day, log["input"]["deck"], log["code"])
    fields = packets.checkpoint(cut, prefix, *args)
    saved = records.save(folder, log, "packet-" + str(clock), fields)
    decoded, buffer = packets.restore(saved, clock, *args, prototype)
    controls["roundtrip"] = exact(dict(state=cut, partial=prefix), dict(state=decoded, partial=buffer))
    end, again, right = execute(log, "right-" + str(n), piece, site, decoded, params, day, buffer)
    combined = jax.tree.map(lambda x, y: np.concatenate((x, y)), left, right)
    controls.update(daily=exact(daily, again), exit=exact(direct, end), steps=exact(steps, combined))
    # The physical state and examples are kept even on a failed control.
    data = dict(
        **combined,
        active_moisture=combined["shumdiag"] > 0,
        **packets.atmosphere(day),
        istp=fields["istp"],
        dayno=fields["dayno"],
    )
    records.save(folder, log, "steps-" + str(clock), data)
    records.save(folder, log, "exit-" + str(clock), pkg.flatten(dict(direct=direct, restarted=end)))
    from research.monthly_coarse_graining.compact_water import weights

    gap = cut.column.fast.soil.soil.mc - cut.liquid
    ice = float(np.dot(gap, np.asarray(weights(site.water.dz))))
    positive = bool(np.any((gap > 0) & (cut.frozen > 0)))
    snow = float(cut.pack.snow[0])
    result = dict(
        clock=clock,
        cut=n,
        prior=int(previous.clock),
        end=int(end.clock),
        annual=bool(day.new_year),
        snow_mm=snow,
        snow_depth_m=float(cut.pack.snowdz.sum()),
        ice_mm=ice,
        actual_ice=positive,
        supply=float(cut.column.fast.humrel),
        snowfall_mm=float(data["snow_mm"].sum()),
        rain_mm=float(data["rain_mm"].sum()),
        snow_rate_max=float(data["Snowf"].max()),
        wet_cells=int(data["active_moisture"].sum()),
        daily_obs=daily.obs.tolist(),
        root_reset=float(abs(previous.column.fast.soil.soil.roots - data["roots_in"][0]).max()),
        water_totals={k: [float(getattr(v.ledger, k)) for v in (daily, again)] for k in ("drainage", "runoff")},
        checks=controls,
        zero_change=all(not r["bits_different"] for r in controls.values()),
    )
    log.setdefault("windows", {})[str(clock)] = result
    print("cut", log["key"], clock, snow, ice, result["zero_change"], flush=True)
    return result


def validate(log, read):
    for k in CUTS[log["key"]]:
        item = log["windows"][str(k)]
        fields = read("packet-" + str(k))
        pre = read("pre-" + str(k))
        x = read("steps-" + str(k))
        end = read("exit-" + str(k))
        packets.state_parts(packets.take(fields, "state"))
        verify(
            item["zero_change"]
            and len(pre) == 70
            and len(end) == 140
            and int(fields["k"]) == k
            and int(pre["column.clock"]) == k - k % 48
            and len(x["istp"]) == 48,
            "restart not verified",
        )
        np.testing.assert_array_equal(x["istp"], k - k % 48 + np.arange(1, 49))
        np.testing.assert_array_equal(x["active_moisture"], x["shumdiag"] > 0)
        np.testing.assert_array_equal(x["Snowf"], x["snow_mm"] / 1800.0)
        np.testing.assert_array_equal(x["weather"][:, 13], np.log1p(x["snow_mm"]))
        np.testing.assert_array_equal(packets.take(end, "direct")["column.clock"], item["end"])
        if log["key"] == "319.0-057.0":
            verify(
                item["actual_ice"] and item["snow_mm"] > 0 and item["snow_depth_m"] > 0 and item["snowfall_mm"] > 0,
                "missing snow event",
            )
        elif log["key"] == "249.0-113.0":
            verify(item["actual_ice"] and item["ice_mm"] > 0 and item["snow_mm"] == 0, "missing freeze event")
        elif log["key"] == "141.0-075.0":
            verify(
                not item["actual_ice"] and item["annual"] and item["snow_mm"] == 0 and item["root_reset"] > 0,
                "missing warm annual control",
            )
