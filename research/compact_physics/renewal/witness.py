"""Independent two-year zero-change arms and an actual D10 cache round trip.

The old network removes channel eight (snow). A successful read is not a
claim that its atmospheric inputs can explain a snowy trajectory.
"""

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_driver
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, phase_long, phase_reader
from ..readiness import raw
from ..supply import match, observe, portable, water
from ..supply.quota import RT
from . import annual, cohort, records

DATA = RT / "transfer/compact-supply-9b78e2782f6e/payload/data"


def chain(home, start, days, log, mode):
    """Only the labeled arm re-enters from disk before the first New Year."""
    cold, err, end, part = annual.starts(start, days, log, mode)
    verify(err is None, ("day one", err))
    fast, liquid, ice = jax.device_get(part[-1])
    first = jax.device_get(end)
    frames = [part[:-1]]
    checkpoints = dict(step=dict(fast=fast, liquid=liquid, ice=ice), first=first)
    for lo, hi in ((1, 365), (365, 730)):
        message, end, row = annual.kernel(
            start["site"], end, start["params"], annual.frame(days, lo, hi), log, mode=mode
        )
        verify(message is None, ("readout", hi, message))
        frames.append(row[:-1])
        checkpoints["d" + str(hi)] = jax.device_get(end)
        if hi == 365 and mode == "witness":
            z = records.save(home, log, "obs-1961", pkg.flatten(checkpoints["d365"]))
            end = activity.restore(z, 17520, first)
    daily, edge, _, _, extra = phase_long.combine(frames)
    daily = pkg.flatten(daily)
    common = dict(
        **daily, **pkg.flatten(checkpoints), **{k: edge[k] for k in (*origin.END, "veget", "liquid", "frozen")}
    )
    return (
        common,
        dict(**daily, **phase_long.split(edge)),
        extra,
        (cold.column, first.column, checkpoints["d730"].column),
        first,
    )


def balance(z, x, site, initial, days):
    a = {k: observe.flat(v) for k, v in x.items()}

    def flat(k):
        return observe.flat(z[k])

    t = flat("transpir")
    clocks = int(initial.clock) + np.arange(1, len(t) + 1)
    cold = initial.fast.soil
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(flat(k)[1:], a["exit_" + k][:-1])
        np.testing.assert_array_equal(a["exit_" + k][47::48], z["next_" + k])
    np.testing.assert_array_equal(a["previous_mc"][0], cold.soil.mc)
    np.testing.assert_array_equal(a["previous_mc"][1:], a["mc"][:-1])
    np.testing.assert_array_equal(a["store_in"][0], cold.store)
    np.testing.assert_array_equal(a["store_in"][1:], a["store_out"][:-1])
    np.testing.assert_array_equal(a["previous_snow"][1:], a["snow_mass"][:-1])
    np.testing.assert_array_equal(a["us_in"][0], cold.soil.us)
    np.testing.assert_array_equal(a["us_in"][1:], a["us"][:-1])
    for k, v in (("us", "us"), ("roots", "roots"), ("mc", "moisture"), ("store_out", "store")):
        np.testing.assert_array_equal(a[k][47::48], z[v])
    # New Year rebuilds root geometry but carries the previous US.
    eq = (clocks[1:] - 1) % 17520 != 0
    np.testing.assert_array_equal(a["roots_in"][1:][eq], a["roots"][:-1][eq])
    report = water.partition(
        t, a["rootsink"], a["us_in"], flat("humrel"), a["area"], roots=a["roots_in"], outgoing=a["us"], compact=True
    )
    report["energy_factors"] = water.factors(t, a["transpot"], a["beta"], a["beta_pot"], clocks)
    dz = np.asarray(site.water.dz)
    weights = (dz + np.r_[dz[1:], 0.0]) / 2
    delta = np.diff(a["mc"], axis=0, prepend=cold.soil.mc[None]) @ weights
    soil = delta - a["ground"] + a["ae"] + a["rootsink"].sum(1) + a["runoff"] + a["drainage"]
    canopy = np.diff(a["store_out"], prepend=cold.store) + flat("wet") + a["throughfall"] - days.air.precip_rain.ravel()
    snow = a["snow_mass"] - a["previous_snow"] + a["melt"] + a["vevapsno"] - days.precip_snow.ravel()
    report["errors"] = {
        "soil": water.peak(soil),
        "canopy": water.peak(canopy),
        "snow": water.peak(snow),
        "total": water.peak(soil + canopy + snow),
        "recomputed": water.peak(soil + canopy + snow - a["combined_balance"]),
        "melt_once": water.peak(a["ground"] - a["throughfall"] - a["melt"]),
        "partition": water.peak(a["potential_sub"] - a["vevapsno"] - a["subsinksoil"]),
        "evaporation": water.peak(a["vevapp"] - flat("wet") - t - flat("bare") - a["potential_sub"]),
        "daily_uptake": water.peak((a["rootsink"].sum(1) * a["area"] - t).reshape(-1, 48).sum(1)),
    }
    report["energy_peak"] = water.peak(a["energy_balance"])
    verify(max(report["errors"].values()) < 1e-8 and report["energy_peak"] < 1e-7, "energy or water")
    return report


def reread(home, log):
    record = log["witness"]
    code = portable.codec(DATA)
    prefix = record["prefix"]
    ex = code["unpack"](home / "prefix.npz", prefix["pin"])
    for name, fp in prefix["fingerprints"].items():
        verify(code["fingerprint"](net.item(ex, name)) == fp, "reader changed")
    verify(len(prefix["fingerprints"]) == 2, "conditional and joint")
    return ex


def run(home, start, days, log):
    verify(log["input"]["role"] == "train" and log["key"] in cohort.WITNESSES, "labels scope")
    n = 730
    days = annual.frame(days, 0, n)
    report = log["witness"] = dict(days=n, registered=False, training=False, labels_ready=False)
    plain, _, _, _, _ = chain(home, start, days, log, "plain")
    observed, labels, extra, states, prototype = chain(home, start, days, log, "witness")
    report["control"] = control.delta(plain, observed)
    verify(len(labels) == 54, "mother schema")
    z = records.save(home, log, "mother", labels)
    x = records.save(home, log, "side", dict(**extra, precip_snow=days.precip_snow, precip_rain=days.air.precip_rain))
    report["audit"] = origin.audit(z, days.end_clock, *states, start["seed"])
    report["side"] = observe.side({k: x[k] for k in observe.SIDE}, z)
    report["balance"] = balance(z, x, start["site"], states[0], days)
    if "history" in log["files"]:
        history = records.load(home, log, "history")
        report["vs_panel"] = control.delta(
            dict(obs=history["days"][:n, :6], carbon=history["carbon"][:n]), {k: z[k] for k in ("obs", "carbon")}
        )
    schema = portable.codec(DATA)
    entering = {k: float(getattr(states[0].fast, k)) for k in ("humrel", "qsurf")}
    report["last"] = raw.validate(schema, z, n, entering)
    fields = {k: z[k] for k in cache.TARGETS}
    report["values"] = sum(x.size for x in fields.values())
    verify(report["values"] == 1235 * n, "target count")
    # The native four-field Days still includes the true snowfall in its met tensor.
    np.testing.assert_array_equal(days.met[:, :, 8], days.precip_snow / 1800)
    d = compact_driver.Days(*days[:4])
    opt = start["site"]
    legacy = opt._replace(snow={k: v for k, v in opt.snow.items() if k != "optics"})
    example = cache.example(dict(start, site=legacy), d, fields, start["params"])
    report["cache"] = phase_reader.check_example(example, fields)
    report["prefix"] = match.prefix_codec(schema, home / "prefix.npz", example)
    new = reread(home, log)
    for k in ("humrel", "qsurf"):
        y = getattr(new.sample.target, k)
        np.testing.assert_array_equal(y[:, :47], z[k][:, 1:])
        np.testing.assert_array_equal(y[:, 47], z["next_" + k])
    np.testing.assert_array_equal(new.sample.plant[..., -1], days.new_year)
    np.testing.assert_array_equal(new.case.days.met, days.met)
    report.update(
        snow_steps=int(np.sum(days.precip_snow > 0)),
        network_snow_input=False,
        read_ok=True,
        unchanged=not report["control"]["bits_different"],
    )
    if log["key"] == cohort.WARM:
        report["vs_full"] = match.probe_delta(DATA, z, {k: x[k][365:] for k in observe.SIDE})
    return prototype
