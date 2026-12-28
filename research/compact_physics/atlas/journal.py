"""Compare a real failure on the independently evolved annual trajectories, without splicing."""

from functools import partial
from pathlib import Path

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_long, phase_scan
from . import binding, census, mechanism, screen, source

PINS = {
    "261.0-105.0": ("forward-261.0-105.0-01", "b866a8ecb803874ed546837ead6aebdc5b30f78ad0bb3440dcc8675fab3ed7ef"),
    "253.0-111.0": ("forward-253.0-111.0-01", "15d898017cf291ee4526a63044e3ed5ea8289a222699afb9b23060102f98c4e5"),
    "273.0-101.0": ("forward-273.0-101.0-02", "53babc5a3763ef3bc79e97c6503ff10e902ebd3207ee3989f6b4141453da4f62"),
    "247.0-113.0": ("forward-247.0-113.0-01", "a2e56d13702ec00cc38f84e1b3ff735517fe862e2d5ae2369e1459315c9f8f52"),
}


def times(fields):
    low = np.minimum(fields["temperature"].min(axis=1), fields["bare_temperature"].min(axis=1))
    return dict(
        thermal=fields["clock"][low <= 274.15].tolist(),
        hydro=fields["clock"][fields["frozen"].max(axis=1) > 0].tolist(),
        negative=fields["clock"][fields["gpp"] < 0].tolist(),
        min_K=float(low.min()),
        min_surface_K=float(fields["surface"].min()),
        peak_ice=float(fields["frozen"].max()),
    )


def observed(case, home, data, year, lo, n, record):
    """Resume from Compact's own year boundary. Observe [lo,n) days on its original clock."""
    verify(1961 < year <= 2010 and 0 <= lo < n <= 365, "year window")
    start, met = case.inputs(2010)
    y = year - 1961
    sl = slice(y * 365, y * 365 + n)
    days = jax.tree.map(lambda x: x[sl], met)
    primary = data["runs"]["plain"]
    record["legacy_prefix"] = {
        key: screen.legacy_snapshot(case, key, phase_long.read(home / "plain", primary, key))
        for key in case.bad["files"]
    }
    previous = phase_long.restore(phase_long.read(home / "plain", primary, str(year - 1)), y * 17520)
    site, params = start["site"], start["params"]
    operands = jax.device_put((site, previous, params, days))
    observe = partial(phase_scan.integrate, observe=True)
    fn = physical.bind2(observe) if case.weather["njsc"] == 2 else observe
    exe, record["build"] = compact_run.compile_checked(fn, *operands)
    out, record["call"] = compact_run.execute(exe, *operands)
    _, (daily, _, edge, detail, _) = jax.device_get(out)
    control_daily = phase_long.read(home / "plain", primary, "daily")
    record["daily"] = control.delta({key: v[sl] for key, v in control_daily.items()}, pkg.flatten(daily))
    lab = phase_long.read(home / "labels", data["runs"]["labels"], "labels-" + str(1965 + 5 * (y // 5)))
    begin = (y % 5) * 365
    slabs = {
        key: lab[key][begin : begin + n] for key in detail if key in lab and lab[key].shape[1:] == detail[key].shape[1:]
    }
    verify(set(slabs) == set(origin.HALF_HOUR) | set(origin.PROFILES), "missing half-hour controls")
    record["half"] = control.delta(slabs, {key: detail[key] for key in slabs})
    fields = {key: v[lo:n].reshape((-1, *v.shape[2:])) for key, v in detail.items()}
    fields["moisture"] = fields.pop("mc")
    fields["clock"] = np.arange((y * 365 + lo) * 48 + 1, (y * 365 + n) * 48 + 1, dtype=np.int64)
    return days, daily, edge, detail, fields


def run(args, record):
    s = args.case
    name, pin = args.candidate
    folder = args.root / source.OUT / name
    verify(Path(name).name == name and name.startswith("trace-" + s + "-") and len(pin) == 64, "trace request")
    trace = store.sealed(folder, pin)[0]
    case = binding.Bound(args.root, s, trace["reference"])
    case.annotate(record)
    home, data = binding.sealed(args.root, PINS[s], "forward", s)
    verify(
        case.identity == trace["identity"] == data["identity"]
        and s == trace["site"]
        and not trace["delta"]["bits_different"]
        and not trace["native_control"]["bits_different"]
        and not data["control"]["bits_different"],
        "observations changed trajectory",
    )
    for key in ("phase_scan.py", "transition.py"):
        verify(data["sources"][key] == record["sources"][key], "different Compact physics")
    native = pkg.read_npz(folder / "trace.npz", trace["trace"])
    old = args.root / source.OUT / "legacy-01"
    legacy = store.sealed(old, census.LOCAL["legacy-01"])[0]["sites"][s]
    column, forcing = mechanism.observation(old, case, legacy)
    k = legacy["day"] - 1
    days, daily, edge, detail, fields = observed(case, home, data, trace["year"], k - 1, k + 3, record)
    np.testing.assert_array_equal(days.air.temp_air[k - 1 : k + 3].ravel(), native["temp_air"])
    np.testing.assert_array_equal(native["precip_snow"], 0)
    np.testing.assert_array_equal(fields["clock"], native["clock"])
    keep = sorted((fields.keys() & native.keys()) - {"flood", "snow"})
    verify(
        {"bare_temperature", "temperature", "liquid", "frozen", "soilflx", "gpp", "us", "roots", "growth", "moisture"}
        <= set(keep),
        "thermal and uptake",
    )
    control_event = dict(old=legacy["clock"], candidate=trace["event"], kind=legacy["kind"])
    verify(legacy["clock"] == trace["event"], "event time")
    raw = {key: native[key] for key in keep}
    got = {key: fields[key] for key in keep}
    i = legacy["clock"] - trace["start"]
    fields_bad = {}
    for key, v in raw.items():
        fail = abs(got[key] - v) > 1e-8 + 1e-10 * abs(v)
        hit = np.flatnonzero(fail.reshape((len(v), -1)).any(axis=1))
        if len(hit):
            fields_bad[key] = int(fields["clock"][hit[0]])
    record.update(
        first_bad=fields_bad,
        site=s,
        identity=case.identity,
        source=PINS[s][1],
        native=args.candidate,
        legacy=census.LOCAL["legacy-01"],
        controlled=not (record["daily"]["bits_different"] or record["half"]["bits_different"]),
        event=control_event,
        native_clocks=times(raw),
        compact_clocks=times(got),
        half_hour=pairs.state_score(raw, got),
        entry=pairs.state_score(dict(carbon=np.asarray(trace["entry"])), dict(carbon=edge["carbon"][k - 1])),
        old_entry=pairs.state_score(dict(carbon=np.asarray(trace["entry"])), dict(carbon=column.plant.carbon)),
        final=pairs.state_score(dict(carbon=np.asarray(trace["exit"])), dict(carbon=edge["carbon"][k])),
        native_day=trace["native_day"],
        compact_day=daily.obs[k].tolist(),
        day_closure=float(daily.carbon.balance[k]),
        compact_before=edge["carbon"][k - 1].tolist(),
        compact_after=edge["carbon"][k].tolist(),
        native_before=trace["entry"],
        native_after=trace["exit"],
        at_event={
            key: [float(v[key][i].min()) for v in (raw, got)] for key in ("temperature", "bare_temperature", "surface")
        },
        transition_at_event=dict(
            entering=float(fields["entering"][i].max()),
            latent=float(fields["supp"][i].max()),
            thermal=float(fields["thermal_ice"][i].max()),
            frozen=float(fields["frozen"][i].max()),
        ),
        diagnostic=True,
        steps=store.saved(args.output / "compact.npz", fields),
    )
    record["weather"] = {
        str(h + 1): dict(
            swdown=float(days.air.swdown[k, h]),
            temp_air=float(days.air.temp_air[k, h]),
            humrel=float(detail["humrel"][k, h]),
            active=bool(detail["active"][k, h]),
            gpp=float(detail["gpp"][k, h]),
            gsmean=float(detail["gsmean"][k, h]),
        )
        for h in np.flatnonzero(detail["gpp"][k] < 0)
    }
    if forcing is not None:
        record["negative_day_halves"] = dict(
            legacy=forcing.gpp.tolist(), compact=detail["gpp"][k].tolist(), native=native["gpp"][48:96].tolist()
        )
    case.db.finish()
    print(s, record["controlled"], record["native_clocks"], record["compact_clocks"], record["half_hour"]["beyond"])


if __name__ == "__main__":
    experiment.execute(run, cases=PINS, candidate=True)
