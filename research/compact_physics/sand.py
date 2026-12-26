"""Targeted D5 sand windows. Never issue simulation inputs, training data or corrected states."""

import json

import numpy as np

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import compact_run, multisoil_input, multisoil_labels
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, sand_native
from .evidence import D6, Frozen

SITE = "221.0-087.0"
WINDOWS = {1961: (92, 96), 1974: (2, 18)}


def traced(site, initial, params, days):
    from research.monthly_coarse_graining import compact_model as model

    state, (rows, steps) = model.integrate(site, initial, params, days, trace=True)
    _, exchange, energy, water, heat, _, column, _ = steps
    fields = dict(
        mc=column.soil.mc,
        roots=column.soil.roots,
        us=column.soil.us,
        store=column.store,
        limit=column.limit,
        humrel=water.humrel,
        surface=energy.temp_sol,
        qsurf=energy.qsurf,
        rstruct=exchange.rstruct,
        soilflx=heat.next_state.soilflx[:, :, 0],
        temperature=heat.next_state.ptn[:, :, 0, :, 1],
        gpp=exchange.gpp,
        transpir=energy.transpir,
        bare=energy.bare,
        ae=water.ae,
        sink=water.sink,
        under=water.under,
        active=exchange.assimilate,
        ground=water.ground,
    )
    return state, rows, fields


def compact(case, year, start, weather):
    import jax

    lo, hi = WINDOWS[year]
    offset = (year - 1961) * 365
    case.read("pairs")
    labels = case.read("labels")
    path = case.paths["input"].parent / "physical-02"
    baseline, _, daily, snapshots = physical.load(path, SITE, case.pins["input"], pin=case.records["pairs"]["physical"])
    verify(
        case.records["pairs"]["labels"] == case.pins["labels"] and labels["inputs"] == case.pins["input"],
        "trained labels or forcing mismatch",
    )
    source = "day1" if year == 1961 else str(year - 1)
    first = int(year == 1961)
    state = package.rebuild(snapshots[source])["column"]
    days = compact_run.interval(weather, int(state.clock), offset + first, hi - first)
    args = jax.device_put((start["site"], state, start["params"], days))
    exe, _ = compact_run.compile_checked(traced, *args)
    (end, rows, fields), _ = compact_run.execute(exe, *args)
    fields = jax.device_get(fields)
    observed = package.flatten(jax.device_get(rows))
    check = compact_run.audit(observed, state, jax.device_get(end), first, year)
    base = {k: x[offset + first : offset + hi] for k, x in daily.items()}
    store.equal(observed, base)
    cutoff = 1965 if year == 1961 else 1975
    for stop, _, subset, _, _ in multisoil_labels.read(
        case.paths["labels"], labels, case.weather["paper"]["parameter_readback"], through=cutoff
    ):
        if stop == cutoff:
            index = (year - stop + 4) * 365
            for name in ("gpp", "transpir", "bare", "active"):
                np.testing.assert_array_equal(fields[name], subset[name][index + first : index + hi], strict=True)
            for key in ("humrel", "qsurf"):
                expected = subset[key][index + first : index + hi]
                np.testing.assert_array_equal(fields[key][:, :-1], expected[:, 1:], strict=True)
                np.testing.assert_array_equal(fields[key][:, -1], subset["next_" + key][index + first : index + hi])
    check.update(
        daily_exact=len(observed),
        half_hour_exact=["gpp", "transpir", "bare", "active", "humrel", "qsurf"],
        source=source,
        snapshot=baseline["files"][source],
        physical=case.records["pairs"]["physical"],
        source_clock=[(offset + lo - 1) * 48 + 1, (offset + hi) * 48],
    )
    data = {k: a[lo - first - 1 :].reshape((-1,) + a.shape[2:]) for k, a in fields.items()}
    data["swdown"] = weather.air.swdown[offset + lo - 1 : offset + hi].reshape(-1)
    data["rain"] = weather.air.precip_rain[offset + lo - 1 : offset + hi].reshape(-1)
    return data, observed["obs"], check


def run(args, record):
    """Capture D5 independent traces with the original cold/annual origins, one process per native year."""
    verify(not D6, "D5 only")
    case = Frozen(args.root, SITE)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "runtime")
    record.update(site=SITE, mode="diagnostic_only", identity=case.identity, deck=case.deck_record, windows={})
    years = WINDOWS if args.case == "compact" else (int(args.case),)
    start, weather, _, _ = multisoil_input.load(case.paths["input"], SITE, last=1975, digest=case.pins["input"])
    physical.check_texture(start["site"], 1)
    for year in years:
        lo, hi = WINDOWS[year]
        if args.case == "compact":
            fields, days, check = compact(case, year, start, weather)
        else:
            ref = case.full()
            fields, days, check = sand_native.capture(args.root, case, year, lo, hi, weather, ref.days)
        verify(all(len(v) == (hi - lo + 1) * 48 for v in fields.values()), "subdaily axes")
        receipt = store.saved(args.output / f"{year}.npz", dict(**fields, daily_control=days))
        record["windows"][str(year)] = dict(first=lo, last=hi, checks=check, file=receipt)
        if args.case != "compact":
            verify(check["passed"] and check["different"] == 0, "altered native control")
        print("trace", year, json.dumps(check), flush=True)
    record.update(pins=case.pins, reference=str(case.parent), campaign_table=case.table_sha)


if __name__ == "__main__":
    experiment.execute(run, cases=("compact", "1961", "1974"))
