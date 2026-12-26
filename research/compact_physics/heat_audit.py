"""Recheck January heat flux and then the wider native overlap, with each trajectory's own inlet."""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, native_cycle, phase_long, phase_scan, phase_trace, phase_window, unified
from .evidence import audit

BASELINES = {
    phase_window.WARM: (
        "bb3d89b95345afc3063bcafe52c28aa7f38a1077fe221dfe7e1450d097129981",
        "6733b9478b34ba9e7e9f6f7c439fbaeccf611f01e9f88f4722b9d67df45ab551",
    ),
    phase_window.COLD: (
        "a84b203b9264781d45b15f9341a5156892f18502cc68d3dc176b2577719d801c",
        "8f689372823442bae4dfb16e626128cbd07550d7981714b8646e2ebc9641c85a",
    ),
}


def prior(root, case, station, record):
    """Check every numerical file, not the differing timestamps of the campaigns."""
    base = root / "outputs/research/compact-physics/20261226-freeze-labels"
    long_pin, trace_pin = BASELINES[case.site]
    folder = base / f"long-{case.site[:3]}-01"
    previous = store.sealed(folder, long_pin)[0]
    trace = base / f"phase-trace-{case.site[:3]}-01"
    history = store.sealed(trace, trace_pin)[0]
    verify(
        history["observations_neutral"]
        and history["identity"] == case.identity == previous["identity"] == station["identity"],
        "historical run identity",
    )
    n = 0
    for m in ("plain", "labels"):
        files = previous["runs"][m]["files"]
        verify(files == station["runs"][m]["files"], "reissued numerical products changed")
        for name, pin in files.items():
            audit.checked(folder / m / (name + ".npz"), pin)
            n += 1
    record["historical"] = dict(long=long_pin, trace=trace_pin, identical_files=n)
    return trace, history


def compare(reference, values, first):
    """COMPACT_TRACE state tolerance, scaled by the actual native value at each clock."""
    expected = {k: reference[k] for k in values}
    metrics = pairs.state_score(expected, values)
    a = reference["soilflx"]
    b = values["soilflx"]
    verify(a.shape == b.shape == (len(a),), "one grid flux per half hour")
    tol = 1e-8 + 1e-10 * np.abs(a)
    steps = np.flatnonzero(np.abs(a - b) > tol)
    metrics.update(
        flux_steps=(steps + first).tolist(),
        intervals=len(a),
        first=first,
        last=first + len(a) - 1,
        exceedances=[
            dict(clock=first + int(i), native=float(a[i]), delta=float(b[i] - a[i]), limit=float(tol[i])) for i in steps
        ],
    )
    return metrics


def attribution(before, after):
    old, new = (set(x["flux_steps"]) for x in (before, after))
    verify(before["first"] == after["first"] and before["last"] == after["last"], "same source clocks")
    return dict(shared=sorted(old & new), only_legacy=sorted(old - new), only_unified=sorted(new - old))


def run(args, record):
    """Real half-hour readouts. Exclude cold establishment day, never shift time or replace a state."""
    case, start, weather = phase_window.prepare(args.root, args.case, record)
    raw, cycle = native_check.linked(args, args.candidate)
    verify(
        cycle["identity"] == case.identity and cycle["passed"] and native_cycle.controls(raw, cycle) == cycle["checks"],
        "native observation control",
    )
    site, station = native_check.linked(args, cycle["station"])
    verify(unified.selected(site, cycle["station"][1]).engine == "compact", "station admission")
    folder = site / "physical"
    report = store.sealed(folder, station["physical"][1])[0]
    old, history = prior(args.root, case, report, record)
    plain = report["runs"]["plain"]
    daily = phase_long.read(folder / "plain", plain, "daily")
    block = phase_long.read(folder / "labels", report["runs"]["labels"], "labels-1965")
    half = (*origin.HALF_HOUR, *origin.PROFILES)
    warm = case.site == phase_window.WARM
    if warm:
        legacy = case.read("physical")
        past = case.paths["physical"]
        historic = pkg.read_npz(past / "daily.npz", legacy["files"]["daily"])
        record["legacy_source"] = case.pins["physical"]
    record.update(
        first_clock=49,
        last_clock=35040,
        through=1962,
        capture=args.candidate,
        station=cycle["station"],
        years={},
        diagnostic=True,
    )
    for year, lo, hi, key in ((1961, 1, 365, "day1"), (1962, 365, 730, "1961")):
        ref = native_cycle.read(raw, cycle, "observe", year)
        ref["mc"] = ref["moisture"]
        reference = {k: v[(lo % 365) * 48 :] for k, v in ref.items() if k != "days"}
        np.testing.assert_array_equal(reference["clock"], np.arange(48 * lo + 1, 48 * hi + 1))
        days = compact_run.interval(weather, 48 * lo, lo, hi - lo)
        row = record["years"][str(year)] = {}
        for name in ("phase", "legacy") if warm else ("phase",):
            item = row[name] = {}
            if name == "phase":
                q = phase_long.restore(phase_long.read(folder / "plain", plain, key), 48 * lo)
                fn = partial(phase_scan.integrate, observe=True)
                target = daily
            else:
                q = pkg.rebuild(pkg.read_npz(past / (key + ".npz"), legacy["files"][key]))["column"]
                fn = phase_trace.original
                target = historic
            args_in = jax.block_until_ready(jax.device_put((start["site"], q, start["params"], days)))
            exe, item["build"] = compact_run.compile_checked(fn, *args_in)
            out, item["call"] = compact_run.execute(exe, *args_in)
            if name == "phase":
                end, (values, _, _, detail, _) = jax.device_get(out)
                item["labels"] = control.delta({k: block[k][lo:hi] for k in half}, {k: detail[k] for k in half})
                final = phase_long.read(folder / "plain", plain, str(year))
                item["end"] = control.delta(final, pkg.flatten(end))
            else:
                end, values, detail = jax.device_get(out)
                final = pkg.read_npz(past / f"{year}.npz", legacy["files"][str(year)])
                item["end"] = control.delta(final, pkg.flatten(dict(column=end)))
            item["control"] = control.delta({k: v[lo:hi] for k, v in target.items()}, pkg.flatten(values))
            verify(
                not any(item[k]["bits_different"] for k in ("end", "control", "labels") if k in item),
                "observation changed the trajectory",
            )
            data = {k: v.reshape(reference[k].shape) for k, v in detail.items() if k in reference}
            item["steps"] = store.saved(args.output / f"{name}-{year}.npz", data)
            item["vs_native"] = compare(reference, data, 48 * lo + 1)
            if year == 1962:
                previous = pkg.read_npz(old / (name + ".npz"), history[name]["steps"])
                item["january_replay"] = control.delta(previous, {k: v[:29] for k, v in detail.items()})
                verify(not item["january_replay"]["bits_different"], "previous January trajectory changed")
                overlap = slice(48, 29 * 48)
                item["january"] = compare(
                    {k: v[overlap] for k, v in reference.items()}, {k: v[overlap] for k, v in data.items()}, 17569
                )
                verify(
                    item["january"]["flux_steps"] == history["vs_native"][name]["flux_steps"],
                    "different January events",
                )
            print(case.site, year, name, item["vs_native"]["failed"], flush=True)
        if warm:
            row["attribution"] = attribution(row["legacy"]["vs_native"], row["phase"]["vs_native"])
    record["observations_neutral"] = True
    record["passed"] = not any(row["phase"]["vs_native"]["beyond"] for row in record["years"].values())


if __name__ == "__main__":
    experiment.execute(run, cases=native_cycle.PILOTS, candidate=True)
