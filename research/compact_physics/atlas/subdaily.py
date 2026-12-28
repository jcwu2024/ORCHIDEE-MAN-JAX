"""Compare the original two-year transition checks on the reissued phase trajectory, without replacing any reference."""

from functools import partial

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, heat_audit, native_cycle, phase_long, phase_scan, phase_window
from . import replay, source

HISTORICAL = {
    "141.0-075.0": "b5de7e8fdfcdec1f359e83d1a2cf3719522a8f7f3c6f08fc0922fd0b81de1a93",
    "249.0-113.0": "7e7b44e41bb3056e40152c8135d4ea197630a89f1fd4228226e6569166e92c87",
}


def pft_times(d):
    """The historical overlap includes only the PFT14 thermal profile. Do not infer the bare column."""
    return {
        k: d["clock"][mask].tolist()
        for k, mask in [
            ("pft14_transition", d["temperature"].min(axis=1) <= 274.15),
            ("hydro", d["frozen"].max(axis=1) > 0),
            ("surface_freeze_point", d["surface"] <= 273.15),
            ("negative", d["gpp"] < 0),
        ]
    }


def run(args, record):
    """Report half-hour process failures independently of the station's daily and state results."""
    db = source.Snapshot(args.root, record)
    s = args.case
    case, start, weather = phase_window.prepare(args.root, s, record)
    base = args.root / source.OUT
    archive = base.parent / "20261226-unified"
    history = archive / f"heat-{s}-01"
    old = store.sealed(history, HISTORICAL[s])[0]
    cycle_name, cycle_pin = old["capture"]
    path = archive / cycle_name
    cycle = store.sealed(path, cycle_pin)[0]
    verify(
        s in db.train
        and old["observations_neutral"]
        and cycle["passed"]
        and old["identity"] == cycle["identity"] == case.identity
        and native_cycle.controls(path, cycle) == cycle["checks"]
        and old["station"] == cycle["station"]
        and old["station"][1] == replay.PANEL[s],
        "untrusted historical comparison",
    )
    name, pin = args.candidate
    verify((base / name).resolve().parent == base.resolve() and name.startswith("station-" + s + "-"), "study boundary")
    station = store.sealed(base / name, pin)[0]
    folder, physical = replay.physical(base / name, station)
    verify(
        station["identity"] == case.identity
        and station["site"] == s
        and station["arm"] == "base"
        and station["inputs"] == case.pins["input"]
        and station["reference"] == case.pins["native"]
        and station["runtime"] == old["runtime"] == record["runtime"]
        and physical["sources"]["phase_scan.py"] == record["sources"]["phase_scan.py"],
        "different subject",
    )
    plain = physical["runs"]["plain"]
    daily = phase_long.read(folder / "plain", plain, "daily")
    block = phase_long.read(folder / "labels", physical["runs"]["labels"], "labels-1965")
    record.update(
        station=args.candidate,
        prior=HISTORICAL[s],
        capture=old["capture"],
        years={},
        through=1962,
        first_clock=49,
        last_clock=35040,
        diagnostic=True,
        usable_for_restart=False,
    )
    for yr, lo, hi, boundary in ((1961, 1, 365, "day1"), (1962, 365, 730, "1961")):
        item = record["years"][str(yr)] = {}
        reference = native_cycle.read(path, cycle, "observe", yr)
        reference["mc"] = reference["moisture"]
        reference = {k: v[(lo % 365) * 48 :] for k, v in reference.items() if k != "days"}
        np.testing.assert_array_equal(reference["clock"], np.arange(lo * 48 + 1, hi * 48 + 1))
        prev = old["years"][str(yr)]["phase"]
        prior = pkg.read_npz(history / f"phase-{yr}.npz", prev["steps"])
        score = heat_audit.compare(reference, prior, lo * 48 + 1)
        verify(score == prev["vs_native"], "prior heat score")
        q = phase_long.restore(phase_long.read(folder / "plain", plain, boundary), 48 * lo)
        days = compact_run.interval(weather, 48 * lo, lo, hi - lo)
        operands = jax.device_put((start["site"], q, start["params"], days))
        exe, item["build"] = compact_run.compile_checked(partial(phase_scan.integrate, observe=True), *operands)
        out, item["call"] = compact_run.execute(exe, *operands)
        end, (values, _, _, detail, _) = jax.device_get(out)
        half = (*origin.HALF_HOUR, *origin.PROFILES)
        changes = dict(
            labels=control.delta({k: block[k][lo:hi] for k in half}, {k: detail[k] for k in half}),
            end=control.delta(phase_long.read(folder / "plain", plain, str(yr)), pkg.flatten(end)),
            daily=control.delta({k: v[lo:hi] for k, v in daily.items()}, pkg.flatten(values)),
        )
        item["control"] = control.summary(changes)
        verify(not item["control"]["bits_different"], "subdaily observer changed the station")
        data = {k: detail[k].reshape(v.shape) for k, v in prior.items()}
        item["fields"] = store.saved(args.output / f"phase-{yr}.npz", data)
        now = item["new"] = heat_audit.compare(reference, data, lo * 48 + 1)
        item["before"] = score
        item["attribution"] = heat_audit.attribution(score, now)
        item["current_times"] = pft_times(dict(data, clock=reference["clock"]))
        item["prior_times"] = pft_times(dict(prior, clock=reference["clock"]))
        item["native_times"] = pft_times(reference)
        item["differences"] = control.delta(prior, data)
        print(s, yr, len(score["flux_steps"]), len(now["flux_steps"]), list(now["failed"]), flush=True)
    record["passed"] = all(not v["new"]["beyond"] for v in record["years"].values())
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=HISTORICAL, candidate=True)
