"""Historical control for 249 before its D6 warm-only integration stopped.

Only the complete first year is replayed, using its own archived day-one
state. Nothing from this diagnostic can reach the selected series.
"""

import json

import jax
import numpy as np

from research.monthly_coarse_graining import compact_model, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, heat_audit, native_check, native_cycle, phase_trace, phase_window
from .evidence import audit


def archived(case, record):
    name, token = case.rejection_pin()
    folder = case.parent / name
    old = json.loads(audit.checked(folder / "failure.json", token))
    verify(
        old["stage"] == "physical"
        and old["site"] == case.site == phase_window.COLD
        and old["njsc"] == 3
        and old["inputs"] == case.pins["input"]
        and old["physics"] == record["physics"]
        and old["runtime"] == record["runtime"]
        and old["active"] == 1962
        and list(old["years"]) == ["1961"]
        and "new heat profile is outside warm branch" in old["reason"],
        "requires the unaltered D6 incomplete warm run",
    )
    record.update(archive=[name, token], legacy_files=old["files"], reason=old["reason"])
    first = pkg.read_npz(folder / "day1.npz", old["files"]["day1"])
    end = pkg.read_npz(folder / "1961.npz", old["files"]["1961"])
    verify(first["column.clock"] == 48 and end["column.clock"] == 17520, "historical interval")
    return pkg.rebuild(first)["column"], end, old["years"]["1961"]


def run(args, record):
    case, start, met = phase_window.prepare(args.root, args.case, record)
    events, record["weather"] = case.forcing()
    verify(not events, "forcing changed")
    path, other = native_check.linked(args, args.candidate)
    capture, cycle = native_check.linked(args, other["capture"])
    verify(
        other["identity"] == case.identity == cycle["identity"]
        and other["station"] == cycle["station"]
        and other["observations_neutral"]
        and other["sources"]["heat_audit.py"] == record["sources"]["heat_audit.py"]
        and cycle["passed"]
        and native_cycle.controls(capture, cycle) == cycle["checks"],
        "paired heat trace",
    )
    record.update(
        heat=args.candidate,
        capture=other["capture"],
        station=other["station"],
        diagnostic=True,
        registered=False,
        through=1961,
        first_clock=49,
        last_clock=17520,
    )
    first, last, history = archived(case, record)
    days = compact_run.interval(met, 48, 1, 364)
    inputs = jax.block_until_ready(jax.device_put((start["site"], first, start["params"], days)))
    for mode, fn in (("plain", compact_model.integrate), ("observe", phase_trace.original)):
        item = record[mode] = {}
        exe, item["build"] = compact_run.compile_checked(fn, *inputs)
        out, item["call"] = compact_run.execute(exe, *inputs)
        final, daily, *extra = jax.device_get(out)
        item["end"] = control.delta(last, pkg.flatten(dict(column=final)))
        verify(not item["end"]["bits_different"], "1961 handoff changed")
        values = pkg.flatten(daily)
        verify(len(values) == 33, "daily output")
        check = compact_run.audit(values, first, final, 1, 1961)
        verify(check["min_soil_K"] == history["min_K"] and check["closure"] == history["closure"], "1961 checks")
        if mode == "plain":
            base = values
        else:
            record["control"] = control.delta(base, values)
            verify(not record["control"]["bits_different"], "observation changed daily values")
            (detail,) = extra
    full = native_cycle.read(capture, cycle, "observe", 1961)
    full["mc"] = full["moisture"]
    ref = {k: v[48:] for k, v in full.items() if k != "days"}
    np.testing.assert_array_equal(ref["clock"], np.arange(49, 17521))
    old = {k: v.reshape(ref[k].shape) for k, v in detail.items()}
    phase = other["years"]["1961"]["phase"]
    current = pkg.read_npz(path / "phase-1961.npz", phase["steps"])
    verify(heat_audit.compare(ref, current, 49) == phase["vs_native"], "unified replay")
    record["steps"] = store.saved(args.output / "legacy-1961.npz", old)
    record["vs_native"] = heat_audit.compare(ref, old, 49)
    record["attribution"] = heat_audit.attribution(record["vs_native"], phase["vs_native"])
    record["observations_neutral"] = True
    print(case.site, record["vs_native"]["failed"], record["attribution"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=(phase_window.COLD,), candidate=True)
