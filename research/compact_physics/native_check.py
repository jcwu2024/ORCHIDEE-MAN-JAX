"""Re-read a bounded full-JAX capture using the unmodified training schema."""

import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_targets, phase_window, sand_native
from .evidence import audit

# The January observer predates support for cold-step text provenance.
# The cold pilot used the same implementation before the module docstring
# was corrected to describe the actual order (readout then plain).
PILOT_CAPTURE = {
    1962: "d8ffd13ee109b49b866c7d7a9fa907f4f8b8daa7abf67ba6ffa2b55c56ff4eac",
    1961: "2b109cd1bc56dd508bafc5ccafadbb8a5bbec05ef724c3396cdbf3acb6ae84f3",
}


def check_capture(obs, record):
    year = obs["year"]
    verify(
        year in PILOT_CAPTURE
        and obs["sources"]["native_capture.py"] in (record["sources"]["native_capture.py"], PILOT_CAPTURE[year]),
        "capture version",
    )


def linked(args, source):
    name, pin = source
    verify(
        Path(name).name == name and name not in ("..", ".", "") and len(pin) == 64,
        "expected local run name and SHA-256",
    )
    folder = args.output.parent / name
    verify(folder.resolve().parent == args.output.parent.resolve(), "campaign boundary")
    return folder, store.sealed(folder, pin)[0]


def compare(args, record, case, start, fields, trace, slice_days, cold):
    path, ref = linked(args, args.pair)
    verify(
        ref["identity"] == case.identity and ref["site"] == case.site and ref["full"] and ref["through"] == 2010,
        "wrong pair",
    )
    folder, physical = linked(args, (ref["candidate"], ref["candidate_sha"]))
    verify(physical["identity"] == case.identity and physical["inputs"] == case.pins["input"], "wrong candidate")
    block = pkg.read_npz(folder / "labels/labels-1965.npz", physical["runs"]["labels"]["files"]["labels-1965"])
    comparison = {k: block[k][slice_days] for k in fields}
    record.update(pair=args.pair, selected=ref["selected"], targets_vs_phase=pairs.state_score(fields, comparison))
    if case.site == phase_window.WARM:
        original = case.read("labels")
        block = next(labels.read(case.paths["labels"], original, start["params"], through=1965))[2]
        record["targets_vs_legacy"] = pairs.state_score(fields, {k: block[k][slice_days] for k in fields})
        record["original_labels"] = case.pins["labels"]
    if not cold:
        root, window = linked(args, args.window)
        item = window["sites"][case.site]
        verify(
            item["identity"] == case.identity and item["instrumentation"]["bits_different"] == 0, "instrumented window"
        )
        detail = pkg.read_npz(root / case.site / "steps.npz", item["trace"])
        keys = (
            "temperature",
            "surface",
            "pcapa_en",
            "soilflx",
            "soilcap",
            "frozen",
            "liquid",
            "roots",
            "us",
            "growth",
            "humrel",
            "qsurf",
            "gpp",
            "stempdiag",
            "shumdiag",
        )
        standard = {k: trace[k] for k in keys}
        test = {k: detail[k][1:].reshape(trace[k].shape) for k in keys}
        record["window"] = args.window
        record["steps_vs_phase"] = pairs.state_score(standard, test)
        record["events"] = {}
        for name, mask, trial in (
            ("thermal", trace["temperature"].min(-1) <= 274.15, test["temperature"].min(-1) <= 274.15),
            ("hydro", trace["frozen"].max(-1) > 0, test["frozen"].max(-1) > 0),
            ("surface", trace["surface"] <= 273.15, test["surface"] <= 273.15),
        ):
            record["events"][name] = dict(
                native=trace["clock"][mask].tolist(),
                phase=trace["clock"][trial].tolist(),
                different=int(np.count_nonzero(mask != trial)),
            )


def run(args, record):
    folder, obs = linked(args, args.candidate)
    case, start, weather = phase_window.prepare(args.root, args.case, record)
    for k in ("runtime", "physics", "site", "inputs", "reference", "campaign_table", "identity", "arm", "flags"):
        verify(record[k] == obs[k], "capture mismatch: " + k)
    check_capture(obs, record)
    cold = obs["year"] == 1961
    source = 1 if cold else 366
    segment = slice(0 if cold else source, source + 28)
    trace = pkg.read_npz(folder / "trace.npz", obs["readout"]["trace"])
    plain = pkg.read_npz(folder / "plain.npz", obs["plain"]["daily"])["days"]
    readout = pkg.read_npz(folder / "readout.npz", obs["readout"]["daily"])["days"]
    reference = case.full().days[segment]
    record["delta"] = control.delta(dict(days=plain), dict(days=readout))
    verify(obs["delta"] == record["delta"] and not record["delta"]["bits_different"], "changed carbon")
    for stop in (14, 28):
        key = str((source + stop) * 48)
        verify(obs["readout"][key] == obs["plain"][key], "changed native state")
    verify(obs["passed"] and obs["readout"]["restart"]["clock"] == (source + 14) * 48, "failed zero-change control")
    if cold:
        for phase in ("step1", "day1"):
            verify(obs["origin"][phase]["identical"], "cold control")
        daily = np.vstack([obs["origin"]["daily"], readout])
    else:
        _, _, first, row, _ = sand_native.boundary(args.root, case, 1962)
        verify(row["first_sha"] == obs["day1"], "wrong restart")
        doc = case.paths["native"] / "1961"
        prior = json.loads(audit.checked(doc / "year.json", case.ref["years"]["1961"]))
        previous = pairs.checkpoint(doc, "final", prior["final"], 17520, 17519, prior["njsc"])
        start, record["bare"] = native_targets.warm_start(start, first, previous)
        record.update(day1=row["first_sha"], december=prior["final"])
        daily = readout
    record["historical"] = control.delta(dict(days=reference), dict(days=daily))
    verify(record["historical"]["bits_different"] == 0, "historical control")
    days = compact_run.interval(weather, int(start["column"].clock), segment.start, len(daily))
    fields = native_targets.readout(args.output, start, days, trace, daily, record)
    record.update(
        capture=args.candidate,
        first_clock=int(trace["clock"][0]),
        last_clock=int(trace["clock"][-1]),
        through=obs["year"],
        reader_passed=True,
        training_ready=False,
    )
    compare(args, record, case, start, fields, trace, segment, cold)
    print(
        "reader",
        case.site,
        obs["year"],
        record["batch"],
        record["ledger"]["closure"],
        record["targets_vs_phase"]["beyond"],
        record.get("steps_vs_phase", {}).get("beyond"),
        flush=True,
    )


if __name__ == "__main__":
    experiment.execute(run, cases=(phase_window.COLD, phase_window.WARM), candidate=True, comparisons=True)
