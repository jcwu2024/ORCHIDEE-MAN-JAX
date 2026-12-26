"""Read the full-JAX 1961–1962 sequence and verify all fourteen additional training fields."""

import json

import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, native_cycle, native_targets, phase_long, phase_window, unified
from .evidence import audit


def boundary(case, data):
    """Verify both sides of the actual Job0_bio 315–322 restart against native checkpoints."""
    samples = {}
    for year, name, pin, day, step in ((1961, "final", "final", 364, 17519), (1962, "day1", "first_sha", 365, 47)):
        ref = case.paths["native"] / str(year)
        row = json.loads(audit.checked(ref / "year.json", case.ref["years"][str(year)]))
        packet = pairs.checkpoint(ref, name, row[pin], 48 * (day + 1), step, row["njsc"])
        fields = audit.packet_fields(packet)
        expected = pairs.january(fields)
        for k in native_targets.INLET:
            np.testing.assert_array_equal(data["next_" + k][day], expected["next_" + k])
            np.testing.assert_array_equal(data[k][day + 1, 0], expected["next_" + k])
        for k in ("moisture", "roots", "inundation"):
            np.testing.assert_array_equal(data[k][day], expected[k], err_msg=k)
        for k in ("lai", "veget", "vcmax", "temp_growth"):
            np.testing.assert_array_equal(data[k][day + 1], fields["column.plant." + k], err_msg=k)
        samples[name] = dict(
            pin=row[pin],
            clock=int(fields["column.clock"]),
            control=float(data["inundation"][day]),
            first_inlet={k: float(data[k][day + 1, 0]) for k in native_targets.INLET},
        )
    return samples


def target_fields(root, report, n):
    """The first five-year block is sufficient. Do not materialize a later period."""
    verify(report["physical"][0] == "physical", "named physical station")
    folder = root / "physical"
    station = store.sealed(folder, report["physical"][1])[0]
    verify(station["identity"] == report["identity"] and not station["control"]["bits_different"], "station labels")
    block = phase_long.read(folder / "labels", station["runs"]["labels"], "labels-1965")
    np.testing.assert_array_equal(block["clock"][:n], 48 * np.arange(1, n + 1))
    return {k: block[k][:n] for k in cache.TARGETS}


def run(args, record):
    """Check original independent native and station receipts before issuing a diagnostic readout."""
    path, cycle = native_check.linked(args, args.candidate)
    case, start, met = phase_window.prepare(args.root, args.case, record)
    for k in ("runtime", "physics", "site", "inputs", "reference", "campaign_table", "identity", "arm", "flags"):
        verify(record[k] == cycle[k], "native identity: " + k)
    verify(cycle["passed"] and cycle["first_clock"] == 1 and cycle["last_clock"] == 35040, "cycle scope")
    for module in ("native_capture.py", "native_cycle.py"):
        verify(record["sources"][module] == cycle["sources"][module], "changed observer")
    verify(native_cycle.controls(path, cycle) == cycle["checks"], "changed control")
    folder, pilot = native_check.linked(args, cycle["station"])
    result = unified.selected(folder, cycle["station"][1])
    verify(result.engine == "compact" and result.identity == case.identity, "wrong station")
    observed = cache.join([native_cycle.read(path, cycle, "observe", year) for year in (1961, 1962)])
    daily = observed.pop("days")
    np.testing.assert_array_equal(daily, case.full().days[:730])
    days = compact_run.interval(met, 0, 0, 730)
    np.testing.assert_array_equal(np.flatnonzero(days.new_year), [0, 365])
    fields = native_targets.readout(args.output, start, days, observed, daily, record)
    verify(len(fields) == 15 and record["batch"].keys() == {"conditional", "joint"}, "both cold readers")
    record.update(
        station=cycle["station"],
        capture=args.candidate,
        through=1962,
        first_clock=1,
        last_clock=35040,
        boundary=boundary(case, fields),
        reader_passed=True,
        training_ready=False,
        registered=False,
        targets_vs_unified=pairs.state_score(fields, target_fields(folder, pilot, 730)),
        carbon_vs_unified=audit.ten(daily, result.days[:730]),
    )
    if case.site == phase_window.WARM:
        old = case.read("labels")
        block = next(labels.read(case.paths["labels"], old, start["params"], through=1965))[2]
        record["targets_vs_legacy"] = pairs.state_score(fields, {k: block[k][:730] for k in fields})
        record["original_labels"] = case.pins["labels"]
    record["target_agreement"] = not record["targets_vs_unified"]["beyond"]
    print(case.site, record["batch"], record["ledger"]["closure"], record["targets_vs_unified"]["failed"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=native_cycle.PILOTS, candidate=True)
