"""Resolve specific warm-teacher disagreements against their native soil profiles.

Only re-observe days 2–365 from each verified native day-one checkpoint.
These are attribution windows, never joined into a teacher or a new cold run.
"""

import numpy as np

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import digest_state, verify

from . import experiment, native_capture, native_check, native_cycle, phase_long, phase_window, sand_native, unified

# All discrepant 15-target values outside the two 1961–1962 capture pilots,
# located before reading these native half-hours. Counts are not thresholds.
WINDOWS = {
    "101.0-117.0": {1967: 17, 1970: 18, 1973: 1, 1975: 1, 1978: 9},
    "221.0-089.0": {1963: 9, 2001: 3},
}
PROFILES = ("stempdiag", "shumdiag")


def extract(fields, year):
    offset = (year - 1961) % 5 * 365
    subset = slice(offset + 1, offset + 365)
    origin = (year - 1961) * 17520
    np.testing.assert_array_equal(fields["clock"][subset], origin + 48 * np.arange(2, 366))
    return {k: fields[k][subset].reshape(364 * 48, 11).copy() for k in PROFILES}


def history(args, receipt, case, start, year):
    _, old = native_check.linked(args, args.candidate)
    verify(old["site"] == case.site and old["identity"] == case.identity, "wrong warm comparison")
    path, main = native_check.linked(args, old["station"])
    verify(unified.selected(path, old["station"][1]).identity == case.identity, "station")
    folder = path / "physical"
    station = store.sealed(folder, main["physical"][1])[0]
    lab = case.read("labels")
    verify(case.pins["labels"] == old["labels"], "old labels changed")
    end = 1965 + 5 * ((year - 1961) // 5)
    trial = phase_long.read(folder / "labels", station["runs"]["labels"], "labels-" + str(end))
    for y, _, fields, _, _ in labels.read(case.paths["labels"], lab, start["params"], through=end):
        if y == end:
            receipt.update(station=old["station"], comparison=args.candidate, original=case.pins["labels"])
            return extract(fields, year), extract(trial, year)
    raise ValueError("missing warm labels")


def discrepancy(a, b):
    return abs(a - b) > 1e-8 + 1e-10 * abs(a)


def positions(old, current, ref, origin):
    """Retain each exact layer and clock. Include both passing and failing comparisons."""
    events = []
    for name in PROFILES:
        for i, j in np.argwhere(discrepancy(old[name], current[name])):
            a, b, t = [float(data[name][i, j]) for data in (old, current, ref)]
            events.append(
                dict(
                    name=name,
                    clock=origin + 49 + int(i),
                    day=2 + int(i) // 48,
                    layer=1 + int(j),
                    legacy=a,
                    unified=b,
                    native=t,
                    legacy_excess=discrepancy(t, a),
                    unified_excess=discrepancy(t, b),
                )
            )
    return events


def run(args, record):
    verify(len(args.sites) == 1, "one pilot")
    site, year = args.sites[0], int(args.case)
    verify(year in WINDOWS[site], "only discrepant training-site years")
    case, start, weather = phase_window.prepare(args.root, site, record, last=2010)
    issues, record["weather"] = case.forcing()
    verify(not issues, "forcing")
    offset = (year - 1961) * 365
    reference = case.full().days[offset + 1 : offset + 365]
    old, current = history(args, record, case, start, year)
    cfg, ctx, first, row, _ = sand_native.boundary(args.root, case, year)
    record.update(
        initial=row["first_sha"],
        annual=case.ref["years"][str(year)],
        through=year,
        first_clock=offset * 48 + 49,
        last_clock=offset * 48 + 17520,
        diagnostic=True,
        registered=False,
    )
    for mode in ("plain", "observe"):
        trace = mode == "observe"
        log = record[mode] = {}
        daily, extra, carry = native_capture.after_first(
            cfg, ctx, first, year, row, weather, log, observe=trace, count=364, block=28
        )
        log["delta"] = control.delta(dict(days=reference), dict(days=daily))
        log["final"] = digest_state(d.previous_packet_from_fast_state(carry))
        verify(not log["delta"]["bits_different"] and log["final"] == row["final_state"], "native control")
        log["ledger"] = hybrid_run.audit(daily, row["first"]["biomass"])
        if trace:
            raw = native_capture.stack(extra)
            np.testing.assert_array_equal(raw["clock"], np.arange(record["first_clock"], record["last_clock"] + 1))
            verify(not raw["snowdz"].any(), "snow")
            for n in range(1, 14):
                key = str((offset + 1 + n * 28) * 48)
                verify(log[key] == record["plain"][key], "observer changed state")
            ref = {k: raw[k] for k in PROFILES}
            record["journal"] = store.saved(args.output / "journal.npz", dict(days=daily, clock=raw["clock"], **ref))
            record["vs_native"] = {k: pairs.state_score(ref, v) for k, v in (("legacy", old), ("unified", current))}
            record["events"] = positions(old, current, ref, offset * 48)
            verify(len(record["events"]) == WINDOWS[site][year], "changed set of disagreements")
        native_cycle.release()
    record["observations_neutral"] = True
    print(site, year, {k: v["beyond"] for k, v in record["vs_native"].items()}, flush=True)


if __name__ == "__main__":
    years = tuple(str(y) for choices in WINDOWS.values() for y in choices)
    experiment.execute(run, sites=tuple(WINDOWS), cases=years, candidate=True)
