"""Audit existing TRAIN records for the water-feedback discussion. No model evaluation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package, response_timing, response_timing_run, scaling_cohort, shared_data
from . import intraday_times as analysis
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = "118fa8501f9a328d08545becc8187d6fdd13cf6317ac7789ee541d6bfbdac3b7"
COHORT = "052ba3062e46b86aee33fe73e54865b3b3fca09cbdd8d286ce3f271a47ef43a7"
TIMING = "377f3086393d4f9a88a6cfcc21610de1c73986fbdc3eaa7c7c1ec36a55efe482"
ARMS = ("base", "vc90", "vc110")
DIR = Path("outputs/research/monthly_coarse_graining/scaling_round1_3fed736e")
PHYSICS = scaling_cohort.teacher.PHYSICS
SOURCES = (*scaling_cohort.SOURCES, "response_timing", "response_timing_run", "intraday_times", "intraday_labels")


def read(path):
    return json.loads(path.read_bytes())


def inputs(root, ident):
    plan = Path(__file__).with_name("INTRADAY_PLAN.md").read_text(encoding="utf8")
    verify(hashlib.sha256(plan.encode()).hexdigest() == PLAN, "different interpretation plan")
    groups, daily = root / DIR / "cohorts", root / DIR / "timing/checked_control"
    verify(sha(groups / "run.json") == COHORT and sha(daily / "run.json") == TIMING, "source archive identity")
    cohort, timing = read(groups / "run.json"), read(daily / "run.json")
    verify(
        read(groups / "complete.json") == dict(run=COHORT, cohorts=sha(groups / "cohorts.tsv"))
        and read(daily / "complete.json") == dict(run=TIMING, **timing["artifact"])
        and timing["group"] == "train"
        and timing["admitted"] == 29
        and timing["runtime"] == ident == cohort["runtime"]
        and timing["physics"] == cohort["physics"] == PHYSICS
        and cohort["source"] == scripts(scaling_cohort.SOURCES)
        and timing["source"] == scripts(timing["source"]),
        "frozen training population or code",
    )
    selected = scaling_cohort.roster(root)
    verify(all(cohort[k] == v for k, v in selected.items()), "six-year inputs changed")
    slots = selected["original_failed"] + selected["rows"]
    admitted = [r for r in selected["rows"] if r["status"] == "admitted"]
    verify(
        len(slots) == len({r["site"] for r in slots}) == 63
        and len(admitted) == 58
        and [r["site"] for r in admitted] == selected["sets"]["expanded"]["ordered_sites"],
        "site count or order",
    )
    archive = compact_package.read_npz(daily / "daily.npz", timing["artifact"]["daily.npz"])
    verify(
        list(archive["sites"]) == selected["sets"]["core29"]["ordered_sites"]
        and tuple(archive["arms"]) == response_timing.FIT_ARMS
        and tuple(archive["metrics"]) == response_timing.METRICS
        and archive["metrics"][0] == "GPP"
        and archive["hybrid"].shape == archive["physical"].shape == (29, 5, 2190, 14),
        "timing layout",
    )
    return selected, slots, admitted, archive


def forcing_rain(steps, previous, i):
    """Source forcing has already been converted to mass per step. Preserve independent rank checks."""
    daily = steps.sum(axis=1)
    means, season = response_timing.rainfall_seasons(daily)
    old_means, old_season = response_timing.rainfall_seasons(previous["precipitation"][i])
    np.testing.assert_array_equal(previous["precipitation"][i], daily * 1800)
    np.testing.assert_array_equal(previous["climatology"][i], old_means)
    np.testing.assert_array_equal(previous["season"][i], old_season)
    return daily, means, season, int(np.count_nonzero(season != old_season))


def station(root, ident, catalog, row, archive):
    site = row["site"]
    folder = root / catalog["roots"][row["pool"]] / row["folder"]
    case = shared_data.load_case(folder, ident, PHYSICS, row)
    np.testing.assert_array_equal(case.days.end_clock, 35040 + 48 * np.arange(1, 2191))
    verify(int(case.state.clock) == 35040, "initial C108 clock")
    sw, rain = (np.asarray(x) for x in (case.days.air.swdown, case.days.air.precip_rain))
    verify(sw.shape == rain.shape == (2190, 48) and np.all(np.isfinite(rain) & (rain >= 0)), "step forcing")
    i = list(archive["sites"]).index(site) if site in archive["sites"] else None
    verify((i is not None) == (row["pool"] == "existing"), "old training sample only")
    correction = None
    if i is not None:
        np.testing.assert_array_equal(case.days.end_clock, archive["clock"][i])
        correction = forcing_rain(rain, archive, i)
    record = read(folder / "labels" / site / "run.json")
    physical, predicted, checks = {}, {}, []
    for arm in ARMS:
        _, z = shared_data.reference(folder, row, case, arm)
        meta = record["arms"][arm]
        closure = response_timing_run.physical_check(case, z, meta, case.days.end_clock)
        verify(z["transpir"].shape == sw.shape == z["gsmean"].shape, "half-hour fluxes")
        np.testing.assert_array_equal(
            ((sw > analysis.GATE) & (z["humrel"] > analysis.GATE)).sum(1), z["ledger.water_available"]
        )
        closed = z["humrel"] <= analysis.GATE
        no_water = z["transpir"][closed]
        physical[arm] = z
        checks.append(
            dict(
                site=site,
                arm=arm,
                label=row["arms"][arm],
                closed=int(closed.sum()),
                nonzero=int(np.count_nonzero(no_water)),
                max_closed_mm=float(np.max(np.abs(no_water), initial=0.0)),
                **closure,
            )
        )
        if i is not None:
            j = list(archive["arms"]).index(arm)
            np.testing.assert_array_equal(archive["physical"][i, j, :, :6], z["obs"])
            predicted[arm] = archive["hybrid"][i, j, :, 0]
    return sw, rain, physical, predicted, checks, correction


def save_table(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    env, source = identity(args), scripts(SOURCES)
    verify(env["physics"] == PHYSICS, "physical tree")
    catalog, slots, admitted, archive = inputs(args.root, ident)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tables = dict(halves=[], days=[], timing=[], checks=[], coverage=[])
    corrections, details = [], []
    for idx, row in enumerate(admitted):
        site = row["site"]
        sw, rain, physical, predicted, checks, correction = station(args.root, ident, catalog, row, archive)
        tables["checks"].extend(checks)
        if correction is not None:
            corrections.append((site, *correction))
        daylight = analysis.spans(sw)
        tables["coverage"].append(
            dict(
                site=site,
                pool=row["pool"],
                complete=len(daylight.start),
                crossing=int(daylight.crossing.sum()),
                partial=daylight.boundary,
                singletons=daylight.singletons,
            )
        )
        for j, (high, low) in enumerate(analysis.PAIRS):
            info = dict(site=site, high=high, low=low)
            a, b = physical[high], physical[low]
            result = analysis.events(daylight, rain, a, b)
            tables["timing"].append(dict(**info, **analysis.opening(a, b)))
            tables["halves"].extend(dict(**info, **r) for r in analysis.describe(result))
            predicted_delta = predicted[high] - predicted[low] if predicted else None
            groups = analysis.masks(sw, a, b, result)
            rows = analysis.contributions(groups, a["obs"][:, 0] - b["obs"][:, 0], predicted_delta)
            tables["days"].extend(dict(**info, **r) for r in rows)
            details.append(
                dict(
                    site_index=np.full(len(daylight.start), idx, np.int16),
                    pair_index=np.full(len(daylight.start), j, np.int8),
                    **result,
                )
            )
        del physical
        if (idx + 1) % 10 == 0:
            print("archive readback", idx + 1, flush=True)
    verify(len(tables["checks"]) == 174 and len(corrections) == 29 and len(details) == 174, "coverage")
    sites, daily, climatology, season, changed = zip(*corrections, strict=True)
    np.testing.assert_array_equal(sites, archive["sites"])
    corrected = dict(
        sites=np.asarray(sites),
        clock=archive["clock"],
        precipitation=np.stack(daily),
        climatology=np.stack(climatology),
        season=np.stack(season),
        changed_days=np.asarray(changed),
    )
    values = {k: np.concatenate([r[k] for r in details]) for k in details[0]}
    values.update(sites=np.asarray([r["site"] for r in admitted]), pairs=np.asarray(analysis.PAIRS))
    hashes = {key + ".tsv": save_table(out / (key + ".tsv"), rows) for key, rows in tables.items()}
    hashes["rain_mm.npz"] = compact_package.save_npz(out / "rain_mm.npz", corrected)
    hashes["spans.npz"] = compact_package.save_npz(out / "spans.npz", values)
    verify(scripts(SOURCES) == source and scaling_cohort.roster(args.root) == catalog, "changed during readback")
    report = dict(
        **env,
        runtime=ident,
        source=source,
        plan=PLAN,
        cohorts=COHORT,
        timing=TIMING,
        group="train",
        planned=len(slots),
        admitted=len(admitted),
        failed=[r for r in slots if r["status"] != "admitted"],
        changed_days=sum(changed),
        artifacts=hashes,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(out / "run.json", report)
    write(out / "complete.json", dict(run=sha(out / "run.json"), **hashes))
    print(
        "checked",
        len(admitted),
        "sites, changed season assignments",
        sum(changed),
        "cpu s",
        report["cpu_s"],
        "peak MiB",
        report["peak_mib"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
