"""Read-only, per-station verification for the D3 Teacher publication."""

import json
import math
from pathlib import Path

from . import teacher50_accept as pilot_accept
from . import teacher50_report as pilot_report
from . import teacher50_run as kernel
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_batch as batch
from . import teacher_bulk_data as data
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as source
from . import teacher_bulk_run as production
from .delivery_capture import verify
from .fit_water import scripts


def asset(path, expected, deep):
    verify(
        isinstance(expected, str) and len(expected) == 64 and set(expected) <= set("0123456789abcdef"), "asset digest"
    )
    verify(path.is_file(), f"missing asset: {path}")
    if deep or path.stat().st_size <= 1024**2:
        pilot_report.asset(path, expected)


def launch(folder, record, pin=None):
    path = folder / "inputs.json"
    if pin is not None:
        asset(path, pin, True)
    args = json.loads(path.read_bytes())
    verify(all(record.get(k) == v for k, v in args.items()), "stage launch metadata changed")
    verify(args["site"] == record["site"] and args["stage"] == record["stage"], "stage launch identity")


def stage_chain(root, site, entries):
    """Read only the reported schedule prefix and distinguish domain failures from incomplete work."""
    expected = batch.schedule(site)
    stages = tuple(entries)
    verify(stages == expected[: len(stages)], "D3 stage order or missing receipt")
    records, pins, folders = {}, {}, {}
    failure = None
    for stage in stages:
        status = batch.status(root, site, stage)
        verify(status == entries[stage] and status is not None, "D3 batch receipt changed")
        folder = bulk.station(root, site) / status["folder"]
        if status["status"] != "passed":
            verify(status["status"] == "unsupported" and stage == stages[-1], "D3 technical or nonterminal failure")
            record = json.loads(store.origin.verified(folder / "failure.json", status["digest"]))
            verify(
                record["contract"] == bulk.contract()
                and record["site"] == site
                and record["source"] == scripts(batch.STAGES[stage][1])
                and record["physics"] == store.native.PHYSICS
                and record["runtime"]["source_sha256"] == store.PACKAGE
                and record["runtime"]["x64"]
                and record["precision"] == "float64"
                and record["backend"] == "cpu",
                "D3 failure source",
            )
            launch(folder, record)
            failure = {k: status[k] for k in ("stage", "status", "folder", "digest", "reason", "active")}
            if "first_unfinished_year" in record:
                failure["first_unfinished_year"] = record["first_unfinished_year"]
            break
        record, pin = bulk.receipt(folder, stage, site, batch.STAGES[stage][1], status["digest"])
        launch(folder, record)
        records[stage], pins[stage], folders[stage] = record, pin, folder
    verify(failure is not None or stages == expected, "D3 schedule incomplete")
    return records, pins, folders, failure


def input_assets(root, folder, site, record, shared, deep):
    paper = record["paper"]
    verify(
        record["initial_clock"] == 0
        and paper["site"] == site
        and paper["year"] == 1961
        and set(paper["restart"].values()) == {"NONE"}
        and list(record["blocks"]) == list(map(str, store.ENDS))
        and len(record["years"]) == len(store.YEARS) == 50
        and record["files"] == shared[1]
        and paper["config"] == shared[0]["config"]["sha256"],
        "D3 input clock or source",
    )
    for year, annual in zip(store.YEARS, record["years"], strict=True):
        verify(
            (annual["year"], annual["days"], annual["first"], annual["last"])
            == (year, 365, (year - 1961) * 17520 + 1, (year - 1960) * 17520)
            and annual["forcing_sha256"] == shared[0]["years"][str(year)]["sha256"],
            "D3 weather source year",
        )
    asset(root / "configs/orchidee_man_250919.yaml", paper["config"], deep)
    paper_root = (root / bulk.inventory.PAPER / site).resolve()
    for key in ("original", "used"):
        path = root / Path(paper[key])
        verify(path.resolve().is_relative_to(paper_root), "D3 paper station path")
        asset(path, paper[key + "_sha"], deep)
    verify(
        record["checks"]["deck_sha256"] == paper["deck"]
        and record["checks"]["parameters"] == paper["parameter_readback"]
        and record["checks"]["arjv"] == paper["arjv"]
        and [record["effective"][key] for key in bulk.AXES] == paper["parameter_readback"]
        and record["effective"]["ARJV"] == paper["arjv"],
        "materialized deck identity",
    )
    asset(folder / "used_run.def", paper["deck"], deep)
    asset(folder / "initial.npz", record["initial"], deep)
    for end, block in record["blocks"].items():
        verify((block["first"], block["last"]) == (int(end) - 4, int(end)), "D3 weather block")
        for kind in ("half", "raw"):
            asset(folder / f"{kind}-{end}.npz", block[kind], deep)


def original_input(root, site, folder, record, deep):
    shared = bulk.receipt(root / bulk.OUT / "files-01", "files", None, bulk.SOURCES, source.FILES)
    proof, _ = source.original(root, site)
    verify(record["paper"] == proof, "D3 paper inventory changed")
    if record["path"] == "suffix48":
        path = root / proof["suffix"]
        verify(
            site in path.parts and path.resolve().is_relative_to((root / bulk.inventory.BASE).resolve()),
            "D3 reused station weather",
        )
        prior = json.loads(store.origin.verified(path / "run.json", proof["prior_weather"]))
        initial = prior["inputs"]["start"]
        verify(
            initial["site"] == site
            and initial["year"] == 1963
            and initial["initial_clock"] == 35040
            and record["years"][2:] == prior["years"]
            and prior["counts"] == [365] * 48,
            "D3 reused weather source",
        )
        asset(path / "atmosphere.npz", prior["forcing"], deep)
        asset(path / "used_run.def", prior["inputs"]["deck"], deep)
    else:
        verify(record["path"] == proof["suffix"] == "fresh", "D3 fresh weather source")
    input_assets(root, folder, site, record, shared, deep)


def native_control(folder, native, initial, deep):
    trace = native["trace"]
    verify(
        native["paper"] == initial["paper"]
        and native["before"] == native["after"] == initial["effective"]
        and all(initial["years"][0][k] == v for k, v in native["weather"].items())
        and (
            trace["mode"],
            trace["first_istp"],
            trace["initial_carbon"],
            trace["pre_main_lai"],
            trace["pre_main_veget"],
        )
        == ("cold_start_no_restart", 1, 0, 0, 1),
        "D3 native driver control",
    )
    asset(folder / "used_run.def", native["checks"]["deck_sha256"], deep)
    asset(folder / "day1.npz", native["state"], deep)
    asset(folder / "step1.pkl", trace["first_half_hour_sha"], deep)


def audit_full(audit):
    verify((audit["days"], audit["last_clock"]) == (18250, 876000), "50-year physical coverage")
    closure = audit["closure"]
    limits = {"npp_gC": 1e-8, "live_gC": 1e-8, "soil": 1e-8, "canopy": 1e-8, "evaporation": 1e-8, "energy": 1e-7}
    verify(
        set(closure) == set(limits) and all(0 <= closure[k] < upper for k, upper in limits.items()), "physical closure"
    )
    verify(math.isfinite(audit["min_soil_K"]) and audit["min_soil_K"] > 273.15, "warm soil")


def physical_control(folder, physical, inputs, native, deep):
    verify(
        physical["inputs"] == inputs
        and physical["native"] == native
        and physical["ten"]["passed"]
        and physical["ten"]["days"] == 1
        and physical["ten"]["zero_mismatch"] == 0
        and physical["ten"]["over_days"] == 0
        and (physical["end"]["fields"], physical["end"]["beyond"]) == (44, 0)
        and physical["calls"][-1]["clock"] == 876000,
        "D3 independent physical control",
    )
    audit_full(physical["audit"])
    verify(set(physical["files"]) == {"step1", "day1", "1961", "1962", "2010", "daily"}, "D3 physical files")
    for name, digest in physical["files"].items():
        asset(folder / f"{name}.npz", digest, deep)


def verify_arm(archive, site, group, arm, entry, inputs, deep, *, pilot=False):
    audit = entry["audit"]
    audit_full(audit)
    verify(
        entry["fields"] == 54 and entry["first"]["fields"] == 78 and 0 <= entry["first"]["max_abs"] <= 1e-8,
        "D3 labels or first day",
    )
    verify(
        (arm == "base") == ("daily" in entry) and (pilot and site == store.SITES[0]) == ("prefix" in entry),
        "D3 control scope",
    )
    for key, fields, days in (("daily", 33, 18250), ("prefix", 54, 9125)):
        if key in entry:
            comparison = entry[key]
            verify(
                (comparison["fields"], comparison["days"], comparison["zero_mismatches"]) == (fields, days, 0)
                and 0 <= comparison["max_abs"] <= 1e-8,
                "D3 reference mismatch",
            )
    verify(
        kernel.prefix(archive / arm) == store.ENDS and list(entry["blocks"]) == list(map(str, store.ENDS)),
        "D3 arm coverage",
    )
    previous = inputs
    for end in store.ENDS:
        folder = archive / arm / str(end)
        block, pin = store.sealed(folder, entry["blocks"][str(end)])
        first = end == store.ENDS[0]
        verify(
            block["header"] == kernel.header(entry["link"], end, previous)
            and first == ("day1" in block) == ("control" in block),
            "D3 block predecessor or first day",
        )
        for name, key in (("labels", "labels"), ("end", "state")):
            asset(folder / f"{name}.npz", block[key], deep)
        if first:
            verify(block["control"] == entry["first"], "D3 first-day control pin")
            asset(folder / "day1.npz", block["day1"], deep)
        previous = pin
    return dict(
        site=site,
        arm=arm,
        group=group,
        days=audit["days"],
        fields=entry["fields"],
        last_clock=audit["last_clock"],
        first_max_abs=entry["first"]["max_abs"],
        base50_max_abs=entry.get("daily", {}).get("max_abs", "NA"),
        D1_25y_max_abs=entry.get("prefix", {}).get("max_abs", "NA"),
        **audit["closure"],
        min_soil_K=audit["min_soil_K"],
        **pilot_report.size(archive / arm),
    )


def split_check(folder, site, group, last, release, reader, deep):
    key = str(last)
    window = folder / f"train-{last}"
    index, pin = store.sealed(window, release["indexes"][key])
    data.check_index(index, site, group, last)
    expected = {
        arm: {k: v for k, v in info["blocks"].items() if int(k) <= last} for arm, info in release["arms"].items()
    }
    n_arms = len(expected)
    whole = (last - 1960) // 5
    accesses = 1 + 2 * whole + n_arms * (2 * whole + 1)
    if last == 1966:
        for kind, digest in index["year"].items():
            asset(window / f"{kind}-1966.npz", digest, deep)
        for arm, entry in release["arms"].items():
            expected[arm][key] = entry["short"]
            asset(window / f"{arm}-1966.npz", entry["short"], deep)
        accesses += n_arms + 2
    verify(index["inputs"] == release["inputs"] and index["blocks"] == expected, "D3 split contents")
    result = reader["checks"][key]
    verify(
        result["index"] == pin
        and result["last_clock"] == index["last_clock"]
        and result["days"] == (last - 1960) * 365
        and result["arms"] == n_arms
        and result["files"] == accesses
        and result["later_arrays"] == 0
        and result["norm_values"] == 50
        and math.isfinite(result["norm_max_abs"])
        and result["norm_max_abs"] >= 0,
        "D3 reader access scope",
    )
    return result


def verify_group(root, site, group, records, pins, folders, row, initial, deep):
    stage, reader_stage = accept.STAGES[group], data.READERS[group]
    release, reader, run = records[stage], records[reader_stage], records[group]
    inputs = row["inputs"]
    physical = row["base"] if site in store.SITES else pins["physical"]
    arjv = initial["paper"]["arjv"]
    index, attempt = accept.lineage(root, site, group, inputs, physical, arjv)
    verify(attempt == pins[group] == release["attempt"], "D3 generation attempt")
    verify(
        release["inputs"] == inputs
        and release["physical"] == physical
        and release["arjv"] == arjv
        and release["group"] == reader["group"] == group
        and release["design"] == reader["design"] == design.TABLE_SHA256
        and reader["accept"] == pins[stage]
        and reader["fit_last"] == row["fit_last"],
        "D3 acceptance or reader pin",
    )
    if group == "extra":
        verify(run["base_accept"] == release["base_accept"] == row["base"], "D3 extra group base pin")
    else:
        control = records["physical"]
        verify(
            release["native"] == pins["native"] == control["native"]
            and release["native_max_abs"] == control["ten"]["max_abs"]
            and release["native_fields"] == control["end"]["fields"],
            "D3 accepted native control",
        )
    arms = production.arms(site, group)
    archive = production.archive(root, site, group)
    verify(
        tuple(release["arms"]) == arms
        and {p.name for p in archive.iterdir()} == set(arms)
        and index == {arm: entry["blocks"] for arm, entry in release["arms"].items()},
        "D3 arm set or lineage",
    )
    checks = []
    for arm, entry in release["arms"].items():
        verify(
            entry["link"] == production.binding(site, group, arm, inputs, initial["paper"]["parameter_readback"]),
            "D3 arm binding",
        )
        checks.append(verify_arm(archive, site, group, arm, entry, inputs, deep))
    years = accept.cutoffs(site)
    verify(tuple(release["indexes"]) == tuple(reader["checks"]) == tuple(map(str, years)), "D3 index cutoffs")
    row[group + "_split"] = {
        str(last): split_check(folders[stage], site, group, last, release, reader, deep) for last in years
    }
    row[group] = pins[stage]
    return checks


def pinned_pilot(root, site, row, deep):
    pilot = bulk.pilot()
    locked = pilot["sites"][site]
    folder = root / bulk.D2 / site
    names = pilot_report.ATTEMPTS[site]
    records, pins = {}, {}
    for name in names:
        proof = pilot["jobs"][f"{site}/{name}"]
        record, pin = store.receipt(
            folder / name, name[:-2], site, pilot_report.STAGES[name[:-2]].SOURCES, proof["report"]
        )
        verify(record["git"] == proof["git"], "pinned D2 revision")
        launch(folder / name, record, proof["launch"])
        records[name], pins[name] = record, pin
    initial, release, reader = (records[name] for name in ("input01", "accept01", "reader01"))
    shared = store.receipt(root / bulk.D2 / "files01", "files", None, store.SOURCES, pilot["jobs"]["files01"]["report"])
    input_assets(root, folder / "input01", site, initial, shared, deep)
    verify(
        initial["initial"] == locked["initial"]
        and pins["input01"] == locked["inputs"] == release["inputs"]
        and pins["accept01"] == locked["accept"] == reader["accept"]
        and locked["weather"] == initial["path"],
        "D2 pinned base lineage",
    )
    index, runs = pilot_accept.lineage(
        [folder / name for name in names if name.startswith("generate")], site, locked["inputs"]
    )
    verify(
        release["attempts"] == runs and index == {k: v["blocks"] for k, v in release["arms"].items()},
        "D2 generated lineage",
    )
    if site == store.SITES[0]:
        control = records["replay01"]
        verify(
            release["comparison"] == pins["replay01"]
            and control["inputs"] == locked["inputs"]
            and control["bitwise"]
            and control["columns"] == 11
            and {k: v["report"] for k, v in control["blocks"].items()} == index["base"]
            and release["replayed_elements"] == control["elements"] == locked["replayed_elements"]
            and initial["initial_exact"] == locked["initial_exact"] == 136,
            "D2 exact replay",
        )
    else:
        native_control(folder / "native01", records["native01"], initial, deep)
        physical_control(folder / "physical01", records["physical01"], locked["inputs"], pins["native01"], deep)
        physical = records["physical01"]
        verify(
            release["comparison"] == pins["physical01"]
            and release["native"] == pins["native01"]
            and release["native_max_abs"] == physical["ten"]["max_abs"] == locked["native_day1_max_abs"]
            and initial["suffix_exact"] == locked["suffix_exact"] == 16,
            "D2 native controls",
        )
    archive = folder / "labels01"
    verify(
        tuple(release["arms"]) == store.ARMS and {p.name for p in archive.iterdir()} == set(store.ARMS),
        "D2 base archive",
    )
    checks = []
    for arm, entry in release["arms"].items():
        verify(
            entry["link"] == kernel.binding(site, arm, locked["inputs"], initial["paper"]["parameter_readback"]),
            "D2 parameter link",
        )
        checks.append(verify_arm(archive, site, "base", arm, entry, locked["inputs"], deep, pilot=True))
    verify(tuple(release["indexes"]) == tuple(reader["checks"]) == tuple(map(str, pilot_accept.CUTOFFS)), "D2 cutoffs")
    splits = {
        str(last): pilot_report.verify_split(folder / "accept01", last, release, reader)
        for last in pilot_accept.CUTOFFS
    }
    verify(splits == locked["split"], "D2 reader pins")
    row.update(inputs=locked["inputs"], base=locked["accept"], base_split=splits)
    return initial, checks


def verify_site(root, site, entries, *, deep=True):
    """Verify one settled site and return published group pins and arm-level checks.

    A physical unsupported stage terminates only its unfinished group. Technical
    interruptions, receipt mismatches and incomplete schedules raise. The shared
    annual forcing receipts are checked without reading full-domain NetCDF bytes.
    """
    bulk.scope(site)
    records, pins, folders, failure = stage_chain(root, site, entries)
    row = dict(site=site, fit_last=data.horizon(site), inputs=None, base=None, extra=None, failure=failure)
    checks = []
    initial = records.get("input")
    if site in store.SITES:
        initial, checks = pinned_pilot(root, site, row, deep)
    elif initial is not None:
        original_input(root, site, folders["input"], initial, deep)
        row["inputs"] = pins["input"]
        if "native" in records:
            native_control(folders["native"], records["native"], initial, deep)
        if "physical" in records:
            physical_control(folders["physical"], records["physical"], pins["input"], pins["native"], deep)
        if "reader" in records:
            checks.extend(verify_group(root, site, "base", records, pins, folders, row, initial, deep))
    if "extended" in records:
        verify(row["base"] is not None, "D3 extras lack accepted base")
        checks.extend(verify_group(root, site, "extra", records, pins, folders, row, initial, deep))
    return row, checks
